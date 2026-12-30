"""Regression tests for supervised inputs and reuse across trainer runs."""

import json
from copy import deepcopy

import pytest
import torch
from gliner2.training.trainer import ExtractorDataset, InputExample, TrainingDataset

from flashgliner.checkpointing import Policy
from flashgliner.checkpointing.trainer import _trial, checkpoint_trial

from .test_inputs import SMALL, batch, rows
from .test_training import make_batch, make_trainer


def records(**field):
    data = rows()
    for r in data:
        r["output"] = {
            "json_structures": [{"shop": {"name": "North", "products": "tea"}}],
            "record_metadata": {
                "shop": {
                    "mode": "natural",
                    "anchor": "name",
                    "fields": {
                        "name": {"cardinality": "required_one"},
                        "products": field,
                    },
                }
            },
        }
    return data


@pytest.mark.parametrize(
    "field", [{"cardinality": "optional_one"}, {"exclusive": True}]
)
@pytest.mark.parametrize("allow", [False, True])
def test_stop_before_record_fields_change(trial, tmp_path, field, allow):
    t = trial
    t.config.allow_invalid_samples = allow
    data = records(**field)
    source = data
    if allow:
        source = tmp_path / "records.jsonl"
        source.write_text("".join(json.dumps(row) + "\n" for row in data))
        source = str(source)
    with (
        pytest.raises(RuntimeError, match="Record field") as exc,
        checkpoint_trial(
            t, Policy(), expected_batches=1, max_missing_entities=0 if allow else None
        ) as stats,
    ):
        t.train(train_data=source, eval_data=data)
    assert "North" not in str(exc.value) and "products" not in str(exc.value)
    assert not stats.attempted and t.global_step == 0
    assert stats.train_inputs.sanitized_rows == 32


def test_implicit_anchor_and_occurrence_policy_survive_validation(trial):
    trial.config.allow_invalid_samples = True
    trial.config.eval_strategy = "steps"
    trial.config.eval_steps = 1
    trial.config.eval_batch_size = 32
    data = []
    for row in records():
        row["output"]["record_metadata"]["shop"] = {"occurrence_policy": "first"}
        data.append(InputExample.from_dict(row))
    observed = []

    def capture(model, args):
        for group in args[0].record_specs:
            for spec in group.values():
                (anchor,) = (f.name for f in spec.fields if f.is_anchor)
                observed.append((model.training, spec.occurrence_policy, anchor))

    with (
        trial.model.register_forward_pre_hook(capture),
        checkpoint_trial(trial, SMALL, expected_batches=1, max_missing_entities=0),
    ):
        trial.train(train_data=data, eval_data=data)
    assert observed == [
        (training, "first", "name") for training in (True, False) for _ in range(32)
    ]


@pytest.mark.parametrize("validate", [True, False])
@pytest.mark.parametrize("source", ["path", "files", "dataset"])
def test_misplaced_jsonl_metadata(trial, tmp_path, source, validate):
    trial.config.validate_data = validate
    data = records(cardinality="optional_one")
    for row in data:
        row["record_metadata"] = row["output"].pop("record_metadata")
    path = tmp_path / "data.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in data))
    src = {"path": path, "files": [str(path)], "dataset": ExtractorDataset(data)}
    with (
        pytest.raises(RuntimeError, match="inside output"),
        checkpoint_trial(trial, SMALL, expected_batches=1),
    ):
        trial.train(train_data=src[source])
    assert trial.global_step == 0


@pytest.mark.parametrize("validate", [True, False])
def test_shorthand_cannot_drop_record_metadata(trial, validate):
    trial.config.validate_data = validate
    data = [{"text": row["input"], **row["output"]} for row in records(exclusive=True)]
    with (
        pytest.raises(RuntimeError, match="inside output"),
        checkpoint_trial(trial, SMALL, expected_batches=1),
    ):
        trial.train(train_data=data)
    assert trial.global_step == 0


@pytest.mark.parametrize("validate", [True, False])
def test_consistent_record_fields_in_training_and_evaluation(trial, validate):
    t = trial
    t.config.eval_strategy = "steps"
    t.config.eval_steps = 1
    t.config.eval_batch_size = 32
    t.config.validate_data = validate
    t.processor.sampling_config.shuffle_json_fields = False
    card = "zero_or_more" if validate else "optional_one"
    data = records(cardinality=card, exclusive=not validate)
    observed = []

    def capture(model, args):
        fields = [
            (f.cardinality.value, f.exclusive)
            for row in args[0].record_specs
            for spec in row.values()
            for f in spec.fields
            if f.name == "products"
        ]
        observed.append((model.training, fields))

    with (
        t.model.register_forward_pre_hook(capture),
        checkpoint_trial(t, Policy(), expected_batches=1),
    ):
        t.train(train_data=data, eval_data=data)
    assert observed == [
        (training, [(card, not validate)] * 32) for training in (True, False)
    ]


@pytest.mark.parametrize("allow", [False, True])
@pytest.mark.parametrize("verify", [False, True])
def test_no_empty_evaluation_loss(trial, allow, verify):
    t = trial
    t.config.allow_invalid_samples = allow
    t.config.eval_strategy = "steps"
    t.config.eval_steps = 1
    t.config.eval_batch_size = 32
    empty = [{"input": "North sells tea.", "output": {"entities": {}}}]
    evaluated = []

    def capture(model, args):
        if not model.training:
            evaluated.append(len(args[0]))

    with (
        pytest.raises(RuntimeError, match="Evaluation"),
        _trial(
            t,
            SMALL,
            1,
            False,
            cuda=False,
            verify=verify,
            max_missing_entities=0 if allow else None,
        ) as stats,
        t.model.register_forward_pre_hook(capture),
    ):
        t.train(train_data=rows("North"), eval_data=rows() + empty * 32)
    assert evaluated == [32] and not t.eval_metrics_history
    assert stats.eval_inputs.input_rows == 64


def test_plain_prediction_bypasses_supervision_checks(trial):
    collate = trial.processor.collate_fn_inference
    data = [("North sells tea.", {"entities": {}})]
    baseline = collate(data, architecture="boundary")
    with checkpoint_trial(trial, SMALL, expected_batches=1) as counts:
        result = trial.processor.collate_fn_inference(data, architecture="boundary")
        assert result.task_types == baseline.task_types
        assert counts.eval_inputs.input_rows == 0
        trial.train(train_data=rows("North"))


def test_reject_one_empty_evaluation_row(trial):
    data = rows(n=2)
    data[-1]["output"]["entities"] = {}
    with (
        pytest.raises(RuntimeError, match="Evaluation"),
        checkpoint_trial(trial, SMALL, expected_batches=1),
    ):
        batch(trial, data, train=False)


@pytest.mark.parametrize("mode,verify", [(0, True), (14, False), (25, False)])
def test_classification_requires_choices(trial, mode, verify):
    t = trial
    config = t.processor.sampling_config
    config.max_num_labels = 1
    config.synthetic_label_prob = 1.0
    config.include_true_label_prob = 0.0
    data = rows()
    for row in data:
        row["output"] = {
            "classifications": [
                {"task": "shop", "labels": ["name", "products"], "true_label": "name"}
            ]
        }
    policy = SMALL if mode == 0 else Policy()
    with (
        pytest.raises(RuntimeError, match="no tasks"),
        _trial(t, policy, 1, mode == 14, cuda=False, verify=verify) as stats,
    ):
        t.train(train_data=data)
    assert not stats.attempted and t.global_step == 0
    config.include_true_label_prob = 1.0
    with _trial(t, policy, 1, mode == 14, cuda=False, verify=verify) as stats:
        t.train(train_data=data)
    assert stats.completed == {mode: 1}
    assert all(
        layer.mlp.Wi.weight in t.optimizer.state for layer in t.model.encoder.layers
    )


@pytest.mark.parametrize("mode,verify", [(0, True), (14, False), (25, False)])
def test_residual_gradients_after_restore(trial, verify, mode):
    t = trial
    policy = SMALL if mode == 0 else Policy()
    state = deepcopy(t.model.state_dict())
    t.model(make_batch(t))["total_loss"].backward()
    t.model.load_state_dict(state)
    weight = t.model.encoder.layers[0].mlp.Wi.weight
    grad = weight.grad.clone()
    with (
        pytest.raises(RuntimeError, match="zero_grad"),
        _trial(t, policy, 1, mode == 14, cuda=False, verify=verify) as stats,
    ):
        t.train(train_data=rows("North"))
    assert not stats.attempted and t.global_step == 0
    assert torch.equal(grad, weight.grad)
    t.model.zero_grad(set_to_none=True)
    with _trial(t, policy, 1, mode == 14, cuda=False, verify=verify) as stats:
        t.train(train_data=rows("North"))
    assert stats.completed == {mode: 1}


@pytest.mark.parametrize("recording", [False, True])
def test_row_tracking_is_local_to_loader(trial, tmp_path, recording):
    dataset = ExtractorDataset(rows("North"), shuffle=False)
    dataset.track_row_ordinals = recording
    with checkpoint_trial(trial, SMALL, expected_batches=1):
        trial.train(
            train_data=dataset, row_order_attempt_id=None if recording else "test"
        )
    assert dataset.track_row_ordinals is recording
    other = make_trainer(tmp_path / "other")
    other.config.max_steps = other.config.num_epochs = 1
    other.config.pin_memory = False
    other.config.eval_strategy = "no"
    with checkpoint_trial(other, SMALL, expected_batches=1):
        other.train(train_data=dataset)
    assert other.global_step == 1 and len(dataset[0]) == 2 + recording


def test_row_tracking_does_not_leak_on_failure(trial):
    dataset = ExtractorDataset(rows("North"), shuffle=False)
    trial.processor.sampling_config.remove_entities_prob = 1
    with (
        pytest.raises(RuntimeError, match="no tasks"),
        checkpoint_trial(trial, SMALL, expected_batches=1),
    ):
        trial.train(train_data=dataset, row_order_attempt_id="test")
    assert not dataset.track_row_ordinals


@pytest.mark.parametrize("reserved", ["head", "tail"])
@pytest.mark.parametrize("validate", [True, False])
@pytest.mark.parametrize("source", ["dict", "examples", "dataset"])
def test_no_mixed_relation_roles(trial, reserved, validate, source):
    trial.config.validate_data = validate
    data = rows("North")
    for row in data:
        row["output"]["relations"] = [{"sells": {reserved: "North", "product": "tea"}}]
    if source != "dict":
        data = [InputExample.from_dict(row) for row in data]
        if source == "dataset":
            data = TrainingDataset(data)
    with (
        pytest.raises(RuntimeError, match="relation roles"),
        checkpoint_trial(trial, SMALL, expected_batches=1) as counts,
    ):
        trial.train(train_data=data)
    assert trial.global_step == 0 and not counts.attempted


@pytest.mark.parametrize("roles", [("head", "tail"), ("shop", "product")])
@pytest.mark.parametrize("examples", [True, False])
def test_consistent_relation_roles_keep_edges(trial, roles, examples):
    trial.processor.sampling_config.remove_relations_prob = 0.0
    trial.processor.sampling_config.swap_head_tail_prob = 0.0
    data = rows("North")
    for row in data:
        row["output"]["relations"] = [
            {"sells": dict(zip(roles, ["North", "tea"], strict=True))}
        ]
    if examples:
        data = TrainingDataset([InputExample.from_dict(row) for row in data])
    edges = []

    def capture(model, args):
        edges.append(int(args[0].targets.edge_targets[1].sum()))

    with (
        trial.model.register_forward_pre_hook(capture),
        checkpoint_trial(trial, SMALL, expected_batches=1),
    ):
        trial.train(train_data=data)
    assert edges == [32]


@pytest.mark.parametrize("train", [True, False])
@pytest.mark.parametrize("reverse", [True, False])
def test_same_relation_requires_consistent_roles(trial, train, reverse):
    data = rows("North")
    relations = [
        {"sells": {"head": "North", "tail": "tea"}},
        {"sells": {"seller": "tea", "item": "North"}},
    ]
    data[0]["output"]["relations"] = relations[::-1] if reverse else relations
    with (
        pytest.raises(RuntimeError, match="Inconsistent relation roles"),
        checkpoint_trial(trial, SMALL, expected_batches=1) as counts,
    ):
        batch(trial, data, train)
    stats = counts.train_inputs if train else counts.eval_inputs
    assert stats.incomplete_batches == 1 and not counts.attempted


def test_order_and_other_rows_do_not_change_role_check(trial):
    data = rows("North")
    trial.processor.sampling_config.remove_relations_prob = 0
    for i, r in enumerate(data):
        a, b = ("head", "tail") if i % 2 else ("shop", "product")
        r["output"]["relations"] = [
            {"sells": {a: "North", b: "tea"}},
            {"sells": {b: "North", a: "tea"}},
        ]
    with checkpoint_trial(trial, Policy(), expected_batches=1):
        for train in [False, True]:
            x = batch(trial, data, train)
            assert int(x.targets.edge_targets[1].sum()) == 64
        trial._backward_one(x, 0, False, None)


@pytest.mark.parametrize("train", [True, False])
@pytest.mark.parametrize("long_first", [False, True])
def test_classification_label_identity(trial, train, long_first):
    config = trial.processor.sampling_config
    config.synthetic_label_prob = config.remove_classification_label_prob = 0
    config.shuffle_classification_labels = False
    data = rows()
    for row in data:
        tasks = [
            dict(task="food", labels=["yes", "no"], true_label="yes"),
            dict(
                task="food_origin",
                prompt="where",
                labels=["yes", "no", "unknown"],
                true_label="no",
            ),
        ]
        row["output"] = {"classifications": tasks[::-1] if long_first else tasks}
    if not long_first:
        with (
            pytest.raises(RuntimeError, match="classification task prefix"),
            checkpoint_trial(trial, Policy(), expected_batches=1) as counts,
        ):
            batch(trial, data, train)
        assert not counts.attempted
        return
    with checkpoint_trial(trial, Policy(), expected_batches=1):
        x = batch(trial, data, train)
        for tokens, labels in zip(
            x.schema_tokens_list, x.structure_labels, strict=True
        ):
            actual = {t[2]: y for t, y in zip(tokens, labels, strict=True)}
            assert actual == {"food": [1, 0], "food_origin: where": [0, 1, 0]}
        trial.train(train_data=rows("North"))


@pytest.mark.parametrize("train", [True, False])
@pytest.mark.parametrize("kind", ["relation", "anchor", "field", "list"])
def test_unaligned_explicit_values_are_not_entity_misses(trial, train, kind):
    trial.processor.sampling_config.remove_relations_prob = 0
    trial.config.allow_invalid_samples = True
    data = records()
    if kind == "relation":
        data[0]["output"]["relations"] = [{"sells": {"head": "ort", "tail": "tea"}}]
    else:
        item = data[0]["output"]["json_structures"][0]["shop"]
        item["name" if kind == "anchor" else "products"] = (
            ["tea", "ort"] if kind == "list" else "ort"
        )
    with (
        pytest.raises(RuntimeError, match="Unaligned explicit value") as exc,
        checkpoint_trial(
            trial, SMALL, expected_batches=1, max_missing_entities=32
        ) as counts,
    ):
        batch(trial, data, train)
    assert "North" not in str(exc.value)
    stats = counts.train_inputs if train else counts.eval_inputs
    assert stats.missing_entities == stats.dropped_rows == 0 and not counts.attempted


@pytest.mark.parametrize("optional", [{}, {"products": []}])
def test_missing_optional_field_is_valid(trial, optional):
    data = records()
    for row in data:
        row["output"]["json_structures"].append({"shop": {"name": "tea", **optional}})
    with checkpoint_trial(trial, Policy(), expected_batches=1):
        x = batch(trial, data, False)
        assert all(len(group) == 2 for group in x.targets.records)
        trial.train(train_data=data)


@pytest.mark.parametrize("explicit", [True, False])
def test_raw_record_metadata_during_validation_and_evaluation(trial, explicit):
    data = records()
    for row in data:
        if not explicit:
            del row["output"]["record_metadata"]
    trial.config.eval_strategy = "steps"
    trial.config.eval_steps = 1
    trial.config.eval_batch_size = 32
    seen = []

    def capture(model, args):
        seen.append((model.training, sum(map(len, args[0].record_specs))))

    with (
        trial.model.register_forward_pre_hook(capture),
        checkpoint_trial(trial, Policy(), expected_batches=1),
    ):
        trial.train(train_data=data, eval_data=deepcopy(data))
    assert seen == [(True, 32), (False, 32 if explicit else 0)]
