"""Adversarial inputs for the pinned, single-worker training path."""

from contextlib import nullcontext
from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from gliner2.processing.targets import TargetCapacityError
from gliner2.training.trainer import ExtractorCollator, get_scheduler

from flashgliner.checkpointing import Limits, Policy
from flashgliner.checkpointing.trainer import _trial, checkpoint_trial

from .test_training import _assert_equal, _update, make_batch, make_trainer

SMALL = Policy(gc0=(Limits(1024, 1024, 32, 1024),))


def rows(*values, n=32):
    return [
        {"input": "North sells tea.", "output": {"entities": {"shop": list(values)}}}
        for _ in range(n)
    ]


def batch(t, data, train=True, cap=64):
    collator = ExtractorCollator(
        t.processor,
        is_training=train,
        architecture="boundary",
        build_targets=True,
        max_gold_per_query=cap,
        allow_invalid_samples=t.config.allow_invalid_samples,
    )
    return collator([(r["input"], r["output"]) for r in data])


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("fault", ["replace", "freeze", "during"])
def test_stale_parameters(trial, verify, fault):
    t = trial
    weights = deepcopy(t.model.state_dict())
    x = make_batch(t)

    def replace(module, args, result):
        module.load_state_dict(weights, assign=True)

    with (
        pytest.raises(RuntimeError, match="parameters changed"),
        _trial(t, SMALL, 1, False, cuda=False, verify=verify) as stats,
    ):
        if fault == "during":
            with t.model.register_forward_hook(replace):
                t._backward_one(x, 0, False, None)
        else:
            if fault == "freeze":
                t.model.encoder.layers[1].mlp.Wi.weight.requires_grad_(False)
            else:
                t.model.load_state_dict(weights, assign=True)
            t._backward_one(x, 0, False, None)
    assert not stats.completed


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("mode", [0, 14, 25])
def test_empty_tasks_vs_valid_negatives(trial, verify, mode):
    t = trial
    policy = SMALL if mode == 0 else Policy()
    t.processor.sampling_config.remove_entities_prob = 1
    with (
        pytest.raises(RuntimeError, match="no tasks"),
        _trial(t, policy, 1, mode == 14, cuda=False, verify=verify) as stats,
    ):
        t.train(train_data=rows("North"))
    assert not stats.attempted and t.global_step == 0
    t.processor.sampling_config.remove_entities_prob = 0
    with _trial(t, policy, 1, mode == 14, cuda=False, verify=verify) as stats:
        t.train(train_data=rows())
    assert stats.completed == {mode: 1}
    assert all(
        layer.mlp.Wi.weight in t.optimizer.state for layer in t.model.encoder.layers
    )


def test_input_isolation_and_order(tmp_path):
    data = rows("North", n=64)
    for i, r in enumerate(data):
        r["input"] += f" {i}"
    pristine = deepcopy(data)
    seen = []

    def capture(module, args):
        seen.append(tuple(args[0].original_texts))

    for i in range(2):
        t = make_trainer(tmp_path / str(i))
        t.config.max_steps = t.config.num_epochs = 1
        t.config.pin_memory = False
        t.config.eval_strategy = "no"
        with (
            t.model.register_forward_pre_hook(capture),
            checkpoint_trial(t, SMALL, expected_batches=1),
        ):
            t.train(train_data=data)
        assert data == pristine
    assert len(seen) == 2 and seen[0] == seen[1]


def test_prevalidation_must_not_drop_valid_sibling(trial):
    data = rows("North")
    data[0]["output"]["entities"]["products"] = ["tea", "ghost"]
    original = deepcopy(data)
    with (
        pytest.raises(RuntimeError, match="validation would") as exc,
        checkpoint_trial(trial, SMALL, expected_batches=1) as stats,
    ):
        trial.train(train_data=data)
    assert "ghost" not in str(exc.value)
    assert stats.train_inputs.sanitized_rows == 1
    assert data == original and not stats.attempted


@pytest.mark.parametrize("source", ["config", "model"])
def test_actual_length_cut(trial, source):
    t = trial
    config = t.config if source == "config" else t.model.config
    config.max_len = 2
    data = rows("North")
    for r in data:
        r["output"] = {
            "json_structures": [{"shop": {"name": "North", "products": ["tea"]}}],
            "record_metadata": {
                "shop": {
                    "mode": "natural",
                    "anchor": "name",
                    "fields": {"products": {"cardinality": "zero_or_more"}},
                }
            },
        }
    with (
        pytest.raises(RuntimeError, match="max_len"),
        checkpoint_trial(t, SMALL, expected_batches=1) as stats,
    ):
        t.train(train_data=data)
    assert stats.train_inputs.truncated_rows == 32 and not stats.attempted
    with checkpoint_trial(t, SMALL, expected_batches=1, allow_truncation=True) as stats:
        t.train(train_data=data)
    assert stats.train_inputs.truncated_rows == 32 and stats.completed.total() == 1


@pytest.mark.parametrize("verify", [True, False])
def test_budget_across_updates_and_pinning(trial, verify):
    t = trial
    t.config.allow_invalid_samples = True
    data = rows("North")
    data[0]["output"]["entities"]["shop"] += ["ghost", "absent"]
    with (
        pytest.raises(RuntimeError, match="missing entities"),
        _trial(
            t, SMALL, 2, False, cuda=False, verify=verify, max_missing_entities=2
        ) as stats,
    ):
        with patch.object(
            t.processor, "_transform_record", wraps=t.processor._transform_record
        ) as transform:
            x = batch(t, data)
            assert transform.call_count == 32
        # .to() and pin_memory() preserve the Python label lists.
        t._backward_one(x.to("cpu"), 0, False, None)
        t.model.zero_grad()
        batch(t, data)
    assert stats.completed == {0: 1}
    assert stats.train_inputs.missing_entities == 4
    assert stats.train_inputs.affected_rows == 2
    assert stats.train_inputs.input_rows == 64
    assert stats.eval_inputs.input_rows == 0


@pytest.mark.parametrize("budget", [0, 32])
def test_allowance_in_real_loop(trial, budget):
    t = trial
    t.config.allow_invalid_samples = True
    t.config.validate_data = False
    data = rows("North", "ghost")
    if not budget:
        with (
            pytest.raises(RuntimeError, match="missing entities"),
            checkpoint_trial(
                t, SMALL, expected_batches=1, max_missing_entities=0
            ) as stats,
        ):
            t.train(train_data=data)
        assert t.global_step == 0
    else:
        with checkpoint_trial(
            t, SMALL, expected_batches=1, max_missing_entities=budget
        ) as stats:
            t.train(train_data=data)
        assert t.global_step == 1
    assert stats.train_inputs.missing_entities == stats.train_inputs.affected_rows == 32


@pytest.mark.parametrize("train", [True, False])
@pytest.mark.parametrize("all_rows", [False, True])
def test_dropped_rows_always_stop(trial, train, all_rows):
    t = trial
    t.config.allow_invalid_samples = True
    data = rows("North", n=5)
    for r in data[: 5 if all_rows else 1]:
        r["output"]["entities"] = 42
    with (
        pytest.raises(RuntimeError, match="dropped"),
        checkpoint_trial(
            t, SMALL, expected_batches=1, max_missing_entities=50
        ) as stats,
    ):
        batch(t, data, train)
    record = stats.train_inputs if train else stats.eval_inputs
    assert record.input_rows == 5 and record.dropped_rows == (5 if all_rows else 1)
    assert not stats.attempted


def test_eval_missing_is_never_covered_by_training_budget(trial):
    t = trial
    t.config.allow_invalid_samples = True
    with (
        pytest.raises(RuntimeError, match="missing entities"),
        checkpoint_trial(
            t, SMALL, expected_batches=1, max_missing_entities=200
        ) as stats,
    ):
        batch(t, rows("North", "ghost", n=3), False)
    assert (
        stats.eval_inputs.missing_entities == 3 and stats.train_inputs.input_rows == 0
    )


def test_no_fallback_record_at_evaluation(trial):
    data = rows("North")
    data[0]["output"]["entities"] = 42
    with (
        pytest.raises(AttributeError),
        checkpoint_trial(trial, SMALL, expected_batches=1) as stats,
    ):
        batch(trial, data, False)
    assert stats.eval_inputs.incomplete_batches == 1


@pytest.mark.parametrize("budget", [None, 2])
def test_capacity_still_raises(trial, budget):
    t = trial
    t.config.allow_invalid_samples = budget is not None
    with (
        pytest.raises(TargetCapacityError),
        checkpoint_trial(
            t, SMALL, expected_batches=1, max_missing_entities=budget
        ) as stats,
    ):
        batch(t, rows("North", "tea"), cap=1)
    assert stats.train_inputs.incomplete_batches == 1
    assert not stats.attempted


@pytest.mark.parametrize("invalid", [True, -1, 1.5, "2"])
def test_invalid_budget(trial, invalid):
    trial.config.allow_invalid_samples = True
    with (
        pytest.raises((TypeError, ValueError), match="max_missing_entities"),
        checkpoint_trial(
            trial, SMALL, expected_batches=1, max_missing_entities=invalid
        ),
    ):
        pytest.fail("Invalid budget accepted")


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("verify", [False, True])
def test_unaccounted_inputs_refused_with_budget(trial, replay, verify):
    t = trial
    x = make_batch(t)
    t.config.allow_invalid_samples = True
    with (
        pytest.raises(RuntimeError, match="collat"),
        _trial(
            t, SMALL, 2, False, cuda=False, verify=verify, max_missing_entities=1
        ) as stats,
    ):
        if replay:
            x = batch(t, rows("North"))
            t._backward_one(x, 0, False, None)
            t.model.zero_grad()
        t._backward_one(x, int(replay), False, None)
    assert stats.completed.total() == int(replay)
    assert stats.train_inputs.prebuilt_batches == 1


@pytest.mark.parametrize("verify", [False, True])
def test_repeat_raw_rows_with_fresh_collation(trial, verify):
    trial.config.allow_invalid_samples = True
    data = rows("North")
    with _trial(
        trial, SMALL, 2, False, cuda=False, verify=verify, max_missing_entities=0
    ) as stats:
        for step in range(2):
            trial._backward_one(batch(trial, data), step, False, None)
            trial.model.zero_grad(set_to_none=True)
    assert stats.completed == {0: 2}
    assert stats.train_inputs.input_rows == 64
    assert stats.train_inputs.prebuilt_batches == 0


def test_default_validation_accepts_misaligned_substring(trial):
    t = trial
    assert t.config.validate_data
    t.config.allow_invalid_samples = True
    # "ort" occurs inside North, but has no separate word boundaries.
    data = rows("North")
    data[0]["output"]["entities"]["shop"].append("ort")
    with checkpoint_trial(
        t, SMALL, expected_batches=1, max_missing_entities=1
    ) as stats:
        t.train(train_data=data)
    assert stats.train_inputs.missing_entities == stats.train_inputs.affected_rows == 1
    assert stats.completed == {0: 1}
    assert not stats.train_inputs.prebuilt_batches


def test_valid_eval_and_train_counts_are_separate(trial):
    t = trial
    t.config.allow_invalid_samples = True
    t.config.eval_strategy = "steps"
    t.config.eval_steps = 1
    t.config.eval_batch_size = 4
    with checkpoint_trial(
        t, SMALL, expected_batches=1, max_missing_entities=0
    ) as stats:
        t.train(train_data=rows("North"), eval_data=rows("North", n=5))
    assert stats.train_inputs.input_rows == 32
    assert stats.eval_inputs.input_rows == 5
    assert (
        stats.eval_inputs.missing_entities == stats.eval_inputs.incomplete_batches == 0
    )


def test_reenter_with_remaining_budget(trial):
    t = trial
    t.config.allow_invalid_samples = True
    data = rows("North")
    data[0]["output"]["entities"]["shop"].append("ort")
    with checkpoint_trial(
        t, SMALL, expected_batches=1, max_missing_entities=1
    ) as first:
        t._backward_one(batch(t, data), 0, False, None)
    remaining = 1 - first.train_inputs.missing_entities
    with (
        pytest.raises(RuntimeError, match="missing entities"),
        checkpoint_trial(
            t, SMALL, expected_batches=1, max_missing_entities=remaining
        ) as second,
    ):
        batch(t, data)
    assert not second.attempted


def test_combined_failure_and_caught_error(trial):
    t = trial
    data = rows("North", "ghost", n=5)
    data[0]["output"]["entities"] = 42
    t.config.allow_invalid_samples = True
    with (
        pytest.raises(RuntimeError, match="earlier input check"),
        checkpoint_trial(t, SMALL, expected_batches=1, max_missing_entities=3) as stats,
    ):
        with pytest.raises(RuntimeError, match="dropped"):
            batch(t, data)
        batch(t, rows("North"))
    assert stats.train_inputs.dropped_rows == 1
    assert stats.train_inputs.missing_entities == 4


def test_default_guard_catches_missing_prebuilt_entities(trial):
    t = trial
    t.config.allow_invalid_samples = True
    x = batch(t, rows("North", "ghost"))
    t.config.allow_invalid_samples = False
    with (
        pytest.raises(RuntimeError, match="Prebuilt"),
        checkpoint_trial(t, SMALL, expected_batches=1) as stats,
    ):
        t._backward_one(x, 0, False, None)
    assert stats.train_inputs.prebuilt_batches == 1


def test_no_truncation_when_limit_is_high(trial):
    t = trial
    t.config.max_len = 400
    with checkpoint_trial(t, SMALL, expected_batches=1) as stats:
        t.train(train_data=rows("North"))
    assert stats.train_inputs.truncated_rows == 0
    assert not stats.train_inputs.prebuilt_batches


def test_no_override_or_silent_disable(trial):
    t = trial
    with patch.object(
        t.processor, "collate_fn_train", wraps=t.processor.collate_fn_train
    ) as custom:
        with (
            pytest.raises(RuntimeError, match="Conflicting input"),
            checkpoint_trial(t, SMALL, expected_batches=1),
        ):
            pytest.fail("Overwrote a custom collator")
        assert t.processor.collate_fn_train is custom
    t.config.allow_invalid_samples = True
    with (
        pytest.raises(RuntimeError, match="allow_invalid_samples"),
        checkpoint_trial(t, SMALL, expected_batches=1, max_missing_entities=1),
    ):
        t.config.allow_invalid_samples = False
        t.train(train_data=rows("North"))


@pytest.mark.parametrize("verify", [False, True])
def test_identical_update_with_and_without_accounting(tmp_path, verify):
    results = []
    for index, limit in enumerate((None, None, 0)):
        torch.manual_seed(314)
        t = make_trainer(tmp_path / str(index))
        t.config.allow_invalid_samples = limit is not None
        t._planned_max_steps = 1
        t.optimizer = t._create_optimizer()
        t.scheduler = get_scheduler(t.optimizer, "linear", 1, 0)
        ctx = (
            nullcontext()
            if index == 0
            else _trial(
                t,
                SMALL,
                1,
                False,
                cuda=False,
                verify=verify,
                max_missing_entities=limit,
            )
        )
        with ctx:
            x = make_batch(t)
            results.append(_update(t, x, 0, 25 if index == 0 else 0))
    for value in results[1:]:
        _assert_equal(results[0], value)


def test_count_validation_failures_outside_the_alignment_budget(trial):
    trial.config.allow_invalid_samples = True
    data = rows("North")
    data[0]["output"]["entities"] = {"missing": ["ghost"]}
    data[1]["output"]["entities"]["partly_valid"] = ["tea", "ghost"]
    with (
        pytest.raises(RuntimeError, match="validation would"),
        checkpoint_trial(
            trial, SMALL, expected_batches=1, max_missing_entities=32
        ) as stats,
    ):
        trial.train(train_data=data)
    assert stats.train_inputs.invalid_rows == stats.train_inputs.sanitized_rows == 1
    assert stats.train_inputs.input_rows == stats.train_inputs.missing_entities == 0


@pytest.mark.parametrize("training", [True, False])
def test_single_use_data_is_never_consumed(trial, training):
    data = rows("North")
    stream = (row for row in data)
    with (
        pytest.raises(TypeError, match="single-use"),
        checkpoint_trial(trial, SMALL, expected_batches=1) as stats,
    ):
        trial.train(
            train_data=stream if training else data,
            eval_data=None if training else stream,
        )
    assert list(stream) == data
    assert not stats.attempted and trial.global_step == 0


@pytest.mark.parametrize("file", [True, False])
def test_unsupported_tuple_rejected_before_read(trial, tmp_path, file):
    trial.config.validate_data = False
    data = (str(tmp_path / "missing.jsonl"),) if file else tuple(rows("North"))
    with (
        pytest.raises(TypeError, match="tuple"),
        checkpoint_trial(trial, SMALL, expected_batches=1) as stats,
    ):
        trial.train(train_data=data)
    assert not stats.attempted
