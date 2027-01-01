"""Offline regression tests for auxiliary loss protection in a trial."""

from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from itertools import islice, product
from unittest.mock import patch

import pytest
import torch
from gliner2.models.boundary import records
from gliner2.processing.targets import TargetCapacityError

from flashgliner import fast_records
from flashgliner.checkpointing import Policy, measure
from flashgliner.checkpointing._auxiliary import AuxiliaryGuard
from flashgliner.checkpointing.trainer import _trial

from .test_inputs import SMALL, batch, rows
from .test_resume import _fresh, _snapshot
from .test_training import _assert_equal, _update, make_trainer

TERMS = "north tea sells shop name products".split()


def example(mode="natural", n=1, *, extra=0, relation=True):
    fields = ["name", "products"] + (["source"] if mode == "latent" else [])
    groups = [("shop", n)]
    if extra:
        groups.append(("other", extra))
    structures = []
    metadata = {}
    for name, count in groups:
        # Distinct records, but many repeated spans. Avoid collator overflow.
        assert count <= len(TERMS) ** len(fields)
        for values in islice(product(TERMS, repeat=len(fields)), count):
            structures.append({name: dict(zip(fields, values, strict=True))})
        metadata[name] = {"mode": mode}
        if mode == "natural":
            metadata[name]["anchor"] = "name"
    output = {"json_structures": structures, "record_metadata": metadata}
    if relation:
        output["relations"] = [{"sales": {"head": "north", "tail": "tea"}}]
    return {"input": " ".join(TERMS) + ".", "output": output}


def _classification():
    return {
        "classifications": [
            {"task": "shop", "labels": ["north", "south"], "true_label": "north"}
        ]
    }


def options(t):
    t.processor.sampling_config.remove_relations_prob = 0.0
    t.processor.sampling_config.swap_head_tail_prob = 0.0
    t.processor.sampling_config.shuffle_json_fields = False
    t.config.save_best = False


def control(t, mode, verify, count=1):
    return _trial(
        t,
        Policy() if mode == 25 else SMALL,
        count,
        mode == 14,
        cuda=False,
        verify=verify,
        max_missing_entities=0 if t.config.allow_invalid_samples else None,
    )


@contextmanager
def installed(t, fast):
    options(t)
    if fast:
        fast_records.apply()
    group = records.RecordHead.forward_group
    keep = fast_records._keep_indices
    original = (
        t.model._record_loss,
        t.model._relation_loss,
        t.model.forward,
        t.model._classification_loss,
        t.model.boundary_head._compute_losses,
    )
    try:
        yield
    finally:
        try:
            assert (
                t.model._record_loss,
                t.model._relation_loss,
                t.model.forward,
                t.model._classification_loss,
                t.model.boundary_head._compute_losses,
            ) == original
            assert "_call_impl" not in vars(t.model)
            assert "_record_failed_batch" not in vars(t)
            assert "_flashgliner_checkpoint_trial" not in vars(t)
            assert all(layer.gradient_checkpointing for layer in t.model.encoder.layers)
            assert records.RecordHead.forward_group is group
            assert fast_records._keep_indices is keep
        finally:
            if fast:
                fast_records.revert()


def batch_with_record(mode="natural", n=1, **kw):
    data = rows("North")
    data[0] = example(mode, n, **kw)
    return data


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("mode", [0, 14, 25])
@pytest.mark.parametrize(
    "site,fast",
    [
        ("encoder", True),
        ("static", True),
        ("record", True),
        ("relation", True),
        ("record", False),
        ("relation", False),
        ("decode", True),
        ("decode", False),
    ],
)
def test_abort_before_update(trial, tmp_path, site, fast, verify, mode):
    t = trial
    error = torch.cuda.OutOfMemoryError("injected on CPU")
    called = 0

    def inject(*args, **kwargs):
        nonlocal called
        called += 1
        if called == 1:
            raise error

    data = batch_with_record()
    with installed(t, fast), ExitStack() as stack:
        if site in ("record", "static"):
            obj, name = (
                (records, "compute_group_loss")
                if site == "record"
                else (torch, "nonzero_static")
            )
            original = getattr(obj, name)

            def fail_once(*args, **kwargs):
                inject()
                return original(*args, **kwargs)

            stack.enter_context(patch.object(obj, name, fail_once))
        else:
            module = {
                "encoder": t.model.encoder,
                "relation": t.model.relation_scorer,
                "decode": t.model.record_decoder.cand_proj,
            }[site]
            stack.enter_context(module.register_forward_pre_hook(inject))
        with (
            pytest.raises(torch.cuda.OutOfMemoryError) as caught,
            control(t, mode, verify) as stats,
        ):
            t.train(train_data=data)
        assert called == 1 and caught.value is error
        assert t.global_step == 0 and not t.optimizer.state
        assert stats.attempted == {mode: 1} and not stats.completed
        assert not list(tmp_path.rglob("failed_batches*.jsonl"))


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("mode", [0, 14, 25])
@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("kind,n", [("anchorless", 33), ("latent", 97)])
def test_real_capacity(trial, fast, verify, mode, kind, n):
    t = trial
    t.config.allow_invalid_samples = not verify
    entered = []
    data = batch_with_record(kind, n)
    with (
        installed(t, fast),
        t.model.encoder.register_forward_pre_hook(lambda *_: entered.append(1)),
        pytest.raises(TargetCapacityError) as error,
        control(t, mode, verify) as stats,
    ):
        t.train(train_data=data)
    assert bool(entered) == (kind == "latent")
    assert str(n) in str(error.value)
    assert t.global_step == 0 and not t.optimizer.state
    assert stats.attempted == {mode: 1} and not stats.completed


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize(
    "kind,n,extra",
    [
        ("anchorless", 32, 0),
        ("anchorless", 17, 16),
        ("latent", 1, 1),
        ("natural", 33, 0),
    ],
)
def test_valid_limits(trial, fast, kind, n, extra):
    data = batch_with_record(kind, n, extra=extra, relation=False)
    if extra:
        data[1] = deepcopy(data[0])
    with installed(trial, fast), control(trial, 25, True) as stats:
        trial.train(train_data=data)
    assert stats.completed == {25: 1} and trial.global_step == 1


def test_real_unsupported_backend(trial):
    with (
        installed(trial, True),
        patch.object(torch, "nonzero_static", side_effect=NotImplementedError) as op,
        control(trial, 25, True) as stats,
    ):
        trial.train(train_data=batch_with_record())
    assert op.called and stats.completed == {25: 1}


@pytest.mark.parametrize(
    "name", ["forward", "_record_loss", "_relation_loss", "_classification_loss"]
)
def test_partial_entry_conflict(trial, name):
    with patch.object(trial.model, name, object()) as replacement:
        with (
            pytest.raises(RuntimeError, match=r"Custom auxiliary|Custom or compiled"),
            control(trial, 0, True),
        ):
            pytest.fail("entered")
        assert getattr(trial.model, name) is replacement
    assert "_relation_loss" not in vars(trial.model)


@pytest.mark.parametrize(
    "name", ["forward", "_record_loss", "_relation_loss", "_classification_loss"]
)
def test_foreign_edit_and_second_model(trial, tmp_path, name):
    other = make_trainer(tmp_path / "other")
    external = object()
    original = getattr(other.model, name)
    with (
        pytest.raises(RuntimeError, match="Auxiliary loss hooks"),
        control(trial, 25, True),
    ):
        assert getattr(other.model, name) == original
        assert name not in vars(other.model)
        setattr(trial.model, name, external)
    assert getattr(trial.model, name) is external
    delattr(trial.model, name)


@pytest.mark.parametrize("fault", ["oom", "capacity"])
@pytest.mark.parametrize("verify", [True, False])
def test_late_failure_no_replacement(trial, tmp_path, fault, verify):
    t = trial
    t.config.max_steps = 2
    t.config.group_by_length = False
    data = [example() for _ in range(96)]
    visits = []
    original = records.compute_group_loss
    error = (torch.cuda.OutOfMemoryError if fault == "oom" else TargetCapacityError)(
        "late failure"
    )

    def fail(*args, **kwargs):
        if len(visits) == 2:
            raise error
        return original(*args, **kwargs)

    with (
        installed(t, True),
        t.model.register_forward_pre_hook(lambda *_: visits.append(t.global_step)),
        patch.object(records, "compute_group_loss", fail),
        pytest.raises(type(error)) as caught,
        control(t, 25, verify, count=2) as stats,
    ):
        t.train(train_data=data)
    assert caught.value is error
    assert t.global_step == 1 and visits == [0, 1]
    assert stats.attempted == {25: 2} and stats.completed == {25: 1}
    assert not list(tmp_path.rglob("failed_batches*.jsonl"))


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("site", ["static", "relation", "capacity"])
def test_caught_direct_failure_poisons_trial(trial, verify, site):
    t = trial
    error = torch.cuda.OutOfMemoryError("injected on CPU")

    def fail(*args):
        raise error

    with (
        installed(t, True),
        pytest.raises(RuntimeError, match="earlier auxiliary"),
        control(t, 25, verify) as stats,
    ):
        data = (
            batch_with_record("anchorless", 33)
            if site == "capacity"
            else batch_with_record()
        )
        b = batch(t, data)
        with ExitStack() as stack:
            if site == "static":
                stack.enter_context(
                    patch.object(torch, "nonzero_static", side_effect=error)
                )
            elif site == "relation":
                stack.enter_context(
                    t.model.relation_scorer.register_forward_pre_hook(fail)
                )

            with pytest.raises(
                TargetCapacityError if site == "capacity" else type(error)
            ) as caught:
                t.model(b)
            if site != "capacity":
                assert caught.value is error
        for operation in (
            lambda: t.model(b),
            t._optimizer_step,
            lambda: t.train(train_data=rows("North")),
        ):
            with pytest.raises(RuntimeError, match="earlier auxiliary"):
                operation()
        assert t.global_step == 0 and not stats.attempted


@pytest.mark.parametrize("kind,n", [("latent", 97), ("anchorless", 33)])
def test_second_group_capacity(trial, kind, n):
    visited = []
    compute = records.compute_group_loss

    def observe(group, gold):
        visited.append((len(gold), group.num_instances))
        return compute(group, gold)

    with (
        installed(trial, True),
        patch.object(records, "compute_group_loss", observe),
        pytest.raises(TargetCapacityError, match=str(n)),
        control(trial, 25, True) as stats,
    ):
        trial.train(train_data=batch_with_record(kind, 1, extra=n))
    if kind == "latent":
        assert [count for count, _ in visited] == [1, n]
        assert visited[0][1] >= 1 and visited[1][1] < n
    else:
        # Anchorless groups are checked together, before the encoder runs.
        assert not visited
    assert trial.global_step == 0 and not stats.completed


@pytest.mark.parametrize("kind", ["natural", "anchorless", "latent"])
@pytest.mark.parametrize("empty", [(), (None,), ((),)])
def test_empty_gold_keeps_real_group(trial, kind, empty):
    with installed(trial, True), control(trial, 25, True):
        b = batch(trial, batch_with_record(kind))
        assert b.record_specs[0]
        b.record_specs = (b.record_specs[0], None)
        b.targets.records = empty
        with patch.object(
            records, "compute_group_loss", wraps=records.compute_group_loss
        ) as compute:
            trial._backward_one(b, 0, False, None)
        compute.assert_called_once()
        group, gold = compute.call_args.args
        assert group.spec.mode == kind and not gold


@pytest.mark.parametrize("specs", [None, (), (None,)])
def test_gold_without_matching_spec_stops(trial, specs):
    with (
        installed(trial, True),
        pytest.raises(ValueError, match="Missing Record specification"),
        control(trial, 25, True) as stats,
    ):
        b = batch(trial, batch_with_record())
        b.record_specs = specs
        trial._backward_one(b, 0, False, None)
    assert not stats.completed


def test_missing_decoder_at_entry(trial):
    trial.model.record_decoder = None
    with (
        pytest.raises(RuntimeError, match="require a Record decoder"),
        control(trial, 25, True),
    ):
        pytest.fail("Missing decoder was accepted")
    assert not {"forward", "_relation_loss", "_record_loss"} & vars(trial.model).keys()


@pytest.mark.parametrize("failure", [ValueError, IndexError, RuntimeError])
def test_relation_errors_are_not_skipped(trial, failure):
    error = failure("injected")

    def reject(*args):
        raise error

    with (
        installed(trial, True),
        trial.model.relation_scorer.register_forward_pre_hook(reject),
        pytest.raises(failure) as caught,
        control(trial, 25, True) as stats,
    ):
        trial.train(train_data=batch_with_record())
    assert caught.value is error and not stats.completed and trial.global_step == 0


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("site", ["relation", "record"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_before_upstream_sanitization(trial, site, verify, value):
    # Adding a constant leaves finite local derivatives. Checking gradients
    # alone would miss a contribution replaced with zero by nan_to_num.
    t = trial
    t.config.max_steps = 2
    data = [example() for _ in range(64)]
    hits = []
    logits = None
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    compute = records.compute_group_loss

    def mark(module, args, output):
        nonlocal logits
        logits = output

    def inject(x):
        hits.append(1)
        return x + value if len(hits) == 1 else x

    def relation(x, *a, **kw):
        y = bce(x, *a, **kw)
        return inject(y) if x is logits else y

    def record(*args):
        loss = compute(*args)
        loss["field_loss"] = inject(loss["field_loss"])
        return loss

    with installed(t, True), ExitStack() as stack:
        if site == "relation":
            stack.enter_context(t.model.relation_scorer.register_forward_hook(mark))
            stack.enter_context(
                patch.object(
                    torch.nn.functional, "binary_cross_entropy_with_logits", relation
                )
            )
        else:
            stack.enter_context(patch.object(records, "compute_group_loss", record))
        with (
            pytest.raises(RuntimeError, match="Nonfinite loss"),
            control(t, 25, verify, count=2) as stats,
        ):
            t.train(train_data=data)
            assert not verify and t.global_step == 2
        assert hits and stats.attempted.total() == (1 if verify else 2)
        assert t.global_step == stats.completed.total() == (0 if verify else 2)
        if verify:
            assert not t.optimizer.state and all(
                p.grad is None for p in t.model.parameters()
            )
        else:
            assert t._loss_finite_flag and t._skip_counter.item() == 0


def test_timing_reads_one_scalar_only_at_exit(trial):
    from torch.utils._python_dispatch import TorchDispatchMode

    from flashgliner.checkpointing.trainer import _TrialState

    class Readbacks(TorchDispatchMode):
        reads = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten._local_scalar_dense.default:
                self.reads += 1
            return func(*args, **(kwargs or {}))

    with ExitStack() as stack:
        guard = AuxiliaryGuard(trial.model, stack, _TrialState(), verify=False)
        invalid = torch.tensor(float("nan"), requires_grad=True)
        valid = {"field": torch.tensor(1.0, requires_grad=True)}
        with Readbacks() as calls:
            guard._call(lambda: invalid)
            guard._call(lambda: valid)
            guard.defer(torch.isfinite(valid["field"].detach()))
            guard.defer(True)
            assert guard._finite.ndim == 0 and not guard._finite.requires_grad
            assert calls.reads == 0
            with pytest.raises(RuntimeError, match="Nonfinite loss"):
                guard.finish()
            assert calls.reads == 1
    assert not guard.bindings


def _mixed(width):
    data = batch_with_record("natural", 2, extra=1)
    data[1] = example("latent")
    data[2] = example("anchorless", 2)
    for row in data:
        row["input"] += " tea" * width
    return data


def _sequence(path, verify):
    t, sampler = _fresh(path)
    with installed(t, fast=verify is not None):
        sizes = [measure(batch(t, _mixed(i))) for i in range(3)]
        policy = Policy(gc0=(sizes[0],), gc14=(sizes[1],))
        t._setup_seed()
        widths = [0, 1, 2, 2, 1, 0]
        context = (
            nullcontext()
            if verify is None
            else _trial(t, policy, len(widths), False, cuda=False, verify=verify)
        )
        snapshots = []
        with context as counts:
            for step, width in enumerate(widths):
                data = _mixed(width)
                order = torch.randperm(len(data), generator=sampler)
                b = batch(t, [data[j] for j in order])
                inputs = _snapshot(b)
                mode = 25 if counts is None else (0, 14, 25)[width]
                state = _update(t, b, step, mode)
                assert {
                    "record_object_loss",
                    "record_field_loss",
                    "relation_loss",
                } <= state.keys()
                state.update(
                    inputs=inputs,
                    candidates=_snapshot(t._last_train_outputs.candidates),
                )
                snapshots.append(state)
        if counts is not None:
            assert counts.completed == {0: 2, 14: 2, 25: 2}
            assert counts.switches == 4
        return snapshots


def test_mixed_auxiliaries_match_unpatched_updates(tmp_path):
    reference = _sequence(tmp_path / "upstream", None)
    for verify in (True, False):
        actual = _sequence(tmp_path / str(verify), verify)
        for expected, observed in zip(reference, actual, strict=True):
            _assert_equal(expected, observed)


@pytest.mark.parametrize("site", ["classification", "component", "total"])
@pytest.mark.parametrize("phase", ["train", "timing", "evaluation"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_main_loss_before_sanitization(training, site, phase, value):
    from gliner2.models.boundary import model as upstream

    t, data = training
    verify = phase != "timing"
    evaluation = phase == "evaluation"
    if evaluation:
        t.config.eval_strategy = "steps"
        t.config.eval_steps = 1
    if site == "classification":
        for row in data:
            row["output"] = {
                "classifications": [
                    {
                        "task": "shop",
                        "labels": ["name", "products"],
                        "true_label": "name",
                    }
                ]
            }

    injected = False

    def corrupt(term):
        nonlocal injected
        if not injected and t.model.training != evaluation:
            injected = True
            return term + value
        return term

    def change_total(module, args, output):
        output.total_loss = corrupt(output.total_loss)

    if site == "total":
        fault = t.model.boundary_head.register_forward_hook(change_total)
    else:
        module, name = (
            (torch.nn.functional, "binary_cross_entropy_with_logits")
            if site == "classification"
            else (upstream, "inside_consistency_loss")
        )
        compute = getattr(module, name)

        def change_term(*args, **kwargs):
            return corrupt(compute(*args, **kwargs))

        fault = patch.object(module, name, change_term)

    with (
        fault,
        pytest.raises(RuntimeError, match="Nonfinite loss"),
        control(t, 0, verify, count=2) as stats,
    ):
        t.train(train_data=data, eval_data=data[:8] if evaluation else None)
        # Only timing may finish updates, even if the second batch is finite.
        assert not verify and t.global_step == 2 and t._loss_finite_flag
    assert injected
    assert (
        stats.completed.total() == t.global_step == (int(evaluation) if verify else 2)
    )
    if evaluation:
        assert not t.eval_metrics_history
    elif verify:
        assert not t.optimizer.state and all(
            p.grad is None for p in t.model.parameters()
        )


def test_head_replacement_rejected(trial):
    replacement = deepcopy(trial.model.boundary_head)
    with (
        pytest.raises(RuntimeError, match="Boundary head"),
        control(trial, 0, False),
    ):
        trial.model.boundary_head = replacement


def test_boundary_sanitization_count_is_checked(trial):
    from gliner2.models.boundary import model as upstream

    with (
        patch.object(upstream, "_finite_loss_term", lambda value: value),
        pytest.raises(RuntimeError, match="Unexpected boundary loss"),
        control(trial, 0, False),
    ):
        trial.train(train_data=rows("North"))
    assert trial.global_step == 0


def test_timing_does_not_verify_evaluation_losses(training):
    t, data = training
    t.config.eval_strategy = "steps"
    t.config.eval_steps = 1
    evaluated = []

    def inject(module, args, output):
        if not module.training:
            evaluated.append(True)
            output.total_loss = output.total_loss + float("nan")

    with (
        t.model.boundary_head.register_forward_hook(inject),
        control(t, 0, False, count=2),
    ):
        t.train(train_data=data, eval_data=data[:8])
    assert evaluated and t.global_step == 2


def _disable_candidates(module, args, kwargs):
    return args, {**kwargs, "return_candidates": False}


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("task", ["record", "relation"])
def test_cannot_disable_required_candidates(trial, verify, task):
    data = batch_with_record("latent", 97, relation=False)
    if task == "relation":
        data[0]["output"] = {"relations": [{"sales": {"head": "north", "tail": "tea"}}]}

    with (
        installed(trial, True),
        trial.model.register_forward_pre_hook(_disable_candidates, with_kwargs=True),
        pytest.raises(ValueError, match="return_candidates=True"),
        control(trial, 25, verify) as stats,
    ):
        trial.train(train_data=data)
    assert not stats.completed and trial.global_step == 0 and not trial.optimizer.state


@pytest.mark.parametrize("verify", [True, False])
def test_inference_batch_cannot_bypass_record_capacity(trial, verify):
    raw = batch_with_record("anchorless", 33, relation=False)
    inputs = trial.processor.collate_fn_inference(
        [(r["input"], r["output"]) for r in raw],
        architecture="boundary",
        build_targets=False,
    )
    assert inputs.targets is None
    with (
        installed(trial, True),
        pytest.raises(RuntimeError, match="earlier auxiliary"),
        control(trial, 25, verify) as stats,
    ):
        with pytest.raises(ValueError, match="build_targets=True"):
            trial._backward_one(inputs, 0, False, None)
        trial._optimizer_step()
    assert not stats.completed and trial.global_step == 0
    assert all(p.grad is None for p in trial.model.parameters())


@pytest.mark.parametrize("case", ["classification", "negative", "disabled"])
def test_optional_candidates(trial, case):
    data = rows()
    if case == "classification":
        for row in data:
            row["output"] = _classification()
    if case == "disabled":
        data = batch_with_record()
        trial.model.enable_records = trial.model.enable_relations = False

    with (
        installed(trial, True),
        trial.model.register_forward_pre_hook(_disable_candidates, with_kwargs=True),
        control(trial, 25, True) as stats,
    ):
        trial.train(train_data=data)
    assert stats.completed == {25: 1} and trial.global_step == 1


@pytest.mark.parametrize("failure", ["missing", "infinite", None])
def test_keyword_evaluation_checks_only_supervised_outputs(trial, failure):
    def change_loss(module, args, output):
        if not module.training and output.total_loss is not None:
            if failure == "missing":
                return {}
            if failure == "infinite":
                return {"total_loss": torch.tensor(float("inf"))}

    data = rows("North")
    with (
        trial.model.register_forward_hook(change_loss),
        pytest.raises(RuntimeError, match="evaluation loss")
        if failure
        else nullcontext(),
        control(trial, 25, True),
    ):
        trial.train(train_data=data)
        trial.model.eval()
        with torch.no_grad():
            supervised = batch(trial, data, train=False)
            assert supervised.targets is not None
            result = trial.model(batch=supervised)
            if not failure:
                assert torch.equal(
                    result.total_loss, trial.model(supervised).total_loss
                )
                inputs = trial.processor.collate_fn_inference(
                    [(data[0]["input"], data[0]["output"])],
                    architecture="boundary",
                    build_targets=False,
                )
                assert trial.model(batch=inputs).total_loss is None


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("build", [True, False])
def test_classification_targets(tmp_path, verify, build):
    t, _ = _fresh(tmp_path)
    b = t.processor.collate_fn_inference(
        [("North sells tea.", _classification()) for _ in range(32)],
        architecture="boundary",
        build_targets=build,
    )
    assert (b.targets is not None) == build
    labels = [
        gold[j]
        for gold, tasks in zip(b.structure_labels, b.task_types, strict=True)
        for j, task in enumerate(tasks)
        if task == "classifications"
    ]
    assert len(labels) == 32 and sum(map(sum, labels)) == (32 if build else 0)
    visits = []
    with (
        installed(t, True),
        t.model.encoder.register_forward_pre_hook(lambda *_: visits.append(True)),
        pytest.raises(ValueError, match="build_targets=True")
        if not build
        else nullcontext(),
        control(t, 25, verify) as stats,
    ):
        t._backward_one(b, 0, False, None)
        assert t._optimizer_step()
    assert len(visits) == stats.completed.total() == int(build)
    assert bool(t.optimizer.state) == build


@pytest.mark.parametrize(
    "site,verify",
    [
        *product(("backward", "input", "update", "after_backward"), (True, False)),
        ("evaluation", True),
    ],
)
def test_caught_trial_failure_blocks_all_paths(tmp_path, site, verify):
    t, _ = _fresh(tmp_path)
    b = batch(t, rows("North"))
    before = _snapshot(t.model.state_dict())
    error = torch.cuda.OutOfMemoryError("mid-backward")

    def fail(grad):
        raise error

    with (
        installed(t, True),
        pytest.raises(RuntimeError, match="earlier"),
        control(t, 14, verify) as stats,
    ):
        if site == "backward":
            with (
                t.model.encoder.layers[12].mlp.Wi.weight.register_hook(fail),
                pytest.raises(type(error)) as caught,
            ):
                t._backward_one(b, 0, False, None)
            assert caught.value is error
            assert any(p.grad is not None for p in t.model.parameters())
            assert stats.attempted == {14: 1} and not stats.completed
        elif site == "after_backward":

            def detach(module, args, out):
                return {"total_loss": out.total_loss.detach()}

            with (
                t.model.register_forward_hook(detach),
                pytest.raises(RuntimeError, match="total_loss"),
            ):
                t._backward_one(b, 0, False, None)
            assert not stats.completed
        elif site == "input":
            data = rows(n=2)
            data[-1]["output"]["entities"] = {}
            with pytest.raises(RuntimeError, match="supervised task"):
                batch(t, data, train=False)
        elif site == "evaluation":
            t.model.eval()
            with (
                t.model.register_forward_hook(lambda *_: {}, prepend=True),
                pytest.raises(RuntimeError, match="evaluation loss"),
            ):
                t.model(batch=b)
            t.model.train()
        else:
            t._backward_one(b, 0, False, None)
            with (
                patch.object(t.config, "max_grad_norm", 0),
                pytest.raises(RuntimeError, match="max_grad_norm"),
            ):
                t._optimizer_step()

        for op in (
            t._optimizer_step,
            lambda: t.model(b),
            lambda: t._backward_one(b, 1, False, None),
            lambda: batch(t, rows("North")),
        ):
            with pytest.raises(RuntimeError, match="earlier"):
                op()
    assert _snapshot(t.model.state_dict()) == before
    assert not t.optimizer.state and t.global_step == 0


@pytest.mark.parametrize(
    "path", ["direct", "timing", "backward", "timing_backward", "flushed"]
)
def test_training_combined_overflow(tmp_path, path):
    t, _ = _fresh(tmp_path)
    data = rows("North")
    data[0]["output"].update(_classification())
    b = batch(t, data)

    def large(module, args, out):
        out.total_loss = out.total_loss * 0 + 3.39e38

    def logits(module, args, out):
        return out * 0 + 1e38

    delayed = path in ("timing_backward", "flushed")
    count = 2 if path == "flushed" else 1
    failure = (
        pytest.raises(FloatingPointError, match="non-finite micro-batch")
        if delayed
        else pytest.raises(RuntimeError, match="Nonfinite loss")
    )
    if path == "flushed":
        failure = pytest.raises(RuntimeError, match="Nonfinite loss or gradient norm")
    with (
        installed(t, True),
        failure,
        control(t, 25, not delayed and path != "timing", count) as stats,
    ):
        if path == "timing":
            # Satisfy the trial's backward count before the direct call.
            t._backward_one(b, 0, False, None)
            t.model.zero_grad(set_to_none=True)
        with (
            t.model.boundary_head.register_forward_hook(large),
            t.model.classifier.register_forward_hook(logits),
        ):
            if delayed:
                reported = t._backward_one(b, 0, False, None)
                assert reported.item() == 0 and not t._loss_finite_flag
                assert torch.isinf(t._last_train_outputs.total_loss)
                assert t._skip_counter.item() == 1
                t.model.zero_grad(set_to_none=True)
            elif path == "backward":
                t._backward_one(b, 0, False, None)
            else:
                result = t.model(batch=b)
                assert path == "timing"
                assert torch.isfinite(result.losses["classification_loss"])
                assert torch.isinf(result.total_loss)
        if path == "flushed":
            with pytest.raises(FloatingPointError, match="non-finite micro-batch"):
                t._flush_delayed_counters()
            assert t._skip_counter.item() == 0
            loss = t._backward_one(b, 1, False, None)
            assert torch.isfinite(loss) and t._loss_finite_flag
            t.model.zero_grad(set_to_none=True)
        assert path == "timing" or delayed
    assert stats.completed.total() == (count if path == "timing" or delayed else 0)
    assert all(p.grad is None for p in t.model.parameters())


@pytest.mark.parametrize("during", ["backward", "update"])
def test_reentrant_update_fails_before_adamw(tmp_path, during):
    t, _ = _fresh(tmp_path)
    b = batch(t, rows("North"))
    attempts = []

    def reenter(*args):
        attempts.append(True)
        if len(attempts) == 1:
            t._optimizer_step()

    with (
        installed(t, True),
        pytest.raises(RuntimeError, match="earlier"),
        control(t, 0, True),
    ):
        if during == "backward":
            with (
                t.model.encoder.layers[12].mlp.Wi.weight.register_hook(reenter),
                pytest.raises(RuntimeError, match="incomplete backward"),
            ):
                t._backward_one(b, 0, False, None)
        else:
            t._backward_one(b, 0, False, None)
            with (
                t.optimizer.register_step_pre_hook(reenter),
                pytest.raises(RuntimeError, match="already in progress"),
            ):
                t._optimizer_step()
        with pytest.raises(RuntimeError, match="earlier"):
            t._optimizer_step()
    assert attempts == [True] and not t.optimizer.state


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("same", [True, False])
def test_pre_hook_cannot_steal_trainer_forward(trial, verify, same):
    model = trial.model
    main = batch(trial, rows("North"))
    probe = main if same else batch(trial, rows("tea"))
    calls = []

    def nested(module, args):
        if not calls:
            calls.append("pre")
            with torch.no_grad():
                module(batch=probe)

    rng = torch.get_rng_state()
    with (
        model.encoder.register_forward_pre_hook(lambda *_: calls.append("encoder")),
        pytest.raises(RuntimeError, match="forward already in progress"),
        control(trial, 25, verify) as counts,
        model.register_forward_pre_hook(nested, prepend=True),
    ):
        trial._backward_one(main, 0, False, None)
    assert calls == ["pre"]
    assert torch.equal(torch.get_rng_state(), rng)
    assert not counts.completed and trial.global_step == 0
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("site", ["model", "encoder", "post"])
def test_caught_nested_call_invalidates_direct_forward(trial, site):
    model = trial.model
    b = batch(trial, rows("North"))
    calls = []

    def nested(*args):
        if not calls:
            calls.append("nested")
            rng = torch.get_rng_state()
            with pytest.raises(RuntimeError, match="forward already in progress"):
                model(b)
            assert torch.equal(torch.get_rng_state(), rng)

    register = {
        "model": model.register_forward_pre_hook,
        "encoder": model.encoder.register_forward_pre_hook,
        "post": model.register_forward_hook,
    }[site]
    with (
        register(nested),
        pytest.raises(RuntimeError, match="earlier"),
        control(trial, 25, False),
    ):
        with pytest.raises(RuntimeError, match="earlier"):
            model(b)
        assert calls == ["nested"]
        with pytest.raises(RuntimeError, match="earlier"):
            trial._optimizer_step()


def test_pre_hook_cannot_substitute_another_training_batch(trial):
    main = batch(trial, rows("North"))
    other = batch(trial, rows("tea"))
    with (
        trial.model.register_forward_pre_hook(lambda *_: (other,)),
        pytest.raises(RuntimeError, match="Unexpected model forward"),
        control(trial, 25, False),
    ):
        trial._backward_one(main, 0, False, None)


def test_backward_hook_cannot_run_a_second_forward(trial):
    model = trial.model
    b = batch(trial, rows("North"))
    visits = []

    def nested(grad):
        model(b)

    with (
        model.encoder.register_forward_pre_hook(lambda *_: visits.append(1)),
        model.encoder.layers[0].mlp.Wi.weight.register_hook(nested),
        pytest.raises(RuntimeError, match="Unexpected model forward"),
        control(trial, 25, False),
    ):
        trial._backward_one(b, 0, False, None)
    assert visits == [1]


def test_custom_call_is_preserved_on_failed_installation(trial):
    model = trial.model
    with patch.object(model, "_call_impl", model._call_impl) as custom:
        with (
            pytest.raises(RuntimeError, match="Custom model call"),
            control(trial, 25, True),
        ):
            pytest.fail("Custom model dispatch bypassed the guard")
        assert model._call_impl is custom
