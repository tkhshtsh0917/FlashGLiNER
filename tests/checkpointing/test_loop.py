"""Exercise the upstream train loop, including the path that skips OOMs."""

from functools import partial
from inspect import signature
from unittest.mock import patch

import pytest
import torch
from gliner2.processing.targets import TargetCapacityError
from gliner2.training.trainer import ExtractorCollator

from flashgliner.checkpointing.trainer import _trial, checkpoint_trial

from .test_inputs import SMALL
from .test_training import make_batch


@pytest.mark.parametrize("during_next", [False, True])
def test_train_reference_cannot_outlive_trial(training, during_next):
    trainer, rows = training
    original = signature(trainer.train)
    with checkpoint_trial(trainer, SMALL, expected_batches=2):
        old = trainer.train
        assert signature(old) == original
        old(train_data=rows)
    later = partial(old, train_data=rows)
    optimizer = trainer.optimizer

    def reject():
        with pytest.raises(RuntimeError, match="Expired checkpoint trial"):
            later()
        assert trainer.optimizer is optimizer and trainer.global_step == 2

    if during_next:
        with checkpoint_trial(trainer, SMALL, expected_batches=2):
            reject()
            trainer.train(train_data=rows)
    else:
        reject()
    assert trainer.global_step == 2 and "train" not in vars(trainer)


def test_cpu_autocast_cannot_override_trial(training):
    trainer, _ = training
    b = make_batch(trainer)
    with (
        pytest.raises(RuntimeError, match="earlier"),
        checkpoint_trial(trainer, SMALL, expected_batches=1) as stats,
        torch.autocast("cpu"),
    ):
        with pytest.raises(RuntimeError, match="CPU autocast"):
            trainer._backward_one(b, 0, False, None)
    assert not stats.attempted and not stats.completed
    assert all(p.grad is None for p in trainer.model.parameters())
    with (
        torch.autocast("cpu"),
        torch.autocast("cpu", enabled=False),
        checkpoint_trial(trainer, SMALL, expected_batches=1) as stats,
    ):
        trainer._backward_one(b, 0, False, None)
    assert stats.completed == {0: 1}


def test_train_and_reject_stale_model(training, tmp_path):
    trainer, rows = training
    with checkpoint_trial(trainer, SMALL, expected_batches=2) as stats:
        trainer.train(train_data=rows)
    assert stats.attempted == stats.completed == {0: 2}
    assert trainer.global_step == 2
    old = trainer.model
    with (
        pytest.raises(RuntimeError, match="Model changed"),
        checkpoint_trial(trainer, SMALL, expected_batches=1),
    ):
        trainer.load_checkpoint(str(tmp_path / "final"))
        assert trainer.model is not old
        trainer._backward_one(None, 0, False, None)
    assert "_flashgliner_checkpoint_trial" not in vars(old.encoder)


@pytest.mark.parametrize("guard", ["trial", "restored", "count_only"])
def test_oom_stops_before_replacement(training, guard):
    trainer, rows = training
    calls = 0
    failures = []

    def fail_once(module, args):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise torch.cuda.OutOfMemoryError("injected on CPU")

    if guard != "trial":
        # Leave a successful trial on the same trainer before normal training.
        with checkpoint_trial(trainer, SMALL, expected_batches=1):
            trainer._backward_one(make_batch(trainer), 0, False, None)
        trainer.model.zero_grad(set_to_none=True)
        assert "_record_failed_batch" not in vars(trainer)

    def monitor(batch, *, data_loader_step, error):
        failures.append((data_loader_step, type(error)))
        if guard == "restored":
            raise error

    with trainer.model.register_forward_pre_hook(fail_once):
        if guard == "trial":
            with (
                pytest.raises(torch.cuda.OutOfMemoryError, match="injected"),
                checkpoint_trial(trainer, SMALL, expected_batches=2) as stats,
            ):
                trainer.train(train_data=rows)
            assert stats.attempted == {0: 1} and not stats.completed
        else:
            # Avoid writing sample data, including in the skip control.
            with patch.object(trainer, "_record_failed_batch", monitor):
                if guard == "restored":
                    with pytest.raises(torch.cuda.OutOfMemoryError, match="injected"):
                        trainer.train(train_data=rows)
                else:
                    trainer.train(train_data=rows)
            assert failures == [(0, torch.cuda.OutOfMemoryError)]
    if guard == "count_only":
        assert calls == 3 and trainer.global_step == 2
    else:
        assert calls == 1 and trainer.global_step == 0
    assert all(layer.gradient_checkpointing for layer in trainer.model.encoder.layers)


@pytest.mark.parametrize("phase", ["backward", "optimizer", "evaluation"])
def test_oom_preserves_exception_and_progress(training, phase):
    trainer, rows = training
    error = torch.cuda.OutOfMemoryError("injected on CPU")

    def fail(*args):
        raise error

    if phase == "backward":
        weight = trainer.model.encoder.layers[0].mlp.Wi.weight
        inject = weight.register_hook(fail)
    elif phase == "optimizer":
        inject = patch.object(torch.optim.AdamW, "step", fail)
    else:
        trainer.config.eval_strategy = "steps"
        trainer.config.eval_steps = 1
        inject = patch.object(trainer, "compute_metrics", fail)

    with (
        inject,
        pytest.raises(torch.cuda.OutOfMemoryError) as exc,
        checkpoint_trial(trainer, SMALL, expected_batches=2) as stats,
    ):
        trainer.train(train_data=rows, eval_data=rows[:8])
    assert exc.value is error
    assert stats.attempted == {0: 1}
    assert stats.completed.total() == (0 if phase == "backward" else 1)
    assert trainer.global_step == (1 if phase == "evaluation" else 0)
    assert all(layer.gradient_checkpointing for layer in trainer.model.encoder.layers)


def test_nonfinite_is_not_counted_as_completion(training):
    trainer, rows = training

    def nan_loss(module, args, result):
        return {"total_loss": result.get("total_loss") * float("nan")}

    with (
        trainer.model.register_forward_hook(nan_loss),
        pytest.raises(RuntimeError, match="Nonfinite loss"),
        checkpoint_trial(trainer, SMALL, expected_batches=2) as stats,
    ):
        trainer.train(train_data=rows)
    assert stats.attempted == {0: 1} and not stats.completed
    assert trainer.global_step == 0


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("fault", ["missing", "detached"])
def test_invalid_loss_stops_before_optimizer(training, verify, fault):
    trainer, rows = training

    def invalid_output(module, args, result):
        if fault == "missing":
            return {}
        return {"total_loss": result["total_loss"].detach()}

    with (
        trainer.model.register_forward_hook(invalid_output),
        patch.object(torch.optim.AdamW, "step", autospec=True) as update,
        pytest.raises(RuntimeError, match="total_loss"),
        _trial(trainer, SMALL, 2, False, cuda=False, verify=verify) as stats,
    ):
        trainer.train(train_data=rows)
    update.assert_not_called()
    assert trainer.global_step == 0
    assert stats.attempted == {0: 1} and not stats.completed


def test_over_capacity_stops_before_backward(training):
    trainer, rows = training
    trainer.model.config.boundary_head["max_gold_per_query"] = 1
    for row in rows:
        row["output"]["entities"]["shop"].append("tea")
    with (
        pytest.raises(TargetCapacityError),
        checkpoint_trial(trainer, SMALL, expected_batches=2) as stats,
    ):
        trainer.train(train_data=rows)
    assert not stats.attempted and not stats.completed
    assert trainer.global_step == 0


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("after_eval", [False, True])
def test_debug_change_cannot_write_data(training, tmp_path, verify, after_eval):
    t, rows = training
    if after_eval:
        t.config.eval_strategy = "steps"
        t.config.eval_steps = 1

        def enable_debug(model, dataset):
            t.config.debug_global_steps = [1]
            return {}

        t.compute_metrics = enable_debug
    with (
        pytest.raises(RuntimeError, match="Debug batch recording"),
        _trial(t, SMALL, 2, False, cuda=False, verify=verify) as stats,
    ):
        if not after_eval:
            t.config.debug_global_steps = [0]
        t.train(train_data=rows, eval_data=rows[:8])
    assert (
        stats.completed.total()
        == stats.attempted.total()
        == t.global_step
        == int(after_eval)
    )
    assert not list(tmp_path.rglob("debug_batches*.jsonl"))


@pytest.mark.parametrize("verify", [True, False])
def test_reject_partial_training_batch(training, verify):
    t, rows = training
    with (
        pytest.raises(RuntimeError, match="row_count"),
        _trial(t, SMALL, 1, False, cuda=False, verify=verify) as counts,
    ):
        t.train(train_data=rows[:31])
    assert t.global_step == 0 and not counts.attempted and not counts.fallbacks


@pytest.mark.parametrize(
    "site,value", [(0, float("nan")), (24, float("inf")), ("head", float("-inf"))]
)
def test_nonfinite_final_gradient_stops_before_update(training, site, value):
    t, rows = training
    t.config.max_steps = 1
    if site == "head":
        weight = (
            t.model.boundary_head.boundary_query_head.start_boundary_projection.weight
        )
    else:
        weight = t.model.encoder.layers[site].mlp.Wi.weight
    with (
        weight.register_hook(lambda g: torch.full_like(g, value)),
        pytest.raises(RuntimeError, match="Nonfinite parameter gradient"),
        checkpoint_trial(t, SMALL, expected_batches=1) as stats,
    ):
        t.train(train_data=rows)
    assert t._loss_finite_flag and stats.attempted == {0: 1} and not stats.completed
    assert t.global_step == 0 and not t.optimizer.state


@pytest.mark.parametrize("missing", [True, False])
def test_supervised_evaluation_requires_finite_loss(training, missing):
    t, rows = training
    t.config.eval_strategy = "steps"
    t.config.eval_steps = 1

    def break_loss(model, args, outputs):
        if not model.training:
            return (
                {} if missing else {"total_loss": outputs["total_loss"] * float("nan")}
            )

    with (
        t.model.register_forward_hook(break_loss),
        pytest.raises(RuntimeError, match="evaluation loss"),
        checkpoint_trial(t, SMALL, expected_batches=2) as stats,
    ):
        t.train(train_data=rows, eval_data=rows[:8])
    assert t.global_step == 1 and stats.completed == {0: 1}
    assert not t.eval_metrics_history


def test_reject_corrupted_optimizer_result(training):
    t, rows = training
    original = torch.optim.AdamW.step

    def broken(optimizer):
        result = original(optimizer)
        with torch.no_grad():
            t.model.encoder.layers[-1].mlp.Wi.weight.fill_(float("nan"))
        return result

    with (
        patch.object(torch.optim.AdamW, "step", broken),
        pytest.raises(RuntimeError, match="Nonfinite parameter after optimizer"),
        checkpoint_trial(t, SMALL, expected_batches=2) as stats,
    ):
        t.train(train_data=rows)
    # A completed backward does not prove a valid optimizer step.
    assert stats.completed == {0: 1} and t.global_step == 0


@pytest.mark.parametrize("on_class", [True, False])
def test_optimizer_override_cannot_skip_updates(trial, on_class):
    target = type(trial) if on_class else trial
    with (
        patch.object(target, "_optimizer_step", lambda *args: False),
        pytest.raises(RuntimeError, match=r"override.*_optimizer_step"),
        checkpoint_trial(trial, SMALL, expected_batches=1),
    ):
        pytest.fail("Allowed a custom optimizer step")


@pytest.mark.parametrize(
    "name,value",
    [
        ("max_grad_norm", 0.0),
        ("max_grad_norm", -1.0),
        ("max_grad_norm", float("inf")),
        ("max_grad_norm", 1e-60),
        ("adam_epsilon", 1e-60),
    ],
)
def test_optimizer_limits_must_survive_fp32(trial, name, value):
    setattr(trial.config, name, value)
    with (
        pytest.raises(RuntimeError, match="finite positive " + name),
        checkpoint_trial(trial, SMALL, expected_batches=1),
    ):
        pytest.fail("Invalid optimizer configuration")


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("norm", [1, 0.25, float("nan"), torch.tensor(float("inf"))])
def test_scalar_gradient_norm(training, verify, norm):
    from contextlib import nullcontext

    t, rows = training
    clip = torch.nn.utils.clip_grad_norm_
    invalid = not torch.isfinite(torch.as_tensor(norm))
    calls = 0

    def report(*args, **kwargs):
        nonlocal calls
        calls += 1
        real = clip(*args, **kwargs)
        return norm if calls == 1 else real

    with (
        patch.object(torch.nn.utils, "clip_grad_norm_", report),
        pytest.raises(RuntimeError, match="gradient norm")
        if invalid
        else nullcontext(),
        _trial(t, SMALL, 2, False, cuda=False, verify=verify),
    ):
        t.train(train_data=rows)
        assert not (invalid and verify)
    assert calls == (1 if invalid and verify else 2)


def test_timing_rejects_nonfinite_gradient_at_exit(training):
    t, rows = training
    t.config.max_steps = 1
    weight = t.model.encoder.layers[0].mlp.Wi.weight
    with (
        weight.register_hook(lambda g: torch.full_like(g, float("nan"))),
        pytest.raises(RuntimeError, match="gradient norm"),
        _trial(t, SMALL, 1, False, cuda=False, verify=False),
    ):
        t.train(train_data=rows)
        assert t.global_step == 1 and t._loss_finite_flag
        assert not torch.isfinite(t._last_grad_norm)


def test_timing_cannot_clear_nonfinite_by_catching_log_failure(training):
    t, rows = training
    t.config.max_steps = t.config.logging_steps = 1

    def inject(module, args, output):
        output.total_loss = output.total_loss + float("nan")

    with (
        t.model.register_forward_hook(inject),
        pytest.raises(RuntimeError, match="Nonfinite loss"),
        _trial(t, SMALL, 1, False, cuda=False, verify=False),
    ):
        with pytest.raises(FloatingPointError):
            t.train(train_data=rows)
        assert not t._skip_counter.item()


@pytest.mark.parametrize("verify", [True, False])
def test_caught_train_error_after_last_backward_invalidates_trial(training, verify):
    trainer, data = training
    trainer.config.max_steps = 1
    collate = ExtractorCollator.__call__

    def drop_ordinals(self, items):
        # Like pin_memory(), to() copies the batch without its dynamic row IDs.
        return collate(self, items).to("cpu")

    with (
        patch.object(ExtractorCollator, "__call__", drop_ordinals),
        pytest.raises(RuntimeError, match="earlier training run"),
        _trial(trainer, SMALL, 1, False, cuda=False, verify=verify) as counts,
    ):
        with pytest.raises(ValueError, match="consumed row ordinals"):
            trainer.train(train_data=data, row_order_attempt_id="attempt")
        assert counts.completed == {0: 1} and trainer.global_step == 0
        assert any(p.grad is not None for p in trainer.model.parameters())
        for operation in (
            trainer._optimizer_step,
            lambda: trainer.model(make_batch(trainer)),
            lambda: trainer.train(train_data=data),
        ):
            with pytest.raises(RuntimeError, match="earlier training run"):
                operation()
    assert trainer.global_step == 0 and not trainer.optimizer.state


def test_caught_final_save_error_invalidates_completed_run(training):
    trainer, data = training
    trainer.config.max_steps = 1
    error = OSError("failed to write checkpoint")
    with (
        patch.object(trainer, "_save_checkpoint", side_effect=error),
        pytest.raises(RuntimeError, match="earlier training run"),
        checkpoint_trial(trainer, SMALL, expected_batches=1) as counts,
    ):
        with pytest.raises(OSError) as caught:
            trainer.train(train_data=data)
        assert caught.value is error
        assert counts.completed.total() == trainer.global_step == 1
