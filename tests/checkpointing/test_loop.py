"""Exercise the upstream train loop, including the path that skips OOMs."""

from unittest.mock import patch

import pytest
import torch
from gliner2.processing.targets import TargetCapacityError

from flashgliner import fast_records
from flashgliner.checkpointing import Limits, Policy
from flashgliner.checkpointing.trainer import _trial, checkpoint_trial

from .test_training import make_batch, make_trainer

SMALL = Policy(gc0=(Limits(1024, 1024, 32, 1024),))


@pytest.fixture
def training(tmp_path):
    trainer = make_trainer(tmp_path)
    trainer.config.max_steps = 2
    trainer.config.num_epochs = 1
    trainer.config.pin_memory = False
    trainer.config.eval_strategy = "no"
    # Three batches for two updates. A dropped batch can be silently replaced.
    rows = [
        {"input": "North sells tea.", "output": {"entities": {"shop": ["North"]}}}
        for _ in range(96)
    ]
    fast_records.apply()
    try:
        yield trainer, rows
    finally:
        fast_records.revert()
        if trainer.progress_bar is not None:
            trainer.progress_bar.close()
        assert "_backward_one" not in vars(trainer)
        assert "_record_failed_batch" not in vars(trainer)
        assert not list(tmp_path.rglob("failed_batches*.jsonl"))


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
        inject = patch.object(trainer, "_optimizer_step", fail)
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
        patch.object(
            trainer, "_optimizer_step", wraps=trainer._optimizer_step
        ) as update,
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
