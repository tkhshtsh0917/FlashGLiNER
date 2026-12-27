"""Exercise the upstream train loop, including the path that skips OOMs."""

import pytest
import torch

from flashgliner import fast_records
from flashgliner.checkpointing import Limits, Policy
from flashgliner.checkpointing.trainer import checkpoint_trial

from .test_training import make_trainer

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


@pytest.mark.parametrize("guarded", [False, True])
def test_oom_stops_before_replacement(training, guarded):
    trainer, rows = training
    calls = 0
    failures = []

    def fail_once(module, args):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise torch.cuda.OutOfMemoryError("injected on CPU")

    with trainer.model.register_forward_pre_hook(fail_once):
        if guarded:
            with (
                pytest.raises(torch.cuda.OutOfMemoryError, match="injected"),
                checkpoint_trial(trainer, SMALL, expected_batches=2) as stats,
            ):
                trainer.train(train_data=rows)
            assert calls == 1 and trainer.global_step == 0
            assert stats.attempted == {0: 1} and not stats.completed
        else:
            # Count the upstream error callback without logging input examples.
            def count_only(batch, *, data_loader_step, error):
                failures.append((data_loader_step, type(error)))

            trainer._record_failed_batch = count_only
            try:
                trainer.train(train_data=rows)
            finally:
                del trainer._record_failed_batch
            assert failures == [(0, torch.cuda.OutOfMemoryError)]
            assert calls == 3 and trainer.global_step == 2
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
