"""Isolate global state changed by Trainer construction and seed setup."""

import random
from contextlib import ExitStack

import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def isolated_seed():
    with ExitStack() as stack:
        stack.enter_context(torch.random.fork_rng(devices=[]))
        stack.callback(np.random.set_state, np.random.get_state())
        stack.callback(random.setstate, random.getstate())
        stack.callback(
            torch.set_deterministic_debug_mode, torch.get_deterministic_debug_mode()
        )
        stack.callback(
            torch.set_float32_matmul_precision, torch.get_float32_matmul_precision()
        )
        stack.callback(
            setattr,
            torch.backends.cudnn,
            "deterministic",
            torch.backends.cudnn.deterministic,
        )
        stack.callback(
            setattr, torch.backends.cudnn, "benchmark", torch.backends.cudnn.benchmark
        )
        torch.random.default_generator.manual_seed(42)
        yield


@pytest.fixture
def dedicated(tmp_path):
    from .test_training import make_trainer

    t = make_trainer(tmp_path)
    encoder = t.model.encoder
    layers = tuple(encoder.layers)
    head = t.model.boundary_head
    hooks = [
        (dict(m._forward_pre_hooks), dict(m._forward_hooks))
        for m in (t.model, head, *layers)
    ]
    try:
        yield t
    finally:
        if t.progress_bar is not None:
            t.progress_bar.close()
        assert "_flashgliner_checkpoint_trial" not in vars(encoder)
        assert (
            not {
                "_flashgliner_checkpoint_trial",
                "train",
                "_prepare_data",
                "_backward_one",
                "_record_failed_batch",
                "_record_debug_batch",
                "_optimizer_step",
            }
            & vars(t).keys()
        )
        assert (
            not {
                "collate_fn_train",
                "collate_fn_inference",
                "_build_outputs",
                "_wrap_classification_fields",
            }
            & vars(t.processor).keys()
        )
        assert "_compute_losses" not in vars(head)
        assert (
            not {
                "_call_impl",
                "forward",
                "_record_loss",
                "_relation_loss",
                "_classification_loss",
            }
            & vars(t.model).keys()
        )
        assert hooks == [
            (m._forward_pre_hooks, m._forward_hooks) for m in (t.model, head, *layers)
        ]
        assert not list(tmp_path.rglob("failed_batches*.jsonl"))
        assert not list(tmp_path.rglob("debug_batches*.jsonl"))


@pytest.fixture
def trial(dedicated):
    dedicated.config.max_steps = dedicated.config.num_epochs = 1
    dedicated.config.pin_memory = False
    dedicated.config.eval_strategy = "no"
    return dedicated


@pytest.fixture
def trainer(dedicated):
    from flashgliner import fast_records

    fast_records.apply()
    try:
        yield dedicated
    finally:
        fast_records.revert()


@pytest.fixture
def training(trainer):
    from .test_inputs import rows

    trainer.config.max_steps = 2
    trainer.config.num_epochs = 1
    trainer.config.pin_memory = False
    trainer.config.eval_strategy = "no"
    # Three batches for two updates. Detect replacement of a failed batch.
    return trainer, rows("North", n=96)
