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
def trial(tmp_path):
    from .test_training import make_trainer

    t = make_trainer(tmp_path)
    t.config.max_steps = t.config.num_epochs = 1
    t.config.pin_memory = False
    t.config.eval_strategy = "no"
    try:
        yield t
    finally:
        if t.progress_bar is not None:
            t.progress_bar.close()
        assert "_prepare_data" not in vars(t)
        assert "_backward_one" not in vars(t)
        assert (
            not {"collate_fn_train", "collate_fn_inference", "_build_outputs"}
            & vars(t.processor).keys()
        )
