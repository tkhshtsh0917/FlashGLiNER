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
