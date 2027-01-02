"""Run the distributed two-update example on CPU with fresh optimizer state."""

import random
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch

from flashgliner import fast_records


@pytest.fixture
def example():
    path = Path(__file__).resolve().parents[1] / "examples/verify_record_training.py"
    module = ModuleType("record_example")
    module.__file__ = str(path)
    exec(compile(path.read_bytes(), str(path), "exec"), vars(module))
    states = (
        random.getstate(),
        np.random.get_state(),
        torch.get_deterministic_debug_mode(),
    )
    with torch.random.fork_rng(devices=[]):
        try:
            torch.use_deterministic_algorithms(True)
            yield module
        finally:
            random.setstate(states[0])
            np.random.set_state(states[1])
            torch.set_deterministic_debug_mode(states[2])


def test_record_update_parity(example):
    upstream = example.run_updates()
    assert upstream == example.run_updates(observe=False)
    fast_records.apply()
    try:
        assert upstream == example.run_updates()
        assert upstream == example.run_updates(observe=False)
    finally:
        fast_records.revert()
    assert upstream == example.run_updates()
