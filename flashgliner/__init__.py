"""Opt-in accelerators for GLiNER2 boundary models."""

from importlib import import_module
from typing import TYPE_CHECKING

from .harness import InferenceSession, inference_harness

if TYPE_CHECKING:
    from . import fast_records

__all__ = ["InferenceSession", "fast_records", "inference_harness"]


def __getattr__(name: str):
    # Keep the package import independent of PyTorch and GLiNER2.
    if name == "fast_records":
        return import_module(".fast_records", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
