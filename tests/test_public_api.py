"""Exercise the supported API without loading any model weights."""

import importlib.util
import itertools
import subprocess
import sys
from pathlib import Path

import gliner2
import pytest
from gliner2.models.boundary import records

import flashgliner
from flashgliner import InferenceSession, fast_records, inference_harness


def record_functions():
    return (
        records.RecordHead.forward_group,
        records._span_index,
        getattr(records, "_list_field_bce", None),
    )


def test_package_import_has_no_framework_dependencies():
    root = Path(flashgliner.__file__).resolve().parents[1]
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-S",
            "-c",
            """
import sys
sys.path.insert(0, sys.argv[1])
import flashgliner
from flashgliner.diagnostics import InferenceDiagnostics
InferenceDiagnostics()
assert 'gliner2' not in sys.modules
assert 'torch' not in sys.modules
assert 'flashgliner.fast_records' not in sys.modules
assert 'flashgliner.checkpointing' not in sys.modules
""",
            str(root),
        ],
        check=True,
    )


def test_exports_and_defaults(extractor):
    assert set(flashgliner.__all__) == {
        "InferenceSession",
        "fast_records",
        "inference_harness",
    }
    assert set(fast_records.__all__) == {"apply", "revert"}
    assert fast_records.SUPPORTED_GLINER2 == ("2.1.0", "2.2.0", "2.2.2")
    assert gliner2.__version__ in fast_records.SUPPORTED_GLINER2
    with inference_harness(extractor) as session:
        assert isinstance(session, InferenceSession)
        assert session.enabled == session.requested == ("relations", "records")
        assert session.version == gliner2.__version__
        assert not session.fallbacks


@pytest.mark.parametrize("version", ["2.0.0", "2.2.1", "9.9.9", None])
def test_version_rejected_before_changes(monkeypatch, version, extractor):
    model = extractor
    original = vars(model).copy()
    before = record_functions()
    if version is None:
        monkeypatch.delattr(gliner2, "__version__")
    else:
        monkeypatch.setattr(gliner2, "__version__", version)
    with pytest.raises(RuntimeError, match="Unsupported GLiNER2"):
        fast_records.apply()
    with (
        pytest.raises(RuntimeError, match="Unsupported GLiNER2"),
        inference_harness(model),
    ):
        pytest.fail("Entered the context for an unsupported version")
    assert record_functions() == before
    assert vars(model) == original


@pytest.mark.parametrize("patched", [False, True])
@pytest.mark.parametrize("flags", tuple(itertools.product([False, True], repeat=3)))
def test_inference_switches_preserve_record_patch(patched, flags, extractor):
    model = extractor
    original = vars(model).copy()
    before = record_functions()
    options = dict(zip(("relations", "records", "group_decode"), flags, strict=True))
    expected = tuple(name for name, enabled in options.items() if enabled)
    try:
        if patched:
            fast_records.apply()
        active = record_functions()
        assert (active[0] is not before[0]) == patched
        assert (active[1] is not before[1]) == patched
        assert (active[2] is not before[2]) == (
            patched and gliner2.__version__ != "2.1.0"
        )
        with inference_harness(model, **options) as session:
            assert session.model is model
            assert session.enabled == session.requested == expected
            assert record_functions() == active
            assert (
                model.relation_pair_generator is not original["relation_pair_generator"]
            ) == flags[0]
            assert ("_candidate_span_probability" in vars(model)) == flags[1]
            assert ("_decode_records" in vars(model)) == (flags[1] or flags[2])
        assert record_functions() == active
        assert vars(model) == original
    finally:
        if patched:
            fast_records.revert()
    assert record_functions() == before


def test_excluded_training_api_is_absent():
    for module in (flashgliner, flashgliner.harness):
        assert not hasattr(module, "training_harness")
        assert not hasattr(module, "TrainingSession")
    for name in ("_scalar_nll", "_field_batch"):
        assert importlib.util.find_spec(f"flashgliner.{name}") is None
