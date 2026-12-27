"""Exercise process-wide ownership with independently loaded patch copies."""

from concurrent.futures import ThreadPoolExecutor
from functools import wraps
from importlib import reload
from importlib.util import module_from_spec, spec_from_file_location
from threading import Barrier

import gliner2
import pytest
from gliner2.models.boundary import records

from flashgliner import fast_records

TARGETS = [(records.RecordHead, "forward_group"), (records, "_span_index")]
if gliner2.__version__ in ("2.2.0", "2.2.2"):
    TARGETS.append((records, "_list_field_bce"))


def functions():
    return tuple(vars(obj)[key] for obj, key in TARGETS)


def copy_module():
    spec = spec_from_file_location("notebook_patch", fast_records.__file__)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def original():
    initial = functions()
    try:
        yield initial
        assert functions() == initial
        assert "_flashgliner_record_owner" not in vars(records)
    finally:
        for (obj, key), fn in zip(TARGETS, initial, strict=True):
            setattr(obj, key, fn)


@pytest.mark.parametrize("copy_first", [False, True])
@pytest.mark.parametrize("owner_first", [False, True])
def test_duplicate_owner_and_both_exit_orders(original, copy_first, owner_first):
    a, b = fast_records, copy_module()
    if copy_first:
        a, b = b, a
    try:
        a.apply()
        installed = functions()
        a.apply()
        assert all(x is not y for x, y in zip(installed, original, strict=True))
        with pytest.raises(RuntimeError, match="already"):
            b.apply()
        assert functions() == installed
    finally:
        first, second = (a, b) if owner_first else (b, a)
        first.revert()
        second.revert()
    assert functions() == original
    b.apply()
    try:
        assert functions()[0] is b._forward_group
    finally:
        b.revert()


def test_reload_keeps_restoration_state(original):
    fast_records.apply()
    try:
        reload(fast_records)
    finally:
        fast_records.revert()
    assert functions() == original
    fast_records.apply()
    fast_records.revert()


@pytest.mark.parametrize("index", range(len(TARGETS)))
def test_preexisting_override_is_untouched(original, index, monkeypatch):
    @wraps(original[index])
    def external(*args, **kwargs):
        return original[index](*args, **kwargs)

    with monkeypatch.context() as mp:
        obj, key = TARGETS[index]
        mp.setattr(obj, key, external)
        before = functions()
        try:
            with pytest.raises(RuntimeError, match=key):
                fast_records.apply()
        finally:
            fast_records.revert()
        assert functions() == before
    fast_records.apply()
    fast_records.revert()


@pytest.mark.parametrize("index", range(len(TARGETS)))
def test_late_override_survives_revert(original, index):
    obj, key = TARGETS[index]
    external = object()
    fast_records.apply()
    setattr(obj, key, external)
    try:
        with pytest.raises(RuntimeError, match=key):
            fast_records.apply()
    finally:
        with pytest.raises(RuntimeError, match=key):
            fast_records.revert()
    expected = list(original)
    expected[index] = external
    assert functions() == tuple(expected)
    fast_records.revert()
    assert functions() == tuple(expected)
    setattr(obj, key, original[index])
    fast_records.apply()
    fast_records.revert()


def test_external_restoration_is_harmless(original):
    fast_records.apply()
    obj, key = TARGETS[-1]
    setattr(obj, key, original[-1])
    fast_records.revert()


def test_concurrent_install_has_one_owner(original):
    modules = (fast_records, copy_module())
    barrier = Barrier(2, timeout=10)

    def attempt(module):
        barrier.wait()
        try:
            module.apply()
        except RuntimeError:
            return False
        return True

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            winners = list(pool.map(attempt, modules))
        assert sum(winners) == 1
        assert functions()[0] is modules[winners.index(True)]._forward_group
    finally:
        for module in modules:
            module.revert()


def test_interrupted_install_restores_functions_and_ownership(original, monkeypatch):
    def interrupt(obj, name, value):
        if name == "_span_index" and value is fast_records._span_index:
            assert records.RecordHead.forward_group is fast_records._forward_group
            raise KeyboardInterrupt
        setattr(obj, name, value)

    with monkeypatch.context() as mp:
        mp.setattr(fast_records, "setattr", interrupt, raising=False)
        with pytest.raises(KeyboardInterrupt):
            fast_records.apply()
    assert functions() == original
    other = copy_module()
    other.apply()
    other.revert()


def test_missing_torch_operation_fails_before_apply(original, monkeypatch):
    import torch

    monkeypatch.delattr(torch, "nonzero_static")
    try:
        with pytest.raises(RuntimeError, match="nonzero_static"):
            fast_records.apply()
    finally:
        fast_records.revert()
    assert functions() == original


@pytest.mark.parametrize("training", [False, True])
def test_interrupt_during_ownership_claim(training, extractor, original, monkeypatch):
    from flashgliner import harness

    module = fast_records if training else harness
    target = records if training else extractor

    class Interrupted(dict):
        def setdefault(self, key, value):
            vars(target).setdefault(key, value)
            raise KeyboardInterrupt

    def interrupt(obj):
        if obj is target and module._OWNER not in vars(obj):
            return Interrupted(vars(obj))
        return vars(obj)

    with monkeypatch.context() as mp:
        mp.setattr(module, "vars", interrupt, raising=False)
        with pytest.raises(KeyboardInterrupt):
            if training:
                fast_records.apply()
            else:
                with harness.inference_harness(extractor):
                    pytest.fail("Entered after an interrupted claim")
    assert module._OWNER not in vars(target)
    assert functions() == original
