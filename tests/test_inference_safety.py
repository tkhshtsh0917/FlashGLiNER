"""Ensure failed installation cannot change the extractor or its policies."""

from unittest.mock import patch

import pytest
import torch
from gliner2.models.base import QueryLayout
from gliner2.models.boundary.relations import (
    RelationTypeSpec,
    TypedRelationPairGenerator,
)
from gliner2.models.outputs import CandidateTensorBatch

from flashgliner import inference_harness
from flashgliner.diagnostics import InferenceDiagnostics
from flashgliner.fast_relations import BulkRelationPairs


def snapshot(obj):
    return {name: id(value) for name, value in vars(obj).items()}


@pytest.mark.parametrize("group_decode", [False, True])
def test_compiled_wrapper_rejected(extractor, group_decode):
    wrapper = torch.compile(extractor, backend="eager")
    before = snapshot(extractor), snapshot(wrapper)
    with (
        pytest.raises(TypeError, match="unwrapped") as error,
        inference_harness(wrapper, group_decode=group_decode),
    ):
        pytest.fail("Accepted a compiled wrapper")
    assert type(wrapper).__name__ in str(error.value)
    assert (snapshot(extractor), snapshot(wrapper)) == before


def test_in_place_compile_rejected(extractor):
    torch.nn.Module.compile(extractor, backend="eager")
    before = snapshot(extractor)
    with (
        pytest.raises(TypeError, match="unwrapped") as error,
        inference_harness(extractor),
    ):
        pytest.fail("Accepted an in-place compiled extractor")
    assert "in-place compiled BoundaryExtractor" in str(error.value)
    assert snapshot(extractor) == before


def test_exception_nested_session_and_retry(extractor):
    before = snapshot(extractor)
    with (
        pytest.raises(ValueError, match="stop"),
        inference_harness(extractor, group_decode=True),
    ):
        installed = snapshot(extractor)
        with (
            pytest.raises(RuntimeError, match="already active"),
            inference_harness(extractor),
        ):
            pytest.fail("Allowed nested installation")
        assert snapshot(extractor) == installed
        raise ValueError("stop")
    assert snapshot(extractor) == before
    with inference_harness(extractor) as session:
        assert session.enabled == ("relations", "records")
    assert snapshot(extractor) == before


def test_partial_setup_restores_earlier_adapters(extractor):
    before = snapshot(extractor)

    stats = InferenceDiagnostics()

    def fail(model, **kwargs):
        assert isinstance(model.relation_pair_generator, BulkRelationPairs)
        assert "_decode_records" in vars(model)
        raise ValueError("cache setup")

    with (
        patch("flashgliner.record_cache.cached_record_scores", fail),
        pytest.raises(ValueError, match="cache setup"),
        inference_harness(extractor, group_decode=True, diagnostics=stats),
    ):
        pytest.fail("Setup should have failed")
    with pytest.raises(RuntimeError):
        stats.snapshot()
    assert snapshot(extractor) == before


def test_filter_still_excludes_the_only_pair(extractor):
    scores = torch.full((1, 2, 1), 10.0)
    candidates = CandidateTensorBatch(
        torch.tensor([[[[0, 1]], [[2, 3]]]]),
        None,
        scores,
        torch.ones_like(scores, dtype=torch.bool),
        torch.ones(1, 2, dtype=torch.bool),
    )

    def count():
        return len(
            extractor.relation_pair_generator.generate(
                candidates, [QueryLayout(())], [RelationTypeSpec("x", (0,), (1,))]
            )
        )

    generator = extractor.relation_pair_generator
    generate = generator.generate_batched
    assert count() == 1

    def exclude_all(candidates, layouts, schemas, **kwargs):
        return generate(candidates, layouts, [[] for _ in schemas], **kwargs)

    generator.generate_batched = exclude_all
    assert count() == 0
    before = snapshot(extractor)
    with (
        pytest.raises(TypeError, match="generate_batched"),
        inference_harness(extractor, records=False),
    ):
        assert count() == 0
    assert snapshot(extractor) == before
    with inference_harness(extractor, relations=False):
        assert count() == 0
    assert count() == 0


@pytest.mark.parametrize("name", ["generate", "generate_batched", "_candidate_order"])
@pytest.mark.parametrize("on_class", [False, True])
def test_relation_overrides_rejected(extractor, monkeypatch, name, on_class):
    generator = extractor.relation_pair_generator
    target = TypedRelationPairGenerator if on_class else generator
    monkeypatch.setattr(target, name, lambda *args: None, raising=False)
    before = snapshot(extractor), snapshot(generator)
    with pytest.raises(TypeError, match=name), inference_harness(extractor):
        pytest.fail("Ignored custom relation generation")
    assert (snapshot(extractor), snapshot(generator)) == before


@pytest.mark.parametrize("name", ["_decode_records", "_candidate_span_probability"])
@pytest.mark.parametrize("on_class", [False, True])
def test_record_override_rejected_before_relation_install(
    extractor, monkeypatch, name, on_class
):
    target = type(extractor) if on_class else extractor
    monkeypatch.setattr(target, name, lambda *args: None)
    before = snapshot(extractor)
    with (
        patch("flashgliner.fast_relations.bulk_relations") as install,
        pytest.raises(TypeError, match=name),
        inference_harness(extractor),
    ):
        pytest.fail("Ignored a custom Record method")
    install.assert_not_called()
    assert snapshot(extractor) == before
    with inference_harness(extractor, records=False):
        pass
    assert snapshot(extractor) == before


@pytest.mark.parametrize(
    "key", ["relation_pair_generator", "_decode_records", "_candidate_span_probability"]
)
def test_interrupted_assignment_rolls_back(extractor, key, monkeypatch):
    before = snapshot(extractor)
    setter = type(extractor).__setattr__

    def interrupt(self, name, value):
        setter(self, name, value)
        if name == key and self is extractor:
            raise KeyboardInterrupt

    with monkeypatch.context() as mp:
        mp.setattr(type(extractor), "__setattr__", interrupt)
        with (
            pytest.raises(KeyboardInterrupt),
            inference_harness(extractor, group_decode=True),
        ):
            pytest.fail("Setup should have been interrupted")
    assert snapshot(extractor) == before
    with inference_harness(extractor, group_decode=True):
        pass
    assert snapshot(extractor) == before


def test_disabled_and_shared_routes_preserve_custom_methods(extractor):
    extractor.boundary_settings.candidate_pool = "shared"
    extractor._decode_records = object()
    extractor.enable_relations = False
    extractor.relation_pair_generator = object()
    before = snapshot(extractor)
    with inference_harness(extractor, group_decode=True) as session:
        assert not session.enabled
        assert session.fallbacks == {
            "relations.disabled": 1,
            "records.pool": 1,
            "group_decode.pool": 1,
        }
    assert snapshot(extractor) == before


def test_relation_settings_survive_install(extractor):
    generator = extractor.relation_pair_generator
    generator.select_budget = 65536
    with inference_harness(extractor, records=False):
        assert extractor.relation_pair_generator.settings is generator.settings
        assert (
            extractor.relation_pair_generator.select_budget == generator.select_budget
        )
    assert extractor.relation_pair_generator is generator


def test_proxy_cannot_redirect_cache_assignment(extractor):
    from flashgliner.record_cache import cached_record_scores

    wrapper = torch.compile(extractor, backend="eager")
    before = snapshot(extractor), snapshot(wrapper)
    with pytest.raises(TypeError, match="delegated"), cached_record_scores(wrapper):
        pytest.fail("Assigned through a delegated attribute")
    assert (snapshot(extractor), snapshot(wrapper)) == before


def test_foreign_replacement_during_session_is_preserved(extractor):
    external = object()
    with inference_harness(extractor, group_decode=True):
        extractor._decode_records = external
    assert extractor._decode_records is external
    with (
        pytest.raises(TypeError, match="_decode_records"),
        inference_harness(extractor),
    ):
        pytest.fail("Accepted a later replacement")


def test_diagnostics_ownership_and_snapshot(extractor):
    from copy import deepcopy

    other = deepcopy(extractor)
    before = snapshot(other)
    stats = InferenceDiagnostics()
    with pytest.raises(RuntimeError):
        stats.snapshot()
    with inference_harness(extractor, diagnostics=stats):
        with pytest.raises(RuntimeError):
            stats.snapshot()
        with (
            pytest.raises(RuntimeError, match="single use"),
            inference_harness(other, diagnostics=stats),
        ):
            pytest.fail("Accepted nested collection")
        assert snapshot(other) == before
        with inference_harness(other, diagnostics=InferenceDiagnostics()):
            pass
    copy = stats.snapshot()
    assert len(copy) == 6 and all(
        type(value) is int and value == 0 for value in copy.values()
    )
    copy["compact_calls"] = 9
    assert stats.snapshot()["compact_calls"] == 0
    with (
        pytest.raises(RuntimeError, match="single use"),
        inference_harness(other, diagnostics=stats),
    ):
        pytest.fail("Reused a completed collector")
    with pytest.raises(TypeError), inference_harness(other, diagnostics=True):
        pytest.fail("Accepted a boolean")
    assert snapshot(other) == before


def test_incomplete_diagnostics_and_restoration(extractor):
    before = snapshot(extractor)
    stats = InferenceDiagnostics()
    with (
        pytest.raises(KeyboardInterrupt),
        inference_harness(extractor, diagnostics=stats),
    ):
        raise KeyboardInterrupt
    assert snapshot(extractor) == before
    with pytest.raises(RuntimeError):
        stats.snapshot()
    with (
        pytest.raises(RuntimeError, match="single use"),
        inference_harness(extractor, diagnostics=stats),
    ):
        pytest.fail("Reused a failed collector")
    with inference_harness(extractor, diagnostics=InferenceDiagnostics()):
        pass
    assert snapshot(extractor) == before


def test_diagnostics_do_not_retain_extractor_or_candidates(extractor):
    import gc
    import weakref
    from copy import deepcopy

    model = deepcopy(extractor)
    scores = torch.full((1, 2, 1), 10.0)
    candidates = CandidateTensorBatch(
        torch.tensor([[[[0, 1]], [[2, 3]]]]),
        None,
        scores,
        torch.ones_like(scores, dtype=torch.bool),
        torch.ones(1, 2, dtype=torch.bool),
    )
    refs = weakref.ref(model), weakref.ref(scores)
    stats = InferenceDiagnostics()
    with inference_harness(model, group_decode=True, diagnostics=stats):
        model.relation_pair_generator.generate(
            candidates, [QueryLayout(())], [RelationTypeSpec("x", (0,), (1,))]
        )
    del model, scores, candidates
    gc.collect()
    assert all(ref() is None for ref in refs)
    assert stats.snapshot()["compact_pairs"] == 1


def test_teardown_failure_invalidates_diagnostics(extractor, monkeypatch):
    from contextlib import contextmanager

    from flashgliner import record_cache

    original = record_cache.cached_record_scores

    @contextmanager
    def fail_on_exit(*args, **kwargs):
        with original(*args, **kwargs):
            yield
        raise RuntimeError("teardown failed")

    before = snapshot(extractor)
    stats = InferenceDiagnostics()
    with monkeypatch.context() as changes:
        changes.setattr(record_cache, "cached_record_scores", fail_on_exit)
        with (
            pytest.raises(RuntimeError, match="teardown failed"),
            inference_harness(extractor, group_decode=True, diagnostics=stats),
        ):
            pass
    assert snapshot(extractor) == before
    with pytest.raises(RuntimeError, match="No completed"):
        stats.snapshot()
    with inference_harness(extractor, group_decode=True):
        pass
    assert snapshot(extractor) == before
