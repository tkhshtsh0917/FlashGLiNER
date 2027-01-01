"""Compare compact pairs, ordered Record outputs and physical score reads."""

import json
import math
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from gliner2.models.base import QueryLayout
from gliner2.models.boundary import records
from gliner2.models.boundary.records import RecordGroupOutput
from gliner2.models.boundary.relations import (
    RelationProposalSettings,
    RelationTypeSpec,
    TypedRelationPairGenerator,
)
from gliner2.models.outputs import CandidateTensorBatch
from gliner2.processing.records import FieldCardinality, RecordFieldSpec, RecordSpec

from flashgliner import fast_decode, inference_harness
from flashgliner.diagnostics import InferenceDiagnostics


def compare_group(group, **kw):
    def payload(decode):
        return json.dumps(
            [vars(item) for item in decode(group, **kw)], allow_nan=False
        ).encode()

    original = payload(records.decode_group)
    assert payload(records.decode_group) == original
    assert payload(fast_decode.decode_group) == original


def stress(group):
    count = 0
    duplicate = [spans.clone() for spans in group.field_spans]
    for spans in duplicate:
        if len(spans) > 1:
            spans[1] = spans[0]
    for mode in ("natural", "latent", "anchorless"):
        spec = replace(
            group.spec,
            mode=mode,
            anchor_query_id=group.spec.anchor_query_id if mode == "natural" else None,
        )
        for tied in (False, True):
            g = replace(group, spec=spec, field_spans=duplicate)
            if tied:
                g = replace(
                    g,
                    object_logits=torch.zeros_like(g.object_logits),
                    assign_logits=[torch.zeros_like(x) for x in g.assign_logits],
                )
            for temp in (1.0, 0.73):
                for thr in (
                    0.0,
                    math.nextafter(0.5, 0.0),
                    0.5,
                    math.nextafter(0.5, 1.0),
                    1.0,
                ):
                    compare_group(
                        g,
                        temperature=temp,
                        anchor_threshold=thr,
                        field_threshold=thr,
                        object_threshold=thr,
                    )
                    count += 1
    compare_group(replace(group, object_logits=group.object_logits[:0]))
    compare_group(
        replace(
            group,
            assign_logits=[x[:, :1] for x in group.assign_logits],
            field_spans=[x[:0] for x in group.field_spans],
        )
    )
    return count + 2


def fixture(seed=42):
    random = torch.Generator().manual_seed(seed)
    fields = (
        RecordFieldSpec(1, "required", 0, FieldCardinality.REQUIRED_ONE),
        RecordFieldSpec(2, "anchor", 1, FieldCardinality.REQUIRED_ONE, is_anchor=True),
        RecordFieldSpec(3, "list", 2, FieldCardinality.ZERO_OR_MORE),
        RecordFieldSpec(4, "optional", 3, FieldCardinality.OPTIONAL_ONE),
    )
    widths = (5, 2, 7, 3)
    n = 6
    spans = [torch.stack((torch.arange(w), torch.arange(w) + 1), dim=1) for w in widths]
    return records.RecordGroupOutput(
        spec=RecordSpec(0, "shop", "structure", "natural", fields, anchor_query_id=2),
        object_logits=torch.randn(n, generator=random),
        assign_logits=[torch.randn(n, w + 1, generator=random) for w in widths],
        field_query_ids=[f.query_id for f in fields],
        field_specs=list(fields),
        field_spans=spans,
        field_cand_mask=[torch.ones(w, dtype=torch.bool) for w in widths],
        field_cand_logits=[torch.zeros(w) for w in widths],
        instance_seed=[(1, i % 2) for i in range(n - 1)] + [None],
        instance_spans=[(i % 2, i % 2 + 1) for i in range(n - 1)] + [None],
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_modes_thresholds_duplicates_and_absent(dtype):
    g = fixture()
    g = replace(
        g,
        object_logits=g.object_logits.to(dtype),
        assign_logits=[x.to(dtype) for x in g.assign_logits],
    )
    assert stress(g) == 62


@pytest.mark.parametrize("seed", range(8))
def test_unequal_fields(seed):
    g = fixture(seed)
    compare_group(g, anchor_threshold=0.2, field_threshold=0.77, temperature=1.3)
    with pytest.raises(ValueError, match="temperature"):
        fast_decode.decode_group(g, temperature=0)


def test_bulk_reads_only():
    group = fixture()
    with (
        patch.object(torch.Tensor, "__int__", side_effect=AssertionError("scalar int")),
        patch.object(
            torch.Tensor, "__float__", side_effect=AssertionError("scalar float")
        ),
    ):
        output = fast_decode.decode_group(
            group, anchor_threshold=0.0, field_threshold=0.0
        )
    assert len(output) == 6


def test_exclusive_delegation():
    g = fixture()
    g.field_specs[2] = replace(g.field_specs[2], exclusive=True)
    reasons = []
    with patch.object(records, "decode_group", wraps=records.decode_group) as original:
        out = fast_decode.decode_group(g, on_fallback=reasons.append)
    assert original.call_count == 1 and reasons == ["group_decode.exclusive"]
    assert out == records.decode_group(g)


@pytest.mark.parametrize("seed", range(12))
def test_randomized_parity(extractor, seed):
    rng = torch.Generator().manual_seed(seed)
    b, q, k = 1 + seed % 3, 3, 1 + seed
    settings = RelationProposalSettings(2 + seed % 4, 5, 1 + seed * 3, seed % 3 * 0.25)
    start = torch.randint(6, (b, q, k), generator=rng)
    spans = torch.stack(
        [start, start + torch.randint(1, 5, start.shape, generator=rng)], -1
    )
    logits = torch.randint(-3, 4, start.shape, generator=rng).float().requires_grad_()
    candidates = CandidateTensorBatch(
        spans,
        None,
        logits,
        torch.rand(start.shape, generator=rng) > 0.2,
        torch.rand(b, q, generator=rng) > 0.15,
    )
    schemas = [
        RelationTypeSpec("x", (0, 1), (2, 1), bool(seed % 2)),
        RelationTypeSpec("y", (1, 2), (0, 1, 2)),
    ]
    layouts = [QueryLayout(()) for _ in range(b)]
    extractor.relation_pair_generator = TypedRelationPairGenerator(settings)

    def generate():
        return extractor.relation_pair_generator.generate(candidates, layouts, schemas)

    raw = generate()
    with inference_harness(extractor, records=False) as session:
        out = generate()
        assert session.enabled == ("relations",) and not session.fallbacks
    for trial in (out, generate()):
        assert vars(raw).keys() == vars(trial).keys()
        for key, a in vars(raw).items():
            b = getattr(trial, key)
            if torch.is_tensor(a):
                assert a.dtype == b.dtype and torch.equal(a, b), key
            else:
                assert a == b, key

    def grad(x):
        return torch.autograd.grad((x.head_prob + 2 * x.tail_prob).sum(), logits)[0]

    assert torch.equal(grad(raw), grad(out))


@pytest.mark.parametrize("observe_counts", [False, True])
def test_one_pack_and_no_scalar_reads(extractor, observe_counts):
    x = torch.zeros(1, 2, 3)
    starts = torch.arange(6).reshape(x.shape)
    data = CandidateTensorBatch(
        torch.stack((starts, starts + 1), -1),
        None,
        x,
        torch.ones_like(x, dtype=torch.bool),
        torch.ones(1, 2, dtype=torch.bool),
    )
    schema = [RelationTypeSpec("x", (0,), (1,))]
    original = torch.Tensor.tolist
    shapes = []

    def observe(x):
        shapes.append(tuple(x.shape))
        return original(x)

    diagnostics = InferenceDiagnostics() if observe_counts else None
    with (
        patch.object(
            torch.Tensor, "__int__", side_effect=AssertionError("scalar conversion")
        ),
        patch.object(torch.Tensor, "tolist", observe),
        patch.object(torch.Tensor, "item", side_effect=AssertionError("item")),
        inference_harness(extractor, diagnostics=diagnostics),
    ):
        out = extractor.relation_pair_generator.generate(data, [], schema)
    assert len(out) == 9
    assert shapes == [(9, 8)]
    if observe_counts:
        counts = diagnostics.snapshot()
        assert (counts["compact_calls"], counts["compact_pairs"]) == (1, 9)

    stats = InferenceDiagnostics()
    with inference_harness(extractor, diagnostics=stats) as session:
        generate = extractor.relation_pair_generator.generate_batched
        assert len(generate(data, [[]], [[]], compact=True)) == 0
        generate(data, [[]], [schema], compact=False)
        assert session.fallbacks == {"relations.noncompact": 1}
    counts = stats.snapshot()
    assert (counts["compact_calls"], counts["compact_pairs"]) == (1, 0)


def anchor_group(spec, query_states, candidates, sample_index):
    return RecordGroupOutput(
        spec=spec,
        object_logits=torch.tensor([2.0]),
        assign_logits=[torch.zeros(1, 2)],
        field_query_ids=[0],
        field_specs=list(spec.fields),
        field_spans=[candidates.indices[0, 0]],
        field_cand_mask=[candidates.valid_mask[0, 0]],
        field_cand_logits=[torch.zeros(1)],
        instance_seed=[(0, 0)],
        instance_spans=[(0, 1)],
    )


def decode_three_groups(model):
    # Each group requests the same probability through the real decoder.
    class Candidates:
        indices = torch.tensor([[[[0, 1]]]])
        valid_mask = torch.ones((1, 1, 1), dtype=torch.bool)
        candidate_states = torch.ones((1, 1, 1, 1))

        @property
        def pair_logits(self):
            model.reads.append(1)
            return torch.zeros(1, 1, 1)

    field = RecordFieldSpec(0, "name", 0, FieldCardinality.REQUIRED_ONE, is_anchor=True)
    specs = {
        i: RecordSpec(
            i, f"task{i}", "structure", "natural", (field,), anchor_query_id=0
        )
        for i in range(3)
    }
    result = model._decode_records(
        SimpleNamespace(record_specs=[specs]),
        0,
        {"query_states": torch.ones(1, 1, 1)},
        Candidates(),
        0,
        [0],
        [1],
        "A",
        1,
        False,
        False,
        threshold=0.5,
    )
    assert result == {f"task{i}": [{"name": "A"}] for i in range(3)}
    return json.dumps(result, allow_nan=False).encode()


@pytest.mark.parametrize("group_decode", [False, True])
def test_reuse_is_per_sample(extractor, group_decode):
    extractor.boundary_settings.pair_temperature = 1.0
    extractor.boundary_settings.record_temperature = 1.0
    extractor.record_decoder = SimpleNamespace(forward_group=anchor_group)
    extractor.reads = []
    expected = decode_three_groups(extractor)
    assert len(extractor.reads) == 3
    stats = InferenceDiagnostics()
    with inference_harness(
        extractor, group_decode=group_decode, diagnostics=stats
    ) as session:
        assert (
            decode_three_groups(extractor) == decode_three_groups(extractor) == expected
        )
        assert len(extractor.reads) == 5
        assert not session.fallbacks
    assert decode_three_groups(extractor) == expected
    assert len(extractor.reads) == 8
    assert stats.snapshot() == {
        "compact_calls": 0,
        "compact_pairs": 0,
        "cache_lookups": 6,
        "cache_hits": 4,
        "eligible_groups": 6 if group_decode else 0,
        "nonempty_groups": 6 if group_decode else 0,
    }


def test_group_counts_exclude_training_and_mixed_exclusive(extractor):
    stats = InferenceDiagnostics()
    with inference_harness(
        extractor, group_decode=True, records=False, diagnostics=stats
    ) as session:
        dispatch = extractor._decode_records.__func__.__globals__["decode_group"]
        group = fixture()
        assert dispatch(group, anchor_threshold=2.0, object_threshold=2.0) == []
        empty = SimpleNamespace(field_specs=[], num_instances=0)
        assert dispatch(empty) == []
        group.field_specs[2] = replace(group.field_specs[2], exclusive=True)
        assert dispatch(group) == records.decode_group(group)
        extractor.train()
        assert dispatch(group) == records.decode_group(group)
        extractor.eval()
        assert session.fallbacks == {
            "group_decode.training": 1,
            "group_decode.exclusive": 1,
        }
    counts = stats.snapshot()
    assert (counts["eligible_groups"], counts["nonempty_groups"]) == (2, 1)


@pytest.mark.parametrize("value", [None, 0.0])
def test_cache_counts_only_matching_candidates(value):
    from flashgliner.record_cache import cached_record_scores

    calls, fallbacks = [], []
    candidates, other = object(), object()

    def score(batch, *args):
        calls.append(batch)
        return value

    def lookup(batch):
        return model._candidate_span_probability(batch, 0, 0, 0, 1)

    def decode(batch, sample_index, core, current):
        assert lookup(current) == lookup(other) == lookup(current) == value

    model = SimpleNamespace(
        training=False,
        boundary_settings=SimpleNamespace(candidate_pool="per_query"),
        _candidate_span_probability=score,
        _decode_records=decode,
    )
    stats = InferenceDiagnostics()
    with (
        stats._collect() as counts,
        cached_record_scores(model, counts=counts, on_fallback=fallbacks.append),
    ):
        assert lookup(candidates) == value
        model._decode_records(None, 0, None, candidates)
    assert calls == [candidates, candidates, other]
    assert fallbacks == ["records.outside", "records.other_candidates"]
    assert stats.snapshot()["cache_lookups"] == 2
    assert stats.snapshot()["cache_hits"] == 1


def test_routing_delegates_and_saved_method_cannot_change_snapshot(extractor):
    stats = InferenceDiagnostics()
    args = (object(), [], [])
    routing = object()
    original = extractor.relation_pair_generator
    with inference_harness(extractor, diagnostics=stats) as session:
        adapter = extractor.relation_pair_generator
        saved = adapter.generate_batched
        with patch.object(
            TypedRelationPairGenerator, "generate_batched", autospec=True
        ) as upstream:
            result = saved(*args, compact=True, routing=routing)
            assert result is upstream.return_value
            upstream.assert_called_once_with(
                adapter, *args, compact=True, routing=routing
            )
        assert session.fallbacks == {"relations.routed": 1}
    assert extractor.relation_pair_generator is original
    assert not any(stats.snapshot().values())
    with patch.object(adapter, "_compact", return_value=[object()]):
        saved(*args, compact=True)
    assert not any(stats.snapshot().values())
