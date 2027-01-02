"""Offline CPU integration tests with a randomly initialized DeBERTa-v2."""

import json
import random
import warnings
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from gliner2 import AutoExtractor, ExtractorConfig
from gliner2.models.boundary.relations import TypedRelationPairGenerator
from gliner2.processor import SchemaTransformer
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import DebertaV2Config, PreTrainedTokenizerFast

from flashgliner import fast_decode, fast_records, inference_harness
from flashgliner.diagnostics import InferenceDiagnostics

TEXT = "North sells tea."


@pytest.fixture(autouse=True)
def isolate_random_state():
    state = random.getstate()
    try:
        random.seed(42)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            yield
    finally:
        random.setstate(state)


def make_model(pool="per_query", *, architecture="boundary"):
    words = (
        "[PAD] [UNK] [CLS] [SEP] ( ) , | . north sells tea shop name products".split()
    )
    vocab = {word: i for i, word in enumerate(words + SchemaTransformer.SPECIAL_TOKENS)}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="[UNK]")),
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
    )
    encoder = DebertaV2Config(
        vocab_size=len(tokenizer),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=64,
        relative_attention=True,
        position_buckets=16,
        max_relative_positions=128,
        pos_att_type=["p2c", "c2p"],
        position_biased_input=False,
    )
    config = ExtractorConfig(
        architecture=architecture,
        attn_implementation="eager",
        boundary_head={"candidate_pool": pool, "pool_size": 64},
    )
    # Transformers 5.20 decorates DeBERTa helpers at import time.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"`torch\.jit\.script` is deprecated\.",
            category=FutureWarning,
            module=r"torch\.jit\._script$",
        )
        return AutoExtractor.from_config(
            config, tokenizer=tokenizer, encoder_config=encoder, use_flashdeberta=False
        ).eval()


def shop_schema(model):
    schema = model.create_schema()
    shop = schema.structure("shop", mode="natural", anchor="name")
    shop.field("name", dtype="str")
    shop.field("products", dtype="list", cardinality="zero_or_more")
    schema.relations(["sells"])
    return schema


@pytest.mark.parametrize("pool", ["shared", "per_query"])
@torch.no_grad()
def test_boundary_inference(pool):
    model = make_model(pool)
    encoder = model.encoder
    generator = model.relation_pair_generator
    decode = model._decode_records
    score = model._candidate_span_probability
    schema = shop_schema(model)

    def extract():
        # Exercise both decoders even with untrained weights.
        result = model.extract(
            TEXT, schema, threshold=0.0, include_confidence=True, include_spans=True
        )
        assert result["shop"] and result["relation_extraction"]["sells"]
        return json.dumps(result, allow_nan=False).encode()

    expected = extract()
    assert extract() == expected
    with inference_harness(model, group_decode=True) as session:
        assert model.encoder is encoder
        assert session.backend == "eager"
        pairs = model.relation_pair_generator
        with (
            patch.object(pairs, "_compact", wraps=pairs._compact) as compact,
            patch.object(
                model,
                "_candidate_span_probability",
                wraps=model._candidate_span_probability,
            ) as lookup,
            patch.object(
                fast_decode, "decode_group", wraps=fast_decode.decode_group
            ) as bulk,
        ):
            assert extract() == expected
            assert compact.called
            assert lookup.called
            assert bulk.called == (pool == "per_query")
        if pool == "shared":
            assert session.enabled == ("relations",)
            assert session.fallbacks == {"records.pool": 1, "group_decode.pool": 1}
            assert model._candidate_span_probability == score
        else:
            assert session.enabled == ("relations", "records", "group_decode")
            assert not session.fallbacks
            assert model._candidate_span_probability != score

    stats = InferenceDiagnostics()
    with inference_harness(model, group_decode=True, diagnostics=stats) as observed:
        assert extract() == expected
    assert observed.enabled == session.enabled
    assert observed.fallbacks == session.fallbacks
    counts = stats.snapshot()
    assert counts["compact_calls"] > 0 and counts["compact_pairs"] > 0
    assert 0 <= counts["cache_hits"] <= counts["cache_lookups"]
    assert (counts["cache_lookups"] > 0) == (pool == "per_query")
    assert (counts["nonempty_groups"] > 0) == (pool == "per_query")

    assert model.encoder is encoder
    assert model.relation_pair_generator is generator
    assert model._decode_records == decode
    assert model._candidate_span_probability == score
    assert extract() == expected


@pytest.mark.parametrize("pool", ["shared", "per_query"])
def test_record_gradients(pool):
    model = make_model(pool).train()
    targets = {
        "json_structures": [{"shop": {"name": "North", "products": ["tea"]}}],
        "record_metadata": {
            "shop": {
                "mode": "natural",
                "anchor": "name",
                "fields": {"products": {"cardinality": "zero_or_more"}},
            }
        },
    }
    model.processor.sampling_config.remove_json_field_prob = 0.0
    model.processor.sampling_config.remove_json_structure_prob = 0.0
    batch = model.processor.collate_fn_train([(TEXT, targets)], architecture="boundary")
    state = torch.get_rng_state()

    def backward():
        torch.set_rng_state(state)
        model.zero_grad(set_to_none=True)
        output = model(batch)
        output.total_loss.backward()
        assert model.record_decoder.cand_proj.weight.grad.abs().max() > 0
        assert model.encoder.get_input_embeddings().weight.grad.abs().max() > 0
        values = {"combined": output.total_loss, **output.losses}
        values.update(
            (k, p.grad) for k, p in model.named_parameters() if p.grad is not None
        )
        assert all(torch.isfinite(t).all() for t in values.values())
        return {k: t.detach().clone() for k, t in values.items()}

    expected = backward()

    def compare():
        result = backward()
        assert expected.keys() == result.keys()
        for key, value in expected.items():
            actual = result[key]
            assert actual.shape == value.shape and actual.dtype == value.dtype, key
            assert torch.equal(
                actual.reshape(-1).view(torch.uint8),
                value.reshape(-1).view(torch.uint8),
            ), key

    compare()
    head = model.record_decoder
    original = head.forward_group
    fast_records.apply()
    try:
        assert head.forward_group.__func__ is fast_records._forward_group
        with patch.object(head, "forward_group", wraps=head.forward_group) as group:
            compare()
            assert group.called == (pool == "per_query")
    finally:
        fast_records.revert()
    assert head.forward_group == original
    compare()


def test_span_extractor_rejected():
    model = make_model(architecture="span")
    with (
        pytest.raises(TypeError, match="boundary extractor") as error,
        inference_harness(model, diagnostics=InferenceDiagnostics()),
    ):
        pytest.fail("Accepted a span extractor")
    assert "SpanExtractor" in str(error.value)


@pytest.mark.parametrize("relations", [True, False])
def test_empty_output_does_not_identify_candidate_work(relations):
    model = make_model("per_query")
    schema = model.create_schema()
    if relations:
        schema.relations(["sells"])
    else:
        schema.entities(["shop"])

    def extract():
        return model.extract(
            TEXT, schema, threshold=1.0, include_spans=True, include_confidence=True
        )

    expected = extract()
    assert not expected.get("relation_extraction", {}).get("sells")
    stats = InferenceDiagnostics()
    with inference_harness(model, diagnostics=stats) as session:
        assert "relations" in session.enabled
        assert extract() == expected
    assert (stats.snapshot()["compact_pairs"] > 0) == relations


@pytest.fixture(params=[0, 1], ids=["normal", "optimized"])
def compare_request(request):
    example = Path(__file__).resolve().parents[1] / "examples/verify_inference.py"
    namespace = {}
    exec(
        compile(example.read_bytes(), str(example), "exec", optimize=request.param),
        namespace,
    )
    return namespace["compare_request"]


@pytest.mark.parametrize("pool", ["shared", "per_query"])
@pytest.mark.parametrize("threshold", [0.0, 1.0])
def test_comparison_example(compare_request, pool, threshold):
    model = make_model(pool)
    schema = shop_schema(model)
    calls = []
    observed = []
    original = model.relation_pair_generator

    def request(extractor):
        if extractor.relation_pair_generator is not original:
            observed.append(extractor.relation_pair_generator._counts is not None)
        calls.append(extractor)
        return extractor.extract(
            TEXT,
            schema,
            threshold=threshold,
            include_confidence=True,
            include_spans=True,
        )

    default, grouped = compare_request(model, request)
    assert calls == [model] * 10
    assert observed == [False, True, False, True]
    assert not default["group_decode"] and grouped["group_decode"]
    assert default["counts"]["eligible_groups"] == 0
    for report in (default, grouped):
        assert report["counts"]["compact_pairs"] > 0
        if pool == "shared":
            assert report["enabled"] == ("relations",)
            assert report["fallbacks"]["records.pool"] == 1
            assert report["counts"]["cache_lookups"] == 0
        else:
            assert report["requested"] == report["enabled"]
            assert not report["fallbacks"]
            assert (report["counts"]["cache_lookups"] > 0) == (threshold == 0.0)
    if pool == "shared":
        assert grouped["fallbacks"]["group_decode.pool"] == 1
    else:
        assert grouped["counts"]["nonempty_groups"] > 0


@pytest.mark.parametrize(
    ("position", "change", "error", "match"),
    [
        (1, float("nan"), ValueError, "upstream call 1"),
        (2, 1, RuntimeError, "Upstream results differ"),
        (3, "order", ValueError, "group_decode=False, diagnostics=False"),
        (4, 1, ValueError, "after removing"),
        (5, "key order", ValueError, "diagnostics=True"),
        (5, float("inf"), ValueError, "diagnostics=True"),
        (7, "span", ValueError, "group_decode=True, diagnostics=False"),
        (9, 0.51, ValueError, "group_decode=True, diagnostics=True"),
        (10, 1, ValueError, "after removing"),
    ],
)
def test_comparison_stops_at_first_difference(
    compare_request, extractor, position, change, error, match
):
    original = extractor.relation_pair_generator
    calls = 0

    def request(model):
        nonlocal calls
        calls += 1
        items = [{"span": [0, 2], "score": 0.5}, {"span": [2, 3], "score": 0.5}]
        if calls == position:
            if change == "order":
                items.reverse()
            elif change == "key order":
                items[0] = dict(reversed(items[0].items()))
            elif change == "span":
                items[0]["span"][0] += 1
            else:
                items[0]["score"] = change
        return items

    with pytest.raises(error, match=match):
        compare_request(extractor, request)
    assert calls == position
    assert extractor.relation_pair_generator is original


def test_comparison_propagates_errors_and_checks_status(compare_request, extractor):
    original = extractor.relation_pair_generator

    def request(model):
        if model.relation_pair_generator is not original:
            raise OSError("extraction failed")
        return {}

    with pytest.raises(OSError, match="extraction failed"):
        compare_request(extractor, request)
    assert extractor.relation_pair_generator is original
    with pytest.raises(TypeError, match="prediction"):
        compare_request(extractor, lambda model: None)

    # Simulate a change in availability despite matching output.
    flags = iter([True, True, True, False, True, True])

    def toggle(model):
        model.enable_relations = next(flags)
        return {}

    with pytest.raises(ValueError, match="adapter status"):
        compare_request(extractor, toggle)
    assert extractor.relation_pair_generator is original


def test_comparison_detects_fallback_only(compare_request, extractor):
    calls = 0

    def request(model):
        nonlocal calls
        calls += 1
        if calls == 5:
            with patch.object(
                TypedRelationPairGenerator, "generate_batched", return_value=[]
            ):
                model.relation_pair_generator.generate_batched(
                    None, [], [], routing=object(), compact=True
                )
        return {}

    with pytest.raises(ValueError, match="adapter status"):
        compare_request(extractor, request)
    assert calls == 6
