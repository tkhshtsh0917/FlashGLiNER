"""Check AUTO against synthetic CPU masks, including the observed V4 limits."""

from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import pytest
import torch

from flashgliner.checkpointing import Limits, Policy, measure

# Test inputs only. The measured bounds came from one training environment.
SMALL = Limits(21_792, 8_911, 485, 3_331)
LARGE = Limits(47_424, 33_276, 1_082, 26_571)
AUTO = Policy(gc0=(SMALL,), gc14=(LARGE,))


def _mask(width, total):
    """One full row followed by 31 rows sharing the remainder."""
    length, extra = divmod(total - width, 31)
    lengths = torch.tensor([width] + [length + (i < extra) for i in range(31)])
    return torch.arange(width) < lengths[:, None]


def batch(shape=SMALL):
    return SimpleNamespace(
        attention_mask=_mask(shape.slots // 32, shape.tokens).long(),
        text_word_mask=_mask(shape.word_width, shape.words),
    )


@pytest.mark.parametrize("limit,inside,outside", [(SMALL, 0, 14), (LARGE, 14, 25)])
@pytest.mark.parametrize(
    "axis,unit", [("slots", 32), ("tokens", 1), ("word_width", 1), ("words", 1)]
)
def test_inclusive_limits(limit, inside, outside, axis, unit):
    for delta, expected in [(-unit, inside), (0, inside), (unit, outside)]:
        shape = replace(limit, **{axis: getattr(limit, axis) + delta})
        inputs = batch(shape)
        assert measure(inputs) == shape
        result = AUTO.for_batch(inputs)
        assert result == AUTO.decide(shape)
        assert result.layers == expected and result.reason


def test_remeasure_after_augmentation():
    inputs = batch()
    assert AUTO.for_batch(inputs).layers == 0
    inputs.attention_mask = batch(Limits(30_272, 14_112, 485, 3_331)).attention_mask
    assert AUTO.for_batch(inputs).layers == 14
    inputs.attention_mask = batch(replace(LARGE, slots=32 * 1500)).attention_mask
    assert AUTO.for_batch(inputs).layers == 25


@pytest.mark.parametrize("group,mode", [("gc0", 0), ("gc14", 14)])
def test_all_axes_must_fit_one_region(group, mode):
    a = replace(SMALL, tokens=SMALL.tokens - 1)
    b = replace(SMALL, words=SMALL.words - 1)
    policy = Policy(**{group: (a, b)})
    assert policy.decide(a).layers == policy.decide(b).layers == mode
    assert policy.decide(SMALL).layers == 25


def test_independent_ranges_and_no_builtin_thresholds():
    assert Policy().decide(SMALL).layers == 25
    assert Policy(gc14=(LARGE,)).decide(SMALL).layers == 14
    assert Policy(gc0=(SMALL,)).decide(LARGE).layers == 25
    assert AUTO.decide(Limits(30_272, 14_112, 827, 9_637)).layers == 14
    with pytest.raises(FrozenInstanceError):
        AUTO.gc0 = ()
    with pytest.raises(FrozenInstanceError):
        SMALL.words = 42


@pytest.mark.parametrize("bad", [True, 1.0, 0, -1, None])
def test_refuse_invalid_configuration(bad):
    with pytest.raises((TypeError, ValueError)):
        Policy(gc0=(replace(SMALL, tokens=bad),))
    with pytest.raises((TypeError, ValueError)):
        Policy(gc14=(bad,))


@pytest.mark.parametrize(
    "shape",
    [
        None,
        Limits(319, 100, 5, 50),  # Fractional padded width.
        Limits(320, 321, 5, 50),  # More tokens than slots.
        Limits(320, 100, 11, 50),  # Word width exceeds token width.
        Limits(320, 100, 5, 101),  # More words than tokens.
        Limits(320, 100, 2, 65),  # More words than word positions.
    ],
)
def test_impossible_shape_falls_back(shape):
    result = AUTO.decide(shape)
    assert result.layers == 25 and result.reason


@pytest.mark.parametrize("rows", [31, 33, 32.0])
def test_wrong_rows(rows):
    assert AUTO.decide(SMALL, rows=rows).layers == 25


@pytest.mark.parametrize("field", ["attention_mask", "text_word_mask"])
def test_missing_malformed_or_non_cpu_mask(field):
    inputs = batch()
    mask = getattr(inputs, field)
    delattr(inputs, field)
    assert AUTO.for_batch(inputs).layers == 25
    broken_padding = mask.clone()
    broken_padding[0, 1] = 0
    for invalid in (
        None,
        mask[:31],
        mask[:, :0],
        mask.flatten(),
        mask.to("meta"),
        broken_padding,
        mask.double().fill_(float("nan")),
        mask.long().fill_(-1),
        mask.long().fill_(2),
        torch.zeros_like(mask),
    ):
        setattr(inputs, field, invalid)
        assert measure(inputs) is None
        result = AUTO.for_batch(inputs)
        assert result.layers == 25 and result.reason


def test_fallback_reasons_distinguish_usage_from_coverage():
    inputs = batch()
    assert Policy().for_batch(inputs).reason == "unconfigured"
    assert (
        AUTO.for_batch(batch(replace(LARGE, slots=48_000))).reason == "outside_limits"
    )
    inputs.attention_mask = inputs.attention_mask.to("meta")
    assert AUTO.for_batch(inputs).reason == "non_cpu_mask"
    del inputs.attention_mask
    assert AUTO.for_batch(inputs).reason == "missing_mask"


def test_invalid_row_hidden_by_valid_totals():
    inputs = batch()
    inputs.attention_mask[[0, 1]] = inputs.attention_mask[[1, 0]]
    assert measure(inputs) is None
    assert AUTO.for_batch(inputs).layers == 25
