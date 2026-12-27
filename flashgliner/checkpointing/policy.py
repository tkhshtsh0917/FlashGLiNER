"""Decide how many layers to recompute from the current CPU batch."""

from dataclasses import dataclass

import torch

ROWS = 32


@dataclass(frozen=True, slots=True)
class Limits:
    """One four-dimensional envelope, with slots measured after token padding."""

    slots: int
    tokens: int
    word_width: int
    words: int

    def __post_init__(self):
        for value in (self.slots, self.tokens, self.word_width, self.words):
            if type(value) is not int or value <= 0:
                raise ValueError("Each dimension must be a positive integer")

    def covers(self, batch: "Limits") -> bool:
        return (
            batch.slots <= self.slots
            and batch.tokens <= self.tokens
            and batch.word_width <= self.word_width
            and batch.words <= self.words
        )


@dataclass(frozen=True, slots=True)
class Decision:
    layers: int
    reason: str


def _read(batch) -> tuple[Limits | None, str]:
    tokens = getattr(batch, "attention_mask", None)
    words = getattr(batch, "text_word_mask", None)
    for mask in (tokens, words):
        if type(mask) is not torch.Tensor:
            return None, "missing_mask"
        if mask.device.type != "cpu":
            return None, "non_cpu_mask"
        if mask.layout != torch.strided or mask.is_nested or mask.ndim != 2:
            return None, "invalid_mask"
        if mask.shape[0] != ROWS:
            return None, "row_count"
        if not mask.shape[1]:
            return None, "empty_mask"
    if tokens.dtype != torch.long or words.dtype != torch.bool:
        return None, "mask_dtype"
    # Reject stale masks paired with different padded inputs. Mask-only
    # probes can omit the companion tensors entirely.
    for name, mask in (("input_ids", tokens), ("text_word_indices", words)):
        data = getattr(batch, name, mask)
        if (
            type(data) is not torch.Tensor
            or data.device.type != "cpu"
            or data.is_nested
            or data.shape != mask.shape
        ):
            return None, "mismatched_inputs"
    if words.shape[1] > tokens.shape[1]:
        return None, "invalid_width"
    # The 2.2.2 collator emits right-padded binary masks. No device transfers.
    if not ((tokens == 0) | (tokens == 1)).all():
        return None, "non_binary"
    if any((mask[:, 1:] > mask[:, :-1]).any() for mask in (tokens, words)):
        return None, "invalid_padding"
    token_counts = tokens.sum(dim=1)
    word_counts = words.sum(dim=1)
    for name, counts in (
        ("original_lengths", token_counts),
        ("text_word_counts", word_counts),
    ):
        if hasattr(batch, name):
            lengths = getattr(batch, name)
            if (
                type(lengths) is not list
                or any(type(n) is not int for n in lengths)
                or lengths != counts.tolist()
            ):
                return None, "mismatched_counts"
    if (
        (token_counts == 0).any()
        or (word_counts > token_counts).any()
        or not word_counts.any()
    ):
        return None, "invalid_counts"
    return Limits(
        tokens.numel(), int(token_counts.sum()), words.shape[1], int(word_counts.sum())
    ), ""


def measure(batch) -> Limits | None:
    """Inspect CPU masks only. An unknown shape cannot authorize a lower mode."""
    return _read(batch)[0]


@dataclass(frozen=True, slots=True)
class Policy:
    """Use only complete envelopes qualified together for this particular run."""

    gc0: tuple[Limits, ...] = ()
    gc14: tuple[Limits, ...] = ()

    def __post_init__(self):
        for regions in (self.gc0, self.gc14):
            if type(regions) is not tuple or any(
                type(r) is not Limits for r in regions
            ):
                raise TypeError("Expected a tuple of validated limits for each mode")

    def decide(self, shape: Limits | None, *, rows: int = ROWS) -> Decision:
        if type(rows) is not int or rows != ROWS:
            return Decision(25, "row_count")
        if type(shape) is not Limits:
            return Decision(25, "unknown_shape")
        if (
            shape.slots % rows
            or not rows <= shape.tokens <= shape.slots
            or shape.word_width > shape.slots // rows
            or shape.words > min(shape.tokens, rows * shape.word_width)
        ):
            return Decision(25, "invalid_shape")
        for layers, regions in ((0, self.gc0), (14, self.gc14)):
            if any(region.covers(shape) for region in regions):
                return Decision(layers, "qualified")
        if not self.gc0 and not self.gc14:
            return Decision(25, "unconfigured")
        return Decision(25, "outside_limits")

    def for_batch(self, batch) -> Decision:
        shape, reason = _read(batch)
        if shape is None:
            return Decision(25, reason)
        return self.decide(shape)
