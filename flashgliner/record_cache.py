"""Reuse candidate probabilities during one GLiNER2 Record decode."""

from contextlib import contextmanager
from contextvars import ContextVar

from .fast_records import _require_supported_version
from .harness import _temporary_attribute


class _ObservedScores(dict):
    """Count membership checks without adding a second lookup."""

    def __init__(self, counts):
        super().__init__()
        self._counts = counts

    def __contains__(self, key):
        hit = super().__contains__(key)
        self._counts["cache_lookups"] += 1
        if hit:
            self._counts["cache_hits"] += 1
        return hit


@contextmanager
def cached_record_scores(model, *, on_fallback=None, counts=None):
    """Enable on a dedicated extractor outside the request loop.

    Every per-query sample decode owns a separate mapping. Neither the
    candidate tensors nor Python scores persist on the model between
    requests. Install and remove the adapter while the model is idle.
    """
    _require_supported_version()

    decode = model._decode_records
    score = model._candidate_span_probability
    active = ContextVar("record_scores", default=None)

    def cached(candidates, sample_index, query_id, start, end):
        local = active.get()
        if local is None or candidates is not local[0]:
            if on_fallback is not None:
                on_fallback(
                    "records.outside" if local is None else "records.other_candidates"
                )
            return score(candidates, sample_index, query_id, start, end)
        values = local[1]
        key = (sample_index, query_id, start, end)
        if key not in values:
            values[key] = score(candidates, sample_index, query_id, start, end)
        return values[key]

    def scoped(batch, sample_index, core, candidates, *args, **kwargs):
        state = None
        if (
            not model.training
            and model.boundary_settings.candidate_pool == "per_query"
            and candidates is not None
        ):
            state = (candidates, {} if counts is None else _ObservedScores(counts))
        token = active.set(state)
        try:
            return decode(batch, sample_index, core, candidates, *args, **kwargs)
        finally:
            active.reset(token)

    with (
        _temporary_attribute(model, "_candidate_span_probability", cached),
        _temporary_attribute(model, "_decode_records", scoped),
    ):
        yield model
