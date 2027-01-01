"""Bulk reads for nonexclusive per-query Record groups.

Adapted from fastino-ai/GLiNER2 2.1.0 and 2.2.0 boundary/records.py
(Apache-2.0, see LICENSE-gliner2). Preserve each row's device kernels
and tie order, transferring their outputs by field instead of by span.
"""

from contextlib import contextmanager
from types import FunctionType, MethodType

import torch
from gliner2.models.boundary import engine, records

from .harness import _temporary_attribute


def decode_group(
    group,
    *,
    anchor_threshold=0.5,
    field_threshold=0.5,
    object_threshold=0.5,
    temperature=1.0,
    on_fallback=None,
    counts=None,
):
    if any(field.exclusive for field in group.field_specs):
        if on_fallback is not None:
            on_fallback("group_decode.exclusive")
        return records.decode_group(
            group,
            anchor_threshold=anchor_threshold,
            field_threshold=field_threshold,
            object_threshold=object_threshold,
            temperature=temperature,
        )
    if counts is not None:
        counts["eligible_groups"] += 1
    if not group.num_instances:
        return []
    if counts is not None:
        counts["nonempty_groups"] += 1
    if temperature <= 0:
        raise ValueError("temperature must be > 0")

    mode = group.spec.mode
    cutoff = object_threshold if mode == "anchorless" else anchor_threshold
    # One object-score transfer, with the upstream Python tie break.
    scores = torch.sigmoid(group.object_logits.detach() / temperature).tolist()
    order = sorted(range(group.num_instances), key=lambda i: (-scores[i], i))
    selected = [i for i in order if scores[i] >= cutoff]
    if not selected:
        return []
    decoded = [records.DecodedRecord(score=scores[i]) for i in selected]
    anchor = None
    if mode == "natural":
        anchor = group.field_query_ids.index(group.spec.anchor_query_id)
        for rec, i in zip(decoded, selected, strict=True):
            if group.instance_seed[i] is not None:
                rec.anchor_span = group.instance_spans[i]

    # Each record still receives fields in schema order. Only the readout
    # is batched. Sorting a matrix can change ties, so sort individual rows.
    for f, field in enumerate(group.field_specs):
        qid = field.query_id
        if f == anchor:
            for rec in decoded:
                if rec.anchor_span is not None:
                    rec.fields.setdefault(qid, []).append(rec.anchor_span)
                    rec.field_scores.setdefault(qid, []).append(rec.score)
            continue
        logits = group.assign_logits[f]
        if logits.shape[-1] <= 1:
            continue
        rows = [logits[i].detach() / temperature for i in selected]
        if field.cardinality.is_scalar:
            probabilities = [torch.softmax(row, dim=-1) for row in rows]
            ranks = torch.stack(
                [torch.argsort(p, descending=True) for p in probabilities]
            ).tolist()
            values = torch.stack(probabilities).tolist()
            spans = group.field_spans[f].tolist()
            for rec, rank, probs in zip(decoded, ranks, values, strict=True):
                chosen = next((col for col in rank if col or field.allows_absent), 0)
                if not chosen:
                    continue
                score = probs[chosen]
                if score < field_threshold and field.allows_absent:
                    continue
                rec.fields.setdefault(qid, []).append(tuple(spans[chosen - 1]))
                rec.field_scores.setdefault(qid, []).append(score)
        else:
            values = torch.stack([torch.sigmoid(row[1:]) for row in rows]).tolist()
            spans = group.field_spans[f].tolist()
            for rec, probs in zip(decoded, values, strict=True):
                for j, score in enumerate(probs):
                    if score < field_threshold:
                        continue
                    rec.fields.setdefault(qid, []).append(tuple(spans[j]))
                    rec.field_scores.setdefault(qid, []).append(score)

    decoded = [rec for rec in decoded if rec.fields]
    if mode in ("latent", "anchorless"):
        best = {}
        for rec in decoded:
            key = records._dedup_key(rec)
            if key not in best or rec.score > best[key].score:
                best[key] = rec
        return list(best.values())
    if mode == "natural":
        decoded.sort(
            key=lambda rec: (rec.anchor_span is None, rec.anchor_span or (0, 0))
        )
    return decoded


@contextmanager
def bulk_groups(model, *, on_fallback, counts=None):
    """Bind the upstream method with a private decode_group lookup.

    The upstream caller uses a module global, not a model hook. Give only
    this instance a separate globals mapping and retain the original code.
    Install before wrapping the method with the sample-local score cache.
    """
    method = model._decode_records
    fn = engine.BoundaryExtractor._decode_records
    if (
        getattr(method, "__func__", None) is not fn
        or fn.__globals__.get("decode_group") is not records.decode_group
    ):
        raise TypeError("Expected the upstream BoundaryExtractor Record decoder")

    def dispatch(group, **kwargs):
        if model.training:
            on_fallback("group_decode.training")
            return records.decode_group(group, **kwargs)
        return decode_group(group, on_fallback=on_fallback, counts=counts, **kwargs)

    local = FunctionType(
        fn.__code__,
        {**fn.__globals__, "decode_group": dispatch},
        fn.__name__,
        fn.__defaults__,
        fn.__closure__,
    )
    local.__kwdefaults__ = fn.__kwdefaults__
    with _temporary_attribute(model, "_decode_records", MethodType(local, model)):
        yield
