"""Opt-in compact relation metadata transfer for one GLiNER2 extractor.

Adapted from fastino-ai/GLiNER2 2.1.0 and 2.2.0 boundary/relations.py
(Apache-2.0, see LICENSE-gliner2). The compact branch retains the
version-specific proposal algorithm and replaces the Python scalar loop
with a single host transfer. Noncompact generation stays upstream.
"""

from contextlib import contextmanager

import gliner2
import torch
from gliner2.models.boundary import relations
from gliner2.models.boundary.relations import (
    RelationPairBatch,
    TypedRelationPairGenerator,
    _query_type,
)
from torch.nn import functional as F

from .fast_records import _is_upstream, _require_supported_version
from .harness import _temporary_attribute


def _metadata(out, head_queries, tail_queries, layouts, schemas):
    if not len(out):
        return
    # Only integers cross the device boundary. Preserve pair order and
    # the original device tensors that feed the relation scorer.
    rows = (
        torch.stack(
            (
                out.batch_index,
                out.relation_index,
                head_queries,
                tail_queries,
                out.head_start,
                out.head_end,
                out.tail_start,
                out.tail_end,
            ),
            dim=1,
        )
        .cpu()
        .tolist()
    )
    for batch, relation, hq, tq, hs, he, ts, te in rows:
        layout = layouts[batch] if batch < len(layouts) else None
        out.relation_types.append(schemas[batch][relation].relation_type)
        out.head_keys.append(
            (_query_type(layout, hq) if layout is not None else str(hq), hs, he)
        )
        out.tail_keys.append(
            (_query_type(layout, tq) if layout is not None else str(tq), ts, te)
        )


class BulkRelationPairs(TypedRelationPairGenerator):
    """Use the upstream implementation for training and routed calls."""

    def __init__(self, settings=None, *, on_fallback=None, counts=None):
        _require_supported_version()
        super().__init__(settings)
        self._on_fallback = on_fallback
        self._counts = counts

    def generate_batched(
        self,
        candidates,
        query_layouts,
        relation_schemas,
        *,
        compact=False,
        routing=None,
    ):
        if not compact or routing is not None:
            if self._on_fallback is not None:
                self._on_fallback(
                    "relations.routed"
                    if routing is not None
                    else "relations.noncompact"
                )
            return super().generate_batched(
                candidates,
                query_layouts,
                relation_schemas,
                compact=compact,
                routing=routing,
            )
        pairs = self._compact(candidates, query_layouts, relation_schemas)
        if self._counts is not None:
            self._counts["compact_calls"] += 1
            self._counts["compact_pairs"] += len(pairs)
        return pairs

    def _compact(self, candidates, query_layouts, relation_schemas):
        s = self.settings
        device = candidates.indices.device
        bsz, queries, cand_count = candidates.valid_mask.shape
        rel_count = max((len(x) for x in relation_schemas), default=0)
        if rel_count == 0:
            empty = torch.zeros(0, dtype=torch.long, device=device)
            return RelationPairBatch(
                empty,
                empty,
                empty,
                empty,
                empty,
                empty,
                candidates.pair_logits.new_zeros(0),
                candidates.pair_logits.new_zeros(0),
                pair_mask=torch.zeros(0, dtype=torch.bool, device=device),
            )

        head_member = torch.zeros(
            bsz, rel_count, queries, dtype=torch.bool, device=device
        )
        tail_member = torch.zeros_like(head_member)
        relation_valid = torch.zeros(bsz, rel_count, dtype=torch.bool, device=device)
        allow_self = torch.zeros_like(relation_valid)
        for batch_index, schemas in enumerate(relation_schemas):
            for relation_index, spec in enumerate(schemas):
                relation_valid[batch_index, relation_index] = True
                allow_self[batch_index, relation_index] = spec.allow_self
                valid_h = [q for q in spec.head_query_ids if 0 <= q < queries]
                valid_t = [q for q in spec.tail_query_ids if 0 <= q < queries]
                if valid_h:
                    head_member[batch_index, relation_index, valid_h] = True
                if valid_t:
                    tail_member[batch_index, relation_index, valid_t] = True

        probs = torch.sigmoid(candidates.pair_logits)
        # Keep each version's eligibility, ordering and tie breaks.
        if gliner2.__version__ == "2.1.0":
            base_valid = candidates.valid_mask & candidates.query_mask.unsqueeze(-1)
            flat_prob = probs.reshape(bsz, 1, queries * cand_count).expand(
                -1, rel_count, -1
            )
            flat_valid = base_valid.reshape(bsz, 1, -1).expand(-1, rel_count, -1)
            head_valid = flat_valid & head_member.unsqueeze(-1).expand(
                -1, -1, -1, cand_count
            ).reshape(bsz, rel_count, -1)
            tail_valid = flat_valid & tail_member.unsqueeze(-1).expand(
                -1, -1, -1, cand_count
            ).reshape(bsz, rel_count, -1)
            threshold = flat_prob >= s.argument_threshold
            head_valid &= threshold
            tail_valid &= threshold
            floor = torch.finfo(flat_prob.dtype).min
            flat_spans = candidates.indices.reshape(bsz, queries * cand_count, 2)

            def select(valid: torch.BoolTensor, requested: int):
                take = min(requested, queries * cand_count)
                secondary = (
                    torch.arange(queries * cand_count, device=device)
                    .view(1, 1, -1)
                    .expand(bsz, rel_count, -1)
                )
                end_key = flat_spans[..., 1].unsqueeze(1).expand(-1, rel_count, -1)
                end_order = torch.argsort(
                    end_key.gather(-1, secondary), dim=-1, stable=True
                )
                secondary = secondary.gather(-1, end_order)
                start_key = flat_spans[..., 0].unsqueeze(1).expand(-1, rel_count, -1)
                start_order = torch.argsort(
                    start_key.gather(-1, secondary), dim=-1, stable=True
                )
                secondary = secondary.gather(-1, start_order)
                ordered_score = flat_prob.gather(-1, secondary)
                ordered_valid = valid.gather(-1, secondary)
                rank_in_secondary = torch.argsort(
                    ordered_score.masked_fill(~ordered_valid, floor),
                    dim=-1,
                    descending=True,
                    stable=True,
                )[..., :take]
                ranked = secondary.gather(-1, rank_in_secondary)
                selected_valid = valid.gather(-1, ranked)
                selected_prob = flat_prob.gather(-1, ranked)
                if take < requested:
                    pad = requested - take
                    ranked = F.pad(ranked, (0, pad))
                    selected_valid = F.pad(selected_valid, (0, pad), value=False)
                    selected_prob = F.pad(selected_prob, (0, pad))
                qslot = torch.div(ranked, cand_count, rounding_mode="floor")
                cslot = ranked - qslot * cand_count
                qslot = qslot.clamp(0, queries - 1)
                cslot = cslot.clamp(0, cand_count - 1)
                batch = torch.arange(bsz, device=device)[:, None, None]
                spans = candidates.indices[batch, qslot, cslot]
                return selected_prob, qslot, spans, selected_valid

            hp, hq, hspan, hvalid = select(head_valid, s.heads_per_relation)
            tp, tq, tspan, tvalid = select(tail_valid, s.tails_per_relation)
        else:
            flat_count = queries * cand_count
            flat_prob = probs.reshape(bsz, flat_count)
            flat_spans = candidates.indices.reshape(bsz, flat_count, 2)
            eligible = (
                candidates.valid_mask & candidates.query_mask.unsqueeze(-1)
            ).reshape(bsz, flat_count) & (flat_prob >= s.argument_threshold)
            floor = torch.finfo(flat_prob.dtype).min
            span_pos, score_pos = self._candidate_order(flat_prob, flat_spans)
            block = max(1, self.select_budget // max(1, bsz * flat_count))

            def select(member: torch.BoolTensor, requested: int):
                """Each relation's top ``requested`` eligible candidates of its member queries.

                Ranked by score (descending), ties by (start, end, index); when fewer qualify, the rest
                follow in (start, end, index) order and are marked invalid. One shared candidate order and
                a per-relation ``topk`` over unique keys, in blocks of relations under ``select_budget``:
                the same selection as sorting every relation's [Q*K] row, without the [B, R, Q*K] sorts.
                """
                take = min(requested, flat_count)
                ranked = torch.empty(
                    bsz, rel_count, take, dtype=torch.long, device=device
                )
                selected_valid = torch.empty(
                    bsz, rel_count, take, dtype=torch.bool, device=device
                )
                for r0 in range(0, rel_count, block):
                    r1 = min(r0 + block, rel_count)
                    valid = eligible.unsqueeze(1) & member[:, r0:r1].unsqueeze(
                        -1
                    ).expand(-1, -1, -1, cand_count).reshape(bsz, r1 - r0, flat_count)
                    key = torch.where(
                        valid,
                        score_pos.unsqueeze(1),
                        flat_count + span_pos.unsqueeze(1),
                    )
                    idx = key.topk(take, dim=-1, largest=False, sorted=True).indices
                    ranked[:, r0:r1] = idx
                    selected_valid[:, r0:r1] = valid.gather(-1, idx)
                selected_prob = (
                    flat_prob.unsqueeze(1).expand(-1, rel_count, -1).gather(-1, ranked)
                )
                if take < requested:
                    pad = requested - take
                    ranked = F.pad(ranked, (0, pad))
                    selected_valid = F.pad(selected_valid, (0, pad), value=False)
                    selected_prob = F.pad(selected_prob, (0, pad))
                qslot = torch.div(ranked, cand_count, rounding_mode="floor")
                cslot = ranked - qslot * cand_count
                qslot = qslot.clamp(0, queries - 1)
                cslot = cslot.clamp(0, cand_count - 1)
                batch = torch.arange(bsz, device=device)[:, None, None]
                spans = candidates.indices[batch, qslot, cslot]
                return selected_prob, qslot, spans, selected_valid

            hp, hq, hspan, hvalid = select(head_member, s.heads_per_relation)
            tp, tq, tspan, tvalid = select(tail_member, s.tails_per_relation)
        pair_score = hp.unsqueeze(-1) * tp.unsqueeze(-2)
        pair_valid = hvalid.unsqueeze(-1) & tvalid.unsqueeze(-2)
        same_span = (hspan.unsqueeze(-2) == tspan.unsqueeze(-3)).all(-1)
        pair_valid &= allow_self[..., None, None] | ~same_span
        pair_valid &= relation_valid[..., None, None]
        flat_pair_score = pair_score.flatten(2)
        flat_pair_valid = pair_valid.flatten(2)
        take = min(s.pair_cap, flat_pair_score.shape[-1])
        keep = torch.argsort(
            flat_pair_score.masked_fill(~flat_pair_valid, floor),
            dim=-1,
            descending=True,
            stable=True,
        )[..., :take]
        kept_valid = flat_pair_valid.gather(-1, keep)
        if take < s.pair_cap:
            keep = F.pad(keep, (0, s.pair_cap - take))
            kept_valid = F.pad(kept_valid, (0, s.pair_cap - take), value=False)
        hi = torch.div(keep, s.tails_per_relation, rounding_mode="floor")
        ti = keep - hi * s.tails_per_relation
        hi = hi.clamp(0, s.heads_per_relation - 1)
        ti = ti.clamp(0, s.tails_per_relation - 1)

        def gather_selected(values: torch.Tensor, index: torch.LongTensor):
            return values.gather(
                2,
                index.clamp(0, values.shape[2] - 1)
                .unsqueeze(-1)
                .expand(*index.shape, values.shape[-1]),
            )

        hs = gather_selected(hspan, hi)
        ts = gather_selected(tspan, ti)
        hp_out = hp.gather(2, hi.clamp(0, hp.shape[2] - 1))
        tp_out = tp.gather(2, ti.clamp(0, tp.shape[2] - 1))
        hq_out = hq.gather(2, hi.clamp(0, hq.shape[2] - 1))
        tq_out = tq.gather(2, ti.clamp(0, tq.shape[2] - 1))
        bi = torch.arange(bsz, device=device)[:, None, None].expand_as(keep)
        ri = torch.arange(rel_count, device=device)[None, :, None].expand_as(keep)

        flat_mask = kept_valid.reshape(-1)
        tensors = [
            bi.reshape(-1),
            ri.reshape(-1),
            hs[..., 0].reshape(-1),
            hs[..., 1].reshape(-1),
            ts[..., 0].reshape(-1),
            ts[..., 1].reshape(-1),
            hp_out.reshape(-1),
            tp_out.reshape(-1),
            hq_out.reshape(-1),
            tq_out.reshape(-1),
        ]
        tensors = [value[flat_mask] for value in tensors]
        flat_mask = torch.ones_like(tensors[0], dtype=torch.bool)
        out = RelationPairBatch(
            batch_index=tensors[0],
            relation_index=tensors[1],
            head_start=tensors[2],
            head_end=tensors[3],
            tail_start=tensors[4],
            tail_end=tensors[5],
            head_prob=tensors[6],
            tail_prob=tensors[7],
            pair_mask=flat_mask,
        )
        _metadata(out, tensors[8], tensors[9], query_layouts, relation_schemas)
        return out


def _validate_generator(generator):
    if type(generator) is not TypedRelationPairGenerator:
        raise TypeError("Expected the upstream relation generator")
    for name in ("generate", "generate_batched", "_candidate_order"):
        if name in vars(generator):
            raise TypeError(f"Custom relation method {name} is unsupported")
        member = vars(TypedRelationPairGenerator).get(name)
        if name == "_candidate_order":
            if gliner2.__version__ == "2.1.0" and name not in vars(
                TypedRelationPairGenerator
            ):
                continue
            if type(member) is not staticmethod:
                raise TypeError("Expected the upstream _candidate_order")
            member = member.__func__
        if not _is_upstream(member, relations, f"TypedRelationPairGenerator.{name}"):
            raise TypeError(f"Expected the upstream relation method {name}")


@contextmanager
def bulk_relations(model, *, on_fallback=None, counts=None):
    """Temporarily enable on a dedicated model outside request execution."""
    original = model.relation_pair_generator
    _validate_generator(original)
    trial = BulkRelationPairs(original.settings, on_fallback=on_fallback, counts=counts)
    if hasattr(original, "select_budget"):
        trial.select_budget = original.select_budget
    with _temporary_attribute(model, "relation_pair_generator", trial):
        yield model
