"""Reduce host reads for GLiNER2 boundary Record losses.

This standalone patch batches candidate masks and spans by group and
reuses the Python spans for indexing. On supported 2.2 releases it also
builds list loss indices from the known target columns.

Adapted from https://github.com/fastino-ai/GLiNER2 (Apache-2.0, see
LICENSE-gliner2). Changes to the upstream computations are marked ★.
Apply once in a dedicated process and revert in a finally block.
"""

from __future__ import annotations

from threading import Lock
from types import FunctionType

import torch
from torch.nn import functional as F

__all__ = ["apply", "revert"]

# reload() reuses the module dictionary. Keep both sides of every binding
# so the new revert() can remove functions installed by the previous code.
_OWNER = "_flashgliner_record_owner"
if "_ORIG" not in globals():
    _ORIG: dict = {}
    _LOCK = Lock()

# Recheck RecordHead.forward_group, _span_index, compute_group_loss and
# the list loss variant before adding another release to this standalone patch.
# 2.2.1 has different training code and has not been validated.
SUPPORTED_GLINER2 = ("2.1.0", "2.2.0", "2.2.2")


# Inference imports these checks here so the Colab training file stays standalone.
def _require_supported_version() -> str:
    import gliner2

    version = getattr(gliner2, "__version__", None)
    if version not in SUPPORTED_GLINER2:
        raise RuntimeError(
            f"Unsupported GLiNER2 version {version}. "
            f"Supported versions are {', '.join(SUPPORTED_GLINER2)}."
        )
    return version


def _is_upstream(fn, module, qualname: str) -> bool:
    """Recognize the original definition even when a wrapper copied its name."""
    return (
        type(fn) is FunctionType
        and fn.__globals__ is vars(module)
        and fn.__qualname__ == qualname
        and fn.__code__.co_qualname == qualname
    )


def _py_spans(t: torch.Tensor) -> list[tuple[int, int]]:
    py = getattr(t, "_fast_py_spans", None)
    if py is None:
        py = [(a, b) for a, b in t.tolist()]
    return py


def _span_index(field_spans: torch.LongTensor):
    # Keep the last index for each duplicate span, as in the upstream mapping.
    return {span: i for i, span in enumerate(_py_spans(field_spans))}


def _list_field_bce(logits_row: torch.Tensor, positive_cols: list[int]) -> torch.Tensor:
    """Adapted from GLiNER2 2.2.0 (Apache-2.0). Column zero means ABSENT."""
    cand_logits = logits_row[1:]
    n = cand_logits.shape[0]
    if not n:
        return logits_row.new_zeros(())

    # ★ A boolean mask selects each valid column once, in ascending order.
    positives = {col - 1 for col in positive_cols if 1 <= col <= n}
    n_pos = len(positives)
    target = torch.zeros_like(cand_logits)
    if n_pos:
        # Transfer both index sets together without reading any device values.
        order = sorted(positives)
        order.extend(i for i in range(n) if i not in positives)
        indices = torch.tensor(order, dtype=torch.long, device="cpu").to(
            cand_logits.device, non_blocking=True
        )
        pos = indices[:n_pos]
        target.index_fill_(0, pos, 1.0)

    bce = F.binary_cross_entropy_with_logits(cand_logits, target, reduction="none")
    if not n_pos:
        return bce.mean()
    # ★ Keep the two original means and their addition order.
    neg_mean = bce[indices[n_pos:]].mean() if n_pos < n else logits_row.new_zeros(())
    return bce[pos].mean() + neg_mean


def _keep_indices(mask: torch.Tensor, n: int) -> torch.Tensor:
    """Use the known output size to avoid reading the count from the device."""
    try:
        return torch.nonzero_static(mask, size=n).flatten()
    except NotImplementedError:
        # Only an unsupported operation warrants a retry. Propagate OOMs
        # and device failures to the caller without another allocation.
        return torch.nonzero(mask, as_tuple=False).flatten()


def _forward_group(
    self,
    spec,
    query_states: torch.Tensor,
    candidates,
    sample_index: int,
):
    """Adapted from GLiNER2 2.0.0 RecordHead.forward_group. See ★ markers."""
    from gliner2.models.boundary.records import RecordGroupOutput

    device = query_states.device
    field_specs = list(spec.fields)
    field_query_ids = [f.query_id for f in field_specs]
    query_count = min(
        query_states.shape[0],
        candidates.valid_mask.shape[1],
        candidates.pair_logits.shape[1],
        candidates.candidate_states.shape[1],
    )
    if query_count <= 0:
        raise ValueError("record routing requires at least one boundary query")
    valid_query_ids = [0 <= query_id < query_count for query_id in field_query_ids]
    safe_field_query_ids = [
        min(max(query_id, 0), query_count - 1) for query_id in field_query_ids
    ]

    # ★ Read all fields in one transfer, including validity flags and spans.
    vm = candidates.valid_mask[sample_index]  # [Q, C]
    ix = candidates.indices[sample_index]  # [Q, C, 2]
    qsel = torch.tensor(safe_field_query_ids, dtype=torch.long).to(
        vm.device, non_blocking=True
    )
    packed = torch.cat(
        [vm.index_select(0, qsel).unsqueeze(-1).to(ix.dtype), ix.index_select(0, qsel)],
        dim=-1,
    ).tolist()  # [F][C][keep?, start, end]

    field_cand_states: list[torch.Tensor] = []
    field_spans: list[torch.LongTensor] = []
    field_cand_mask: list[torch.BoolTensor] = []
    field_cand_logits: list[torch.Tensor] = []
    field_py_spans: list[list[tuple[int, int]]] = []
    cand_states_all = candidates.candidate_states
    for f, (qid, query_valid) in enumerate(zip(safe_field_query_ids, valid_query_ids)):
        mask = candidates.valid_mask[sample_index, qid] & query_valid  # [C]
        rows = packed[f]
        keep_list = [j for j, r in enumerate(rows) if r[0] and query_valid]
        keep = _keep_indices(mask, len(keep_list))  # ★ Replace torch.nonzero.
        spans = candidates.indices[sample_index, qid][keep]  # [Cf, 2]
        logits = candidates.pair_logits[sample_index, qid][keep]  # [Cf]
        states = cand_states_all[sample_index, qid][keep]  # [Cf, H]
        spans_l = spans.to(torch.long)
        py = [(rows[j][1], rows[j][2]) for j in keep_list]
        spans_l._fast_py_spans = py  # ★ Reuse in _span_index.
        field_py_spans.append(py)
        field_cand_states.append(states)
        field_spans.append(spans_l)
        field_cand_mask.append(
            torch.ones(keep.shape[0], dtype=torch.bool, device=device)
        )
        field_cand_logits.append(logits)

    fq = query_states[safe_field_query_ids]  # [F, H]

    instance_seed: list[tuple[int, int] | None] = []
    instance_spans: list[tuple[int, int] | None] = []

    if spec.mode == "natural":
        anchor_field_idx = field_query_ids.index(spec.anchor_query_id)
        anchor_states = field_cand_states[anchor_field_idx]  # [Ca, H]
        anchor_logits = field_cand_logits[anchor_field_idx]
        ni = anchor_states.shape[0]
        inst_states = anchor_states
        object_logits = anchor_logits
        anchor_py = field_py_spans[anchor_field_idx]
        for c in range(ni):
            instance_seed.append((anchor_field_idx, c))
            instance_spans.append(anchor_py[c])  # ★ Reuse the anchor span.
    elif spec.mode == "latent":
        seed_states: list[torch.Tensor] = []
        seed_scores: list[torch.Tensor] = []
        for f_idx, states in enumerate(field_cand_states):
            if states.shape[0] == 0:
                continue
            scores = self.latent_seed_head(states).squeeze(-1)  # [Cf]
            for c in range(states.shape[0]):
                seed_states.append(states[c])
                seed_scores.append(scores[c])
                instance_seed.append((f_idx, c))
                instance_spans.append(
                    field_py_spans[f_idx][c]
                )  # ★ Reuse the seed span.
        if seed_states:
            inst_states = torch.stack(seed_states, dim=0)
            object_logits = torch.stack(seed_scores, dim=0)
        else:
            inst_states = query_states.new_zeros((0, self.hidden_size))
            object_logits = query_states.new_zeros((0,))
    else:  # anchorless
        inst_states = self._anchorless_states(field_cand_states)  # [I, H]
        object_logits = self.object_head(inst_states).squeeze(-1)  # [I]
        for _ in range(inst_states.shape[0]):
            instance_seed.append(None)
            instance_spans.append(None)

    assign_logits = self._assign_logits(inst_states, fq, field_cand_states)

    return RecordGroupOutput(
        spec=spec,
        object_logits=object_logits,
        assign_logits=assign_logits,
        field_query_ids=field_query_ids,
        field_specs=field_specs,
        field_spans=field_spans,
        field_cand_mask=field_cand_mask,
        field_cand_logits=field_cand_logits,
        instance_seed=instance_seed,
        instance_spans=instance_spans,
    )


def _restore(records):
    """Release only our own replacements. Leave later edits in place."""
    conflicts = []
    for (obj, name), (original, installed) in _ORIG.items():
        current = vars(obj).get(name)
        if current is installed:
            setattr(obj, name, original)
        elif current is not original:
            conflicts.append(name)
    _ORIG.clear()
    if vars(records).get(_OWNER) is _ORIG:
        delattr(records, _OWNER)
    if conflicts:
        raise RuntimeError(
            f"Preserved external Record overrides: {', '.join(conflicts)}"
        )


def apply() -> None:
    """Apply once per dedicated process. Repeated calls do not nest."""
    version = _require_supported_version()
    if getattr(torch, "nonzero_static", None) is None:
        raise RuntimeError("The Record patch requires torch.nonzero_static")
    from gliner2.models.boundary import records

    with _LOCK:
        if _ORIG:
            if vars(records).get(_OWNER) is not _ORIG:
                raise RuntimeError("The Record patch lost ownership")
            for (obj, name), (_, installed) in _ORIG.items():
                if vars(obj).get(name) is not installed:
                    raise RuntimeError(f"Record patch changed while active: {name}")
            return

        try:
            # Separate imports have different locks but share this module.
            if vars(records).setdefault(_OWNER, _ORIG) is not _ORIG:
                raise RuntimeError("Another copy already owns the Record patch")
            targets = [
                (records.RecordHead, "forward_group", _forward_group),
                (records, "_span_index", _span_index),
            ]
            if version in ("2.2.0", "2.2.2"):
                targets.append((records, "_list_field_bce", _list_field_bce))

            # Validate every binding before writing the first one.
            for obj, name, replacement in targets:
                original = vars(obj).get(name)
                qualname = name if obj is records else f"RecordHead.{name}"
                if not _is_upstream(original, records, qualname):
                    raise RuntimeError(
                        f"Expected the upstream Record function {qualname}"
                    )
                _ORIG[obj, name] = (original, replacement)
            for obj, name, replacement in targets:
                setattr(obj, name, replacement)
        except BaseException:
            _restore(records)
            raise


def revert() -> None:
    """Restore owned bindings and report any preserved external changes."""
    with _LOCK:
        if not _ORIG:
            return
        from gliner2.models.boundary import records

        _restore(records)
