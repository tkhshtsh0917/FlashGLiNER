"""CPU parity with the upstream Record head on synthetic candidates."""

import types

import gliner2
import pytest
import torch
from gliner2.models.boundary import records as R
from gliner2.processing.records import FieldCardinality, RecordFieldSpec, RecordSpec
from gliner2.processing.targets import RecordFieldTarget, RecordTarget

from flashgliner import fast_records


def same_bits(a, b):
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(
            a.detach().contiguous().reshape(-1).view(torch.uint8),
            b.detach().contiguous().reshape(-1).view(torch.uint8),
        )
    )


B, Q, C, H = 2, 6, 14, 16


def make_inputs(seed):
    g = torch.Generator().manual_seed(seed)
    valid = torch.rand(B, Q, C, generator=g) > 0.35
    valid[1, 2] = False  # One field has no candidates.
    starts = torch.randint(0, 30, (B, Q, C), generator=g)
    ends = starts + torch.randint(1, 4, (B, Q, C), generator=g)
    indices = torch.stack([starts, ends], dim=-1)
    indices[0, 1, 5] = indices[0, 1, 4]  # Duplicate span, last index wins.
    valid[0, 1, 4] = valid[0, 1, 5] = True
    pair_logits = torch.randn(B, Q, C, generator=g).requires_grad_()
    states = torch.randn(B, Q, C, H, generator=g).requires_grad_()
    qs = torch.randn(B, Q, H, generator=g).requires_grad_()
    cand = types.SimpleNamespace(
        valid_mask=valid,
        indices=indices,
        pair_logits=pair_logits,
        candidate_states=states,
    )
    return cand, qs


def make_spec(mode):
    fields = (
        RecordFieldSpec(1, "a", 0, FieldCardinality.REQUIRED_ONE, is_anchor=True),
        RecordFieldSpec(2, "b", 1, FieldCardinality.OPTIONAL_ONE),
        RecordFieldSpec(3, "c", 2, FieldCardinality.ZERO_OR_MORE),
        RecordFieldSpec(
            9, "out_of_range", 3, FieldCardinality.OPTIONAL_ONE
        ),  # Outside the query range.
    )
    return RecordSpec(
        0,
        "t",
        "structure",
        mode,
        fields,
        anchor_query_id=1 if mode == "natural" else None,
    )


def make_records(cand, i, n):
    """Select targets from valid candidates to exercise the field loss."""
    recs = []
    for k in range(n):
        vals = []
        for qid in (1, 2, 3):
            idx = [j for j in range(C) if cand.valid_mask[i, qid, j]]
            if not idx:
                continue
            j = idx[(k * 3 + qid) % len(idx)]
            s, e = (int(x) for x in cand.indices[i, qid, j])
            vals.append(RecordFieldTarget(qid, (((s, e),),)))
        recs.append(RecordTarget(f"r{k}", 0, tuple(vals), anchor_query_id=1))
    return recs


def run(head, mode, seed, i):
    cand, qs = make_inputs(seed)
    spec = make_spec(mode)
    group = R.RecordHead.forward_group(head, spec, qs[i], cand, i)
    recs = make_records(cand, i, 2)
    losses = R.compute_group_loss(group, recs)
    total = losses["object_loss"] + losses["field_loss"]
    head.zero_grad(set_to_none=True)
    total.backward()
    grads = {
        n: p.grad.clone() for n, p in head.named_parameters() if p.grad is not None
    }
    grads.update(
        {
            "pair_logits": cand.pair_logits.grad.clone()
            if cand.pair_logits.grad is not None
            else None,
            "states": cand.candidate_states.grad.clone(),
            "qs": qs.grad.clone(),
        }
    )
    return group, losses, grads


def assert_group_equal(reference, actual):
    g0, l0, d0 = reference
    g1, l1, d1 = actual
    assert g0.instance_spans == g1.instance_spans
    assert g0.instance_seed == g1.instance_seed
    assert same_bits(g0.object_logits, g1.object_logits)
    for a, b in zip(g0.field_spans, g1.field_spans, strict=True):
        assert a.dtype == b.dtype and same_bits(a, b)
    for a, b in zip(g0.assign_logits, g1.assign_logits, strict=True):
        assert same_bits(a, b)
    assert l0.keys() == l1.keys()
    assert l0["field_loss"] > 0
    for k in l0:
        a, b = l0[k], l1[k]
        if isinstance(a, torch.Tensor):
            assert a.dtype == b.dtype == torch.float32 and torch.isfinite(a), k
            assert same_bits(a, b), k
        else:
            assert a == b, k
    assert d0.keys() == d1.keys()
    for k in d0:
        a, b = d0[k], d1[k]
        if a is None or b is None:
            assert a is b, k
        else:
            assert a.dtype == b.dtype == torch.float32 and torch.isfinite(a).all(), k
            assert same_bits(a, b), k
    for name in ("inst_proj.weight", "field_proj.weight", "cand_proj.weight"):
        assert torch.count_nonzero(d0[name]) > 0, name


@pytest.mark.parametrize("mode", ["natural", "latent", "anchorless"])
@pytest.mark.parametrize("seed,i", [(0, 0), (1, 1), (2, 0)])
def test_fast_records_bitwise_equal(mode, seed, i):
    torch.manual_seed(123)
    head = R.RecordHead(hidden_size=H, record_dim=8, instance_queries=4)
    fast_records.revert()
    reference = run(head, mode, seed, i)
    assert_group_equal(reference, run(head, mode, seed, i))
    fast_records.apply()
    try:
        assert_group_equal(reference, run(head, mode, seed, i))
    finally:
        fast_records.revert()
    assert_group_equal(reference, run(head, mode, seed, i))


def test_span_index_matches_original_including_duplicates():
    t = torch.tensor([[0, 2], [3, 5], [0, 2], [7, 9]])
    fast_records.revert()
    want = R._span_index(t)
    assert fast_records._span_index(t) == want == {(0, 2): 2, (3, 5): 1, (7, 9): 3}
    t._fast_py_spans = [(0, 2), (3, 5), (0, 2), (7, 9)]
    assert fast_records._span_index(t) == want


def test_apply_and_revert_are_idempotent():
    orig = R.RecordHead.forward_group
    span_index = R._span_index
    list_loss = getattr(R, "_list_field_bce", None)
    expected = (
        fast_records._list_field_bce
        if gliner2.__version__ in ("2.2.0", "2.2.2")
        else list_loss
    )
    try:
        fast_records.apply()
        fast_records.apply()
        assert R.RecordHead.forward_group is fast_records._forward_group
        assert R._span_index is fast_records._span_index
        assert getattr(R, "_list_field_bce", None) is expected
    finally:
        fast_records.revert()
        fast_records.revert()
    assert R.RecordHead.forward_group is orig
    assert R._span_index is span_index
    assert getattr(R, "_list_field_bce", None) is list_loss


def test_rounded_difference_is_detected():
    a = torch.tensor(3.5)
    b = a * (1 + 1e-6)
    assert torch.allclose(a, b) and not same_bits(a, b)


if gliner2.__version__ in ("2.2.0", "2.2.2"):

    def evaluate(fn, n, cols):
        row = torch.randn(n + 1, generator=torch.Generator().manual_seed(42))
        loss = fn(row.requires_grad_(), cols)
        assert loss.dtype == torch.float32 and torch.isfinite(loss)
        if not n:
            assert loss == 0 and not loss.requires_grad
            return loss, None
        loss.backward()
        assert torch.isfinite(row.grad).all()
        assert row.grad[0] == 0 and torch.count_nonzero(row.grad) == n
        return loss.detach(), row.grad

    @pytest.mark.parametrize(
        "n,cols",
        [
            (0, []),
            (1, []),
            (1, [1]),
            (5, [0, -1, 6]),
            (5, [5, 4, 3, 2, 1]),
            (5, [2, 4]),
            (5, [5, 1, 1, 0, -1, 6]),
            (257, list(range(257, 0, -3))),
        ],
    )
    def test_list_field_bce_bitwise_equal(n, cols):
        upstream, patched = R._list_field_bce, fast_records._list_field_bce
        loss, grad = evaluate(upstream, n, cols)
        for fn in (upstream, patched):
            other_loss, other_grad = evaluate(fn, n, cols)
            assert same_bits(loss, other_loss)
            assert same_bits(grad, other_grad) if n else other_grad is None

    def test_one_column_shift_changes_loss_and_gradient():
        upstream, patched = R._list_field_bce, fast_records._list_field_bce
        loss, grad = evaluate(upstream, 5, [2, 4])
        shifted_loss, shifted_grad = evaluate(patched, 5, [3, 5])
        assert not same_bits(loss, shifted_loss)
        assert not same_bits(grad, shifted_grad)


@pytest.mark.parametrize(
    "failure", [torch.cuda.OutOfMemoryError, RuntimeError, NotImplementedError]
)
def test_static_indices_retry_only_unsupported_operations(monkeypatch, failure):
    err = failure("injected failure")
    retries = []
    original = torch.nonzero

    def reject(*args, **kwargs):
        raise err

    def retry(*args, **kwargs):
        retries.append(1)
        return original(*args, **kwargs)

    mask = torch.tensor([True, False, True])
    monkeypatch.setattr(torch, "nonzero_static", reject)
    monkeypatch.setattr(torch, "nonzero", retry)
    fast_records.apply()
    try:
        if failure is NotImplementedError:
            assert fast_records._keep_indices(mask, 2).tolist() == [0, 2]
            assert retries == [1]
        else:
            with pytest.raises(failure) as caught:
                fast_records._keep_indices(mask, 2)
            assert caught.value is err and not retries
    finally:
        fast_records.revert()
