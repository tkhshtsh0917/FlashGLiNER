"""Run the distributed two-update example on CPU with fresh optimizer state."""

import os
import py_compile
import random
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch

from flashgliner import fast_records


@pytest.fixture
def example():
    path = Path(__file__).resolve().parents[1] / "examples/verify_record_training.py"
    module = ModuleType("record_example")
    module.__file__ = str(path)
    exec(compile(path.read_bytes(), str(path), "exec"), vars(module))
    states = (
        random.getstate(),
        np.random.get_state(),
        torch.get_deterministic_debug_mode(),
    )
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        try:
            torch.use_deterministic_algorithms(True)
            yield module
        finally:
            random.setstate(states[0])
            np.random.set_state(states[1])
            torch.set_deterministic_debug_mode(states[2])
            if torch.get_num_threads() != threads:
                torch.set_num_threads(threads)


def test_record_update_parity(example):
    upstream = example.run_updates()
    assert upstream == example.run_updates(observe=False)
    fast_records.apply()
    try:
        assert upstream == example.run_updates()
        assert upstream == example.run_updates(observe=False)
    finally:
        fast_records.revert()
    assert upstream == example.run_updates()


def test_modern_bert(example, monkeypatch):
    from transformers import ModernBertConfig

    make = example.make_model

    def modern():
        tokenizer = make().processor.tokenizer
        encoder = ModernBertConfig(
            vocab_size=len(tokenizer),
            hidden_size=16,
            num_attention_heads=2,
            intermediate_size=32,
            num_hidden_layers=25,
            pad_token_id=0,
            bos_token_id=2,
            eos_token_id=3,
            cls_token_id=2,
            sep_token_id=3,
            mlp_dropout=0.1,
        )
        config = example.ExtractorConfig(
            architecture="boundary",
            attn_implementation="sdpa",
            boundary_head=dict(
                candidate_pool="per_query",
                boundary_dim=16,
                pair_dim=16,
                candidate_budget=32,
                training_candidate_budget=32,
            ),
        )
        return example.AutoExtractor.from_config(
            config, tokenizer=tokenizer, encoder_config=encoder
        )

    monkeypatch.setattr(example, "make_model", modern)
    reference = example.run_updates()
    active, restored = example.compare_patch(fast_records)
    assert reference == active == restored


@pytest.mark.parametrize("patched", [False, True])
def test_one_group_silently_skipped(example, monkeypatch, patched):
    compute = example.records.compute_group_loss
    count = 0

    def missing(group, records):
        nonlocal count
        count += 1
        if count == 2:
            raise ValueError("skip one group in the second batch")
        return compute(group, records)

    monkeypatch.setattr(example.records, "compute_group_loss", missing)
    before = example.bindings()
    with pytest.raises(example.CheckError, match="update 2 Incomplete Record path"):
        if patched:
            example.compare_patch(fast_records)
        else:
            example.run_updates()
    assert count == 3
    assert before == example.bindings()


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("outside", "Gold outside"),
        ("list", "Incorrect positive"),
        ("order", "Unexpected Record group"),
        ("column", "Incorrect positive"),
        ("missing", "Incomplete Record path"),
    ],
)
def test_group_evidence(example, monkeypatch, fault, reason):
    check = example.check_groups

    def altered(batch, events):
        if len(batch) == 2:
            group = events[0][2]
            if fault == "outside":
                j = next(
                    i for i, f in enumerate(group.field_specs) if f.name == "products"
                )
                spans = group.field_spans[j].clone()
                spans[:] = 0
                group.field_spans[j] = spans
                events[j + 1] = ("span", {(0, 0): len(spans) - 1})
            elif fault == "list":
                events[4] = ("products", [])
            elif fault == "order":
                events = events[6:] + events[:6]
            elif fault == "column":
                events[3] = ("name", [0])
            else:
                events.pop(4)
        check(batch, events)

    monkeypatch.setattr(example, "check_groups", altered)
    with pytest.raises(example.CheckError, match="update 2 " + reason):
        example.run_updates()


def test_missing_second_step(example, monkeypatch):
    step = torch.optim.AdamW.step

    def once(optimizer):
        if not optimizer.state:
            return step(optimizer)

    monkeypatch.setattr(torch.optim.AdamW, "step", once)
    with pytest.raises(example.CheckError, match="update 2 missing update"):
        example.run_updates()


def test_nonfinite_final_state(example, monkeypatch):
    step = torch.optim.AdamW.step

    def corrupt(optimizer):
        step(optimizer)
        state = next(iter(optimizer.state.values()))
        if state["step"] == 2:
            state["exp_avg"].fill_(float("inf"))

    monkeypatch.setattr(torch.optim.AdamW, "step", corrupt)
    with pytest.raises(example.CheckError, match="Nonfinite tensor"):
        example.run_updates()


def test_incomplete_installation(example, monkeypatch):
    original = example.bindings()
    apply = fast_records.apply

    for index, (obj, name) in enumerate(
        (
            (example.records.RecordHead, "forward_group"),
            (example.records, "_span_index"),
            (example.records, "_list_field_bce"),
        )
    ):
        if index == 2 and example.gliner2.__version__ == "2.1.0":
            continue

        def partial(obj=obj, name=name, index=index):
            apply()
            setattr(obj, name, original[index])

        monkeypatch.setattr(fast_records, "apply", partial)
        with pytest.raises(example.CheckError, match="Incomplete Record installation"):
            example.compare_patch(fast_records)
        assert original == example.bindings()


def test_interrupt_restores_observer_and_patch(example, monkeypatch):
    before = example.bindings()

    def stop(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(example.records, "compute_group_loss", stop)
    with pytest.raises(KeyboardInterrupt):
        example.compare_patch(fast_records)
    assert example.sys.getprofile() is None
    assert before == example.bindings()


def test_reject_existing_patch(example):
    fast_records.apply()
    try:
        owned = example.bindings()
        with pytest.raises(example.CheckError, match="without a Record patch"):
            example.worker("patched", None)
        assert example.bindings() == owned
    finally:
        fast_records.revert()


def test_reject_existing_observer(example, monkeypatch):
    monkeypatch.setattr(example.sys, "getprofile", lambda: object())
    with pytest.raises(example.CheckError, match="without tracing"):
        example.observed_forward(None, None)


def test_hashes_distinguish_small_differences(example):
    x = torch.zeros(1)
    values = [
        x,
        -x,
        x.double(),
        x.reshape(()),
        torch.nextafter(x, x + 1),
        None,
        [x],
        (x,),
        {"x": x, "y": None},
        {"y": None, "x": x},
    ]
    assert len({example.fingerprint(v) for v in values}) == len(values)


@pytest.mark.parametrize(
    "stage,section",
    [
        ("Upstream repeat", "random state"),
        ("Patched run", "gradients"),
        ("After removal", "optimizer"),
    ],
)
def test_first_difference(example, stage, section):
    key = "update 2 " + section
    with pytest.raises(example.CheckError, match=stage + " differs at " + key):
        example.check_match({key: 1, "later": 0}, {key: 2, "later": 1}, stage)


@pytest.mark.parametrize("returncode,stdout", [(1, "[]"), (0, "[{},{}]"), (0, "")])
def test_incomplete_child(example, monkeypatch, returncode, stdout):
    monkeypatch.setattr(
        example.subprocess,
        "run",
        lambda *a, **kw: example.subprocess.CompletedProcess(
            [], returncode, stdout, "sensitive input"
        ),
    )
    with pytest.raises(example.CheckError, match="patched") as caught:
        example.launch("patched")
    assert "sensitive input" not in str(caught.value)


@pytest.mark.parametrize("fault", ["shared", "disabled"])
def test_wrong_path(example, monkeypatch, fault):
    model = example.make_model("shared" if fault == "shared" else "per_query")
    if fault == "disabled":
        monkeypatch.setattr(model, "enable_records", False)
    monkeypatch.setattr(example, "make_model", lambda: model)
    with pytest.raises(example.CheckError, match="Need per_query"):
        example.run_updates()


def test_loss_item_missing(example, monkeypatch):
    observe = example.observed_forward

    def altered(*args):
        out = observe(*args)
        del out.losses["record_field_loss"]
        return out

    monkeypatch.setattr(example, "observed_forward", altered)
    with pytest.raises(example.CheckError, match="missing Record loss"):
        example.run_updates()


def test_missing_removal(example, monkeypatch):
    revert = fast_records.revert
    monkeypatch.setattr(fast_records, "revert", lambda: None)
    try:
        with pytest.raises(example.CheckError, match="Removal failed"):
            example.compare_patch(fast_records)
    finally:
        revert()


def test_unstable_baseline_stops_before_patch(example, monkeypatch):
    calls = []

    def unstable(stage):
        calls.append(stage)
        return [{"initial": len(calls)}]

    monkeypatch.setattr(example, "launch", unstable)
    monkeypatch.setattr(example.sys, "argv", ["example"])
    with pytest.raises(SystemExit, match=r"Inconclusive baseline.*differs at initial"):
        example.main()
    assert calls == ["upstream", "upstream"]


def test_standalone_reads_source_even_with_matching_bytecode(example, tmp_path):
    path = tmp_path / "fast_records.py"
    path.write_bytes(b"revision = 1")
    stamp = path.stat().st_mtime_ns
    py_compile.compile(
        str(path),
        doraise=True,
        invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP,
    )
    path.write_bytes(b"revision = 2")
    os.utime(path, ns=(stamp, stamp))
    assert example.load_patch(path).revision == 2


def test_wrong_natural_anchor(example, monkeypatch):
    rows = example.examples

    def change_anchor(step):
        for text, row in rows(step):
            shop = row["record_metadata"]["shop"]
            shop["anchor"] = "products"
            shop["fields"]["name"] = {"cardinality": "required_one"}
            yield text, row

    monkeypatch.setattr(example, "examples", change_anchor)
    with pytest.raises(example.CheckError, match="update 1 Unexpected Record anchor"):
        example.run_updates()


@pytest.mark.parametrize("index", [0, 1])
def test_positive_column_outside_loss_row(example, monkeypatch, index):
    head = example.records.RecordHead
    assign = head._assign_logits

    def absent_only(*args, **kwargs):
        logits = assign(*args, **kwargs)
        logits[index] = logits[index][:, :1]
        return logits

    monkeypatch.setattr(head, "_assign_logits", absent_only)
    with pytest.raises(example.CheckError, match="update 1 Positive column outside"):
        example.run_updates()


def test_one_group_without_loss_weight(example, monkeypatch):
    compute = example.records.compute_group_loss
    calls = 0

    def unweighted(group, records):
        nonlocal calls
        losses = compute(group, records)
        calls += 1
        if calls == 2:
            losses["field_count"] = 0
        return losses

    monkeypatch.setattr(example.records, "compute_group_loss", unweighted)
    with pytest.raises(example.CheckError, match="update 2 Unexpected field count"):
        example.run_updates()
    assert calls == 3


def test_upstream_aliases_do_not_count_as_replacements(example):
    group, span, bce = example.bindings()
    noop = SimpleNamespace(
        _forward_group=group,
        _span_index=span,
        _list_field_bce=bce,
        apply=lambda: None,
        revert=lambda: None,
    )
    with pytest.raises(
        example.CheckError, match="Expected distinct Record replacements"
    ):
        example.compare_patch(noop)
