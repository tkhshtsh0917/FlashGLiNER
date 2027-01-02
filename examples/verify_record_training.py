"""Offline CPU comparison for a natural Record with one anchor and one list."""

import argparse
import hashlib
import importlib.util
import json
import os
import random
import re
import subprocess
import sys
import warnings
from dataclasses import fields, is_dataclass
from pathlib import Path

import gliner2
import numpy as np
import torch
from gliner2 import AutoExtractor, ExtractorConfig
from gliner2.models.boundary import records
from gliner2.processor import SchemaTransformer
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import DebertaV2Config, PreTrainedTokenizerFast


class CheckError(Exception):
    """Only report fixed stage names to the caller."""


def require(condition, message):
    if not condition:
        raise CheckError(message)


def make_model(pool="per_query"):
    words = "[PAD] [UNK] [CLS] [SEP] ( ) , | . north sells tea coffee shop name products".split()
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
        architecture="boundary",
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
        )


def examples(step):
    for product in ["tea"] if step == 1 else ["tea", "coffee"]:
        yield (
            f"North sells {product}.",
            {
                "json_structures": [{"shop": {"name": "North", "products": [product]}}],
                "record_metadata": {
                    "shop": {
                        "mode": "natural",
                        "anchor": "name",
                        "fields": {"products": {"cardinality": "zero_or_more"}},
                    }
                },
            },
        )


# Expected half-open word spans. Both rows have the same layout.
GOLD = {"name": (0, 1), "products": (2, 3)}


def fingerprint(value):
    """Preserve mapping order, types, tensor shapes and exact CPU bytes."""

    def pack(x):
        if isinstance(x, torch.Tensor):
            require(torch.isfinite(x).all(), "Nonfinite tensor")
            raw = x.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
            return [
                "tensor",
                str(x.dtype),
                list(x.shape),
                hashlib.sha256(raw).hexdigest(),
            ]
        if isinstance(x, np.ndarray):
            return [
                "array",
                x.dtype.str,
                list(x.shape),
                hashlib.sha256(x.tobytes()).hexdigest(),
            ]
        if isinstance(x, dict):
            return ["map", [[pack(k), pack(v)] for k, v in x.items()]]
        if isinstance(x, (tuple, list)):
            return [type(x).__name__, [pack(v) for v in x]]
        if is_dataclass(x):
            return [
                type(x).__name__,
                [[f.name, pack(getattr(x, f.name))] for f in fields(x)],
            ]
        if isinstance(x, (bool, int, float, str)) or x is None:
            return x
        raise TypeError(type(x).__name__)

    return hashlib.sha256(json.dumps(pack(value), allow_nan=False).encode()).hexdigest()


def bindings():
    return (
        records.RecordHead.forward_group,
        records._span_index,
        records._list_field_bce,
    )


def observed_forward(model, batch):
    """Observe successful returns only in this dedicated, single-threaded example."""
    require(
        sys.getprofile() is None and sys.gettrace() is None,
        "Use a fresh process without tracing",
    )
    group, span, bce = bindings()
    watched = {
        group.__code__: "group",
        span.__code__: "span",
        bce.__code__: "products",
        records._scalar_field_nll.__code__: "name",
        records.compute_group_loss.__code__: "loss",
    }
    events = []

    def observe(frame, event, result):
        if event != "return" or result is None:
            return
        kind = watched.get(frame.f_code)
        if kind == "group":
            events.append((kind, frame.f_locals["sample_index"], result))
        elif kind == "span":
            events.append((kind, result))
        elif kind in GOLD:
            key = "target_cols" if kind == "name" else "positive_cols"
            width = frame.f_locals["logits_row"].shape[-1]
            events.append((kind, list(frame.f_locals[key]), width))
        elif kind == "loss":
            events.append((kind, frame.f_locals["group"], result.get("field_count")))

    sys.setprofile(observe)
    try:
        output = model(batch)
    finally:
        sys.setprofile(None)
    check_groups(batch, events)
    return output


def check_groups(batch, events):
    # The upstream loss can skip a group or field and still return a finite loss.
    require(len(events) == 6 * len(batch), "Incomplete Record path")
    for i, targets in enumerate(batch.targets.records):
        start, *calls, end = events[i * 6 : (i + 1) * 6]
        require(
            start[:2] == ("group", i) and end[0] == "loss" and end[1] is start[2],
            "Unexpected Record group",
        )
        group = start[2]
        require(
            len(targets) == 1 and group.spec.mode == "natural",
            "Expected one natural Record",
        )
        names = [f.name for f in group.field_specs]
        require(len(names) == 2 and set(names) == set(GOLD), "Unexpected fields")
        anchor = group.field_specs[names.index("name")]
        anchor_id = group.spec.anchor_query_id
        require(
            anchor.is_anchor
            and anchor.query_id == anchor_id == targets[0].anchor_query_id,
            "Unexpected Record anchor",
        )
        require(end[2] == len(GOLD), "Unexpected field count")
        for j, field in enumerate(group.field_specs):
            name = field.name
            target = targets[0].field_for_query(field.query_id)
            require(
                target and target.values == ((GOLD[name],),), "Unexpected gold span"
            )
            spans = [tuple(s) for s in group.field_spans[j].tolist()]
            index = {s: k for k, s in enumerate(spans)}
            require(calls[j] == ("span", index), "Unexpected span index")
            require(GOLD[name] in index, "Gold outside candidate pool")
            column = index[GOLD[name]] + 1
            loss_call = calls[j + 2]
            require(loss_call[:2] == (name, [column]), "Incorrect positive column")
            # Column zero is ABSENT. A loss can return normally without a valid positive.
            require(1 <= column < loss_call[2], "Positive column outside loss row")


def run_updates(*, observe=True):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    model = make_model().train()
    require(
        getattr(getattr(model, "boundary_settings", None), "candidate_pool", None)
        == "per_query"
        and model.enable_records,
        "Need per_query Records",
    )
    sampling = model.processor.sampling_config
    sampling.remove_json_field_prob = 0.0
    sampling.remove_json_structure_prob = 0.0
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    report = {"initial": fingerprint((model.state_dict(), optimizer.state_dict()))}
    for step in (1, 2):
        prefix = f"update {step} "
        optimizer.zero_grad(set_to_none=True)
        rows = list(examples(step))
        batch = model.processor.collate_fn_train(rows, architecture="boundary")
        require(
            len(batch) == len(batch.targets.records) == len(rows) == step
            and list(batch.original_texts) == [r[0] for r in rows],
            prefix + "row mismatch",
        )
        report[prefix + "input"] = fingerprint(
            (
                batch.input_ids,
                batch.attention_mask,
                batch.text_word_mask,
                batch.text_word_indices,
            )
        )
        report[prefix + "targets"] = fingerprint(
            (
                batch.record_specs,
                batch.targets.records,
                batch.targets.mention_pairs,
                batch.targets.mention_mask,
            )
        )
        require(
            torch.are_deterministic_algorithms_enabled(),
            "Enable deterministic algorithms",
        )
        try:
            output = observed_forward(model, batch) if observe else model(batch)
        except CheckError as error:
            raise CheckError(prefix + str(error)) from error
        c = output.candidates
        report[prefix + "candidates"] = fingerprint(
            (c.indices, c.valid_mask, c.pair_logits[c.valid_mask])
        )
        require(
            {"record_object_loss", "record_field_loss"} <= output.losses.keys(),
            prefix + "missing Record loss",
        )
        report[prefix + "loss"] = fingerprint((output.total_loss, output.losses))
        output.total_loss.backward()
        report[prefix + "gradients"] = fingerprint(
            {k: p.grad for k, p in model.named_parameters()}
        )
        witnesses = (
            model.record_decoder.cand_proj.weight,
            model.encoder.get_input_embeddings().weight,
        )
        before = [p.detach().clone() for p in witnesses]
        for p in witnesses:
            require(
                p.grad is not None and p.grad.abs().max() > 0,
                prefix + "inactive gradient",
            )
        optimizer.step()
        for p, old in zip(witnesses, before, strict=True):
            require(
                optimizer.state.get(p, {}).get("step") == step
                and not torch.equal(old, p),
                prefix + "missing update",
            )
        report[prefix + "weights"] = fingerprint(model.state_dict())
        report[prefix + "optimizer"] = fingerprint(optimizer.state_dict())
        report[prefix + "random state"] = fingerprint(
            (random.getstate(), np.random.get_state(), torch.get_rng_state())
        )
    return report


def load_patch(file):
    if file is None:
        require(
            importlib.util.find_spec("flashgliner") is not None,
            "Install the wheel or use --standalone",
        )
        from flashgliner import fast_records

        return fast_records
    require(
        file.is_file() and file.suffix == ".py", "Expected a standalone Python file"
    )
    spec = importlib.util.spec_from_file_location("fast_records", file)
    module = importlib.util.module_from_spec(spec)
    # -B prevents writes but can still read stale bytecode for a same-size edit.
    code = compile(file.read_bytes(), str(file), "exec", dont_inherit=True)
    exec(code, vars(module))
    return module


def compare_patch(module):
    original = bindings()
    keep_bce = gliner2.__version__ == "2.1.0"
    expected = (
        module._forward_group,
        module._span_index,
        original[2] if keep_bce else module._list_field_bce,
    )
    require(
        expected[0] is not original[0]
        and expected[1] is not original[1]
        and (keep_bce or expected[2] is not original[2]),
        "Expected distinct Record replacements",
    )
    module.apply()
    try:
        require(bindings() == expected, "Incomplete Record installation")
        active = run_updates()
        require(bindings() == expected, "Record bindings changed")
    finally:
        module.revert()
    require(
        bindings() == original and not hasattr(records, "_flashgliner_record_owner"),
        "Removal failed",
    )
    try:
        return active, run_updates()
    except CheckError as error:
        raise CheckError(f"After removal: {error}") from error


def worker(stage, file):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    require(
        callable(getattr(torch, "nonzero_static", None)),
        "Requires torch.nonzero_static",
    )
    require(gliner2.__version__ in ("2.1.0", "2.2.0", "2.2.2"), "Unsupported GLiNER2")
    require(
        not hasattr(records, "_flashgliner_record_owner")
        and all(fn.__globals__ is vars(records) for fn in bindings()),
        "Start without a Record patch",
    )
    if stage == "upstream":
        return [run_updates()]
    original = bindings()
    module = load_patch(file)
    require(bindings() == original, "Import changed Record bindings")
    return compare_patch(module)


def check_match(reference, actual, stage):
    require(reference.keys() == actual.keys(), f"{stage} incomplete comparison")
    for key, value in reference.items():
        require(value == actual[key], f"{stage} differs at {key}")


def launch(stage, file=None):
    # Re-enter through an isolated interpreter, even from a source checkout.
    cmd = [
        sys.executable,
        "-I",
        "-B",
        *(["-O"] if sys.flags.optimize else []),
        str(Path(__file__).resolve()),
        "--worker",
        stage,
    ]
    if file is not None:
        cmd.extend(["--standalone", str(file)])
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=180,
        env={
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false",
        },
    )
    if result.returncode:
        detail = result.stderr.splitlines()[-1] if result.stderr else ""
        if not detail.startswith("Check failed: "):
            detail = "Child process failed. Check dependencies and model setup."
        raise CheckError(f"{stage} — {detail}")
    try:
        reports = json.loads(result.stdout)
    except ValueError:
        raise CheckError(f"{stage} invalid worker output") from None
    sections = (
        "input",
        "targets",
        "candidates",
        "loss",
        "gradients",
        "weights",
        "optimizer",
        "random state",
    )
    keys = {"initial", *(f"update {i} {k}" for i in (1, 2) for k in sections)}
    expected = 1 if stage == "upstream" else 2
    require(
        isinstance(reports, list)
        and len(reports) == expected
        and all(
            isinstance(r, dict)
            and r.keys() == keys
            and all(
                isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v)
                for v in r.values()
            )
            for r in reports
        ),
        f"{stage} incomplete run",
    )
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--standalone",
        type=Path,
        help="Path to a trusted fast_records.py instead of the installed package",
    )
    parser.add_argument(
        "--worker", choices=["upstream", "patched"], help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.worker, args.standalone)))
        return

    try:
        (first,) = launch("upstream")
        (second,) = launch("upstream")
        check_match(first, second, "Upstream repeat")
    except CheckError as error:
        raise SystemExit(f"Inconclusive baseline — {error}") from None
    active, removed = launch("patched", args.standalone)
    check_match(first, active, "Patched run")
    check_match(first, removed, "After removal")
    route = "standalone" if args.standalone else "package"
    print(f"GLiNER2 {gliner2.__version__}, CPU, Boundary, per_query, {route}")
    print("Matched 2 updates in each run (upstream twice, patched, restored).")
    print("Each run covered all 3 groups with 3 anchor and 3 list positives.")


if __name__ == "__main__":
    try:
        main()
    except CheckError as error:
        sys.exit(f"Check failed: {error}")
    except subprocess.TimeoutExpired:
        sys.exit("Incomplete run. Worker exceeded 180 seconds.")
