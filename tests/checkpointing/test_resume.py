"""Compare continuous CPU updates with disk-backed restarts at mode changes."""

import random
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import fields, is_dataclass
from itertools import pairwise

import numpy as np
import pytest
import torch
from gliner2.training.trainer import get_scheduler

from flashgliner import fast_records

from .test_training import _assert_equal, _bits, _update, make_batch, make_trainer

WIDTHS = (0, 1, 2, 2, 1, 0) * 2
STEPS = len(WIDTHS)
MODES = {
    "full": (25,) * STEPS,
    "fixed": (14,) * STEPS,
    "auto": (0, 14, 25, 25, 14, 0) * 2,
}
SCALES = ("consistency_scale", "gold_injection_prob", "soft_iou_scale")


def _snapshot(value):
    """Preserve order and exact tensor bytes, including masked candidate logits."""
    if isinstance(value, torch.Tensor):
        return value.shape, value.dtype, value.detach().numpy().tobytes()
    if is_dataclass(value):
        return tuple((f.name, _snapshot(getattr(value, f.name))) for f in fields(value))
    if isinstance(value, dict):
        return tuple((key, _snapshot(v)) for key, v in value.items())
    if isinstance(value, (list, tuple)):
        return tuple(map(_snapshot, value))
    return value


def _fresh(path):
    torch.random.default_generator.manual_seed(42)
    trainer = make_trainer(path)
    trainer._planned_max_steps = STEPS
    trainer.optimizer = trainer._create_optimizer()
    trainer.scheduler = get_scheduler(trainer.optimizer, "linear", STEPS, 0)
    trainer._setup_seed()
    return trainer, torch.Generator().manual_seed(19)


def _scales(trainer):
    head = trainer.model.boundary_head
    return {k: getattr(head, "_" + k) for k in SCALES}


def _save(path, trainer, sampler):
    kind, keys, *tail = np.random.get_state()
    torch.save(
        {
            "weights": trainer.model.state_dict(),
            "optimizer": trainer.optimizer.state_dict(),
            "scheduler": trainer.scheduler.state_dict(),
            "scales": _scales(trainer),
            "step": trainer.global_step,
            "epoch": trainer.epoch,
            "skipped": trainer._skip_counter,
            "accumulator": trainer._loss_accum,
            "finite": trainer._loss_finite_flag,
            "torch": torch.get_rng_state(),
            "sampler": sampler.get_state(),
            "numpy": (kind, keys.tolist(), *tail),
            "python": random.getstate(),
        },
        path,
    )


def _restore(path, trainer, sampler):
    state = torch.load(path, map_location="cpu", weights_only=True)
    trainer.model.load_state_dict(state["weights"])
    trainer.optimizer.load_state_dict(state["optimizer"])
    trainer.scheduler.load_state_dict(state["scheduler"])
    for name in SCALES:
        getattr(trainer.model.boundary_head, "set_" + name)(state["scales"][name])
    trainer.global_step = state["step"]
    trainer.epoch = state["epoch"]
    trainer._skip_counter = state["skipped"]
    trainer._loss_accum = state["accumulator"]
    trainer._loss_finite_flag = state["finite"]
    sampler.set_state(state["sampler"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])


def _trial(trainer, arm, count):
    # The reference can also run against the original 0.1.0 wheel.
    if arm == "full":
        return nullcontext()
    from flashgliner.checkpointing import Limits, Policy
    from flashgliner.checkpointing.trainer import checkpoint_trial

    policy = Policy(gc0=(Limits(480, 418, 4, 128),), gc14=(Limits(512, 450, 5, 160),))
    return checkpoint_trial(
        trainer, policy, expected_batches=count, fixed14=arm == "fixed"
    )


def _segment(trainer, sampler, arm, stop):
    start = trainer.global_step
    results = []
    with _trial(trainer, arm, stop - start) as counts:
        for step in range(start, stop):
            assert trainer.global_step == step
            order = torch.randperm(32, generator=sampler).tolist()
            batch = make_batch(trainer, WIDTHS[step], order=order)
            assert (
                batch.targets is not None and batch.targets.record_targets is not None
            )
            inputs = _snapshot(batch)
            state = _update(trainer, batch, step, MODES[arm][step])
            candidates = trainer._last_train_outputs.candidates
            assert (
                candidates.valid_mask.any() and candidates.candidate_states is not None
            )
            state.update(
                order=order,
                inputs=inputs,
                candidates=_snapshot(candidates),
                step=trainer.global_step,
                scales=_scales(trainer),
                accumulated=_bits(trainer._loss_accum),
                sampler=_bits(sampler.get_state()),
                groups=deepcopy(trainer.optimizer.state_dict()["param_groups"]),
            )
            results.append(state)
    if counts is not None:
        assert counts.attempted == counts.completed
        modes = MODES[arm][start:stop]
        assert counts.completed == Counter(modes)
        assert counts.fallbacks == (
            {"outside_limits": modes.count(25)} if 25 in modes else {}
        )
        assert counts.switches == sum(a != b for a, b in pairwise(modes))
    assert trainer.global_step == stop
    return results


def _run(path, arm, *, cut=None):
    trainer, sampler = _fresh(path)
    initial = _snapshot(trainer.model.state_dict())
    first = _segment(trainer, sampler, arm, cut or STEPS)
    if cut is not None:
        snapshot = path / "resume.pt"
        _save(snapshot, trainer, sampler)
        # Recreate the model, optimizer, scheduler and input generator from scratch.
        trainer, sampler = _fresh(path)
        _restore(snapshot, trainer, sampler)
        assert trainer.global_step == cut and _scales(trainer) == first[-1]["scales"]
        assert _snapshot(trainer.model.state_dict()) == tuple(
            (k.removeprefix("model/"), v)
            for k, v in first[-1].items()
            if k.startswith("model/")
        )
        first.extend(_segment(trainer, sampler, arm, STEPS))
    return initial, first


@pytest.fixture(autouse=True)
def record_patch():
    fast_records.apply()
    try:
        yield
    finally:
        fast_records.revert()


def test_resume_and_continuous_updates(tmp_path):
    initial, reference = _run(tmp_path, "full")
    assert reference[0]["scales"] != reference[STEPS // 2]["scales"]
    assert len(reference) == STEPS
    # The third batch switches from GC14 to GC25.
    for arm, cut in (
        ("full", None),
        ("fixed", None),
        ("auto", None),
        ("auto", 2),
        ("auto", 3),
    ):
        weights, actual = _run(tmp_path, arm, cut=cut)
        assert weights == initial
        for expected, observed in zip(reference, actual, strict=True):
            _assert_equal(expected, observed)


def test_resume_detects_corrupt_state_with_all_keys_present(tmp_path):
    trainer, sampler = _fresh(tmp_path)
    _segment(trainer, sampler, "auto", 2)
    path = tmp_path / "state.pt"
    _save(path, trainer, sampler)
    expected = _segment(trainer, sampler, "auto", 3)[0]
    data = torch.load(path, weights_only=True)
    for key in ("sampler", "torch"):
        changed = dict(data)
        changed[key] = torch.Generator().manual_seed(22).get_state()
        torch.save(changed, path)
        restored, generator = _fresh(tmp_path)
        _restore(path, restored, generator)
        actual = _segment(restored, generator, "auto", 3)[0]
        assert (expected["order"] != actual["order"]) == (key == "sampler")
        assert any(expected[k] != actual[k] for k in expected if k.startswith("grad/"))


def test_resume_requires_sampler_and_rng(tmp_path):
    trainer, sampler = _fresh(tmp_path)
    rng_path = tmp_path / "state.pt"
    _segment(trainer, sampler, "full", 1)
    _save(rng_path, trainer, sampler)
    data = torch.load(rng_path, weights_only=True)
    for key in ("sampler", "torch", "numpy", "python", "optimizer", "scheduler"):
        torch.save({k: v for k, v in data.items() if k != key}, rng_path)
        with pytest.raises(KeyError, match=key):
            _restore(rng_path, trainer, sampler)


def test_weights_only_reload_for_evaluation(tmp_path):
    trainer, sampler = _fresh(tmp_path)
    _segment(trainer, sampler, "auto", 3)
    model = trainer.model.eval()
    scales = _scales(trainer)
    batch = make_batch(trainer, 1)
    trainer._save_checkpoint("weights")
    trainer.load_checkpoint(str(tmp_path / "weights"))
    assert trainer.model is not model
    assert _snapshot(trainer.model.state_dict()) == _snapshot(model.state_dict())
    # Training progress scalars do not live in the upstream weight file.
    for key, value in scales.items():
        getattr(trainer.model.boundary_head, "set_" + key)(value)

    @torch.no_grad()
    def evaluate(extractor):
        trainer._setup_seed()
        output = extractor.eval()(batch)
        assert output.candidates.valid_mask.any()
        return (
            _bits(output.total_loss),
            _snapshot(output.losses),
            _snapshot(output.candidates),
        )

    assert evaluate(model) == evaluate(trainer.model)


def test_recovery_after_partial_backward(tmp_path):
    trainer, sampler = _fresh(tmp_path)
    _segment(trainer, sampler, "full", 1)
    path = tmp_path / "before.pt"
    _save(path, trainer, sampler)
    expected = _segment(trainer, sampler, "full", 2)

    def interrupt(grad):
        raise RuntimeError("interrupted gradient")

    _restore(path, trainer, sampler)
    layer = trainer.model.encoder.layers[12]
    with (
        layer.mlp.Wi.weight.register_hook(interrupt),
        pytest.raises(RuntimeError, match="interrupted gradient"),
    ):
        _segment(trainer, sampler, "auto", 2)
    assert any(p.grad is not None for p in trainer.model.parameters())
    assert all(layer.gradient_checkpointing for layer in trainer.model.encoder.layers)
    assert "_backward_one" not in vars(trainer)
    trainer.optimizer.zero_grad(set_to_none=True)
    _restore(path, trainer, sampler)
    actual = _segment(trainer, sampler, "auto", 2)
    _assert_equal(expected[0], actual[0])
