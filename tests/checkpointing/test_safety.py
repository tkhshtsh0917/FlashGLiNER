"""Negative controls for one dedicated CPU trainer."""

from copy import copy
from functools import wraps

import gliner2
import pytest
import torch

from flashgliner import fast_records
from flashgliner.checkpointing import Policy, measure
from flashgliner.checkpointing.trainer import checkpoint_trial

from .test_training import make_batch, make_trainer


@pytest.fixture
def trainer(tmp_path):
    trainer = make_trainer(tmp_path)
    encoder = trainer.model.encoder
    fast_records.apply()
    try:
        yield trainer
    finally:
        fast_records.revert()
        assert "_flashgliner_checkpoint_trial" not in vars(encoder)
        assert "_flashgliner_checkpoint_trial" not in vars(trainer)
        assert "_backward_one" not in vars(trainer)
        assert "_record_failed_batch" not in vars(trainer)
        for layer in encoder.layers:
            assert not layer._forward_pre_hooks


def _backward(trainer, batch, step=0):
    return trainer._backward_one(batch, step, False, None)


def test_reentry_and_evaluation(trainer):
    small, medium = make_batch(trainer), make_batch(trainer, 1)
    policy = Policy(gc0=(measure(small),), gc14=(measure(medium),))
    layers = trainer.model.encoder.layers
    for step, (batch, mode) in enumerate(((small, 0), (medium, 14), (small, 0))):
        with checkpoint_trial(trainer, policy, expected_batches=1) as stats:
            _backward(trainer, batch, step)
            assert all(layer.gradient_checkpointing for layer in layers)
            trainer.model.zero_grad()
            trainer.model.eval()
            with torch.no_grad():
                trainer.model(batch)
            trainer.model.train()
            assert stats.completed == stats.attempted == {mode: 1}
            assert all(layer.gradient_checkpointing for layer in layers)
        assert "_backward_one" not in vars(trainer)


def test_reject_discontinuous_steps_and_allow_epoch_reset(trainer):
    batch = make_batch(trainer)
    with (
        pytest.raises(RuntimeError, match="Discontinuous"),
        checkpoint_trial(trainer, Policy(), expected_batches=2),
    ):
        _backward(trainer, batch)
        _backward(trainer, batch, 2)
    with checkpoint_trial(trainer, Policy(), expected_batches=2) as stats:
        _backward(trainer, batch, 3)
        trainer.epoch += 1
        _backward(trainer, batch)
    assert stats.fallbacks == {"unconfigured": 2}


def test_missing_batch_despite_matching_update_count(trainer):
    with (
        pytest.raises(RuntimeError, match="counts"),
        checkpoint_trial(trainer, Policy(), expected_batches=2) as stats,
    ):
        _backward(trainer, make_batch(trainer))
        trainer.global_step = 2
    assert stats.completed == {25: 1}


@pytest.mark.parametrize("attr", ["input_ids", "text_word_indices"])
def test_stale_mask(trainer, attr):
    batch = make_batch(trainer)
    policy = Policy(gc0=(measure(batch),))
    setattr(batch, attr, getattr(batch, attr)[:, :-1])
    assert policy.for_batch(batch).layers == 25
    assert policy.for_batch(batch).reason == "mismatched_inputs"


@pytest.mark.parametrize("attr", ["original_lengths", "text_word_counts"])
def test_wrong_counts_even_if_width_matches(trainer, attr):
    batch = make_batch(trainer)
    policy = Policy(gc0=(measure(batch),))
    getattr(batch, attr)[0] -= 1
    assert policy.for_batch(batch).layers == 25
    assert policy.for_batch(batch).reason == "mismatched_counts"


def test_second_owner_does_not_displace_first(trainer):
    other = copy(trainer)
    with checkpoint_trial(trainer, Policy(), expected_batches=1) as stats:
        for duplicate in (trainer, other):
            with (
                pytest.raises(RuntimeError, match="already active"),
                checkpoint_trial(duplicate, Policy(), expected_batches=1),
            ):
                pytest.fail("Allowed two owners")
        _backward(trainer, make_batch(trainer))
    assert stats.completed == {25: 1}
    assert "_flashgliner_checkpoint_trial" not in vars(other)


def test_keep_foreign_replacement(trainer):
    replacement = object()
    with (
        pytest.raises(RuntimeError, match="hooks changed"),
        checkpoint_trial(trainer, Policy(), expected_batches=1),
    ):
        trainer._backward_one = replacement
    assert trainer._backward_one is replacement
    del trainer._backward_one


def test_interrupted_installation(trainer, monkeypatch):
    cls = type(trainer)
    original = cls.__setattr__

    def interrupted(self, key, value):
        original(self, key, value)
        if key == "_backward_one":
            raise KeyboardInterrupt

    monkeypatch.setattr(cls, "__setattr__", interrupted)
    with (
        pytest.raises(KeyboardInterrupt),
        checkpoint_trial(trainer, Policy(), expected_batches=1),
    ):
        pytest.fail("Incomplete trial installed")


@pytest.mark.parametrize("failure", [KeyboardInterrupt, ValueError])
def test_interrupted_backward(trainer, failure):
    batch = make_batch(trainer)
    layers = trainer.model.encoder.layers
    policy = Policy(gc14=(measure(batch),))

    def fail(grad):
        assert sum(layer.gradient_checkpointing for layer in layers) == 14
        raise failure

    with (
        layers[12].mlp.Wi.weight.register_hook(fail),
        pytest.raises(failure),
        checkpoint_trial(trainer, policy, expected_batches=1) as stats,
    ):
        _backward(trainer, batch)
    assert stats.attempted == {14: 1} and not stats.completed
    assert all(layer.gradient_checkpointing for layer in layers)


def test_mid_replay_change_preserves_external_write(trainer):
    batch = make_batch(trainer)
    policy = Policy(gc14=(measure(batch),))
    layers = trainer.model.encoder.layers
    calls = 0

    def change_on_replay(layer, args):
        nonlocal calls
        calls += 1
        if calls == 2:
            layers[0].gradient_checkpointing = False

    with (
        layers[24].register_forward_pre_hook(change_on_replay),
        pytest.raises(RuntimeError, match="changed at layer 0"),
        checkpoint_trial(trainer, policy, expected_batches=1),
    ):
        _backward(trainer, batch)
    assert calls == 2 and not layers[0].gradient_checkpointing
    assert all(layer.gradient_checkpointing for layer in list(layers)[1:])


@pytest.mark.parametrize(
    "mode,message", [(25, "replay counts"), (0, "No encoder backward")]
)
def test_no_replay_when_flag_looks_right(trainer, mode, message):
    # Skip autograd replay by providing a disconnected loss after a real forward.
    def disconnected(module, args, result):
        return {"total_loss": torch.tensor(1.0, requires_grad=True)}

    batch = make_batch(trainer)
    policy = Policy(gc0=(measure(batch),)) if mode == 0 else Policy()
    with (
        trainer.model.register_forward_hook(disconnected),
        pytest.raises(RuntimeError, match=message),
        checkpoint_trial(trainer, policy, expected_batches=1),
    ):
        _backward(trainer, batch)


@pytest.mark.parametrize("warn_only", [False, True])
def test_strict_determinism_after_construction(trainer, warn_only):
    with (
        pytest.raises(RuntimeError, match="Deterministic"),
        checkpoint_trial(trainer, Policy(), expected_batches=1),
    ):
        torch.use_deterministic_algorithms(warn_only, warn_only=warn_only)
        _backward(trainer, make_batch(trainer))


@pytest.mark.parametrize(
    "option,value",
    [
        ("skip_step_errors", True),
        ("gradient_accumulation_steps", 2),
        ("debug_global_steps", [0]),
        ("num_workers", 1),
        ("use_lora", True),
        ("bf16", True),
        ("gradient_checkpointing", False),
    ],
)
def test_unsupported_config(trainer, option, value):
    setattr(trainer.config, option, value)
    with (
        pytest.raises(RuntimeError, match="configuration"),
        checkpoint_trial(trainer, Policy(), expected_batches=1),
    ):
        pytest.fail("Unsupported configuration accepted")


@pytest.mark.parametrize(
    "change",
    [
        "version",
        "trainer",
        "foreign",
        "fp32",
        "duplicate",
        "partial",
        "kwargs",
        "layer",
        "forward",
    ],
)
def test_refuse_modified_target(trainer, change, monkeypatch):
    layers = trainer.model.encoder.layers
    layer = layers[3]
    if change == "version":
        monkeypatch.setattr(gliner2, "__version__", "2.2.0")
    elif change == "trainer":
        trainer._backward_one = trainer._backward_one
    elif change == "foreign":
        trainer.model = torch.nn.Identity()
    elif change == "fp32":
        trainer.model.bfloat16()
    elif change == "duplicate":
        layers[7] = layer
    elif change == "partial":
        layer.gradient_checkpointing = False
    elif change == "kwargs":
        layer._gradient_checkpointing_func.keywords["use_reentrant"] = 0
    elif change == "layer":
        layer._gradient_checkpointing_func = lambda fn, *a: fn(*a)
    else:
        method = type(layer).forward
        monkeypatch.setattr(
            type(layer), "forward", wraps(method)(lambda *a, **kw: method(*a, **kw))
        )
    with (
        pytest.raises((TypeError, RuntimeError)),
        checkpoint_trial(trainer, Policy(), expected_batches=1),
    ):
        pytest.fail("Modified target accepted")
    if change == "trainer":
        assert trainer._backward_one == type(trainer)._backward_one.__get__(trainer)
        del trainer._backward_one


def test_cuda_entry_requires_explicit_mode_and_supported_stack(trainer):
    from flashgliner.checkpointing.trainer import cuda_checkpoint_trial

    with (
        pytest.raises(TypeError, match="explicitly"),
        cuda_checkpoint_trial(trainer, Policy(), expected_batches=1, verify=None),
    ):
        pass
    with (
        pytest.raises(RuntimeError, match="Unsupported"),
        cuda_checkpoint_trial(trainer, Policy(), expected_batches=1, verify=True),
    ):
        pass


def test_attention_metadata(trainer, monkeypatch):
    from flashgliner.checkpointing.trainer import _check_attention

    encoder = trainer.model.encoder
    with pytest.raises(RuntimeError, match="FlashAttention"):
        _check_attention(encoder, True)
    monkeypatch.setattr(encoder.config, "_attn_implementation", "flash_attention_2")
    with pytest.raises(RuntimeError, match="310M"):
        _check_attention(encoder, True)
    monkeypatch.setattr(encoder.config, "hidden_size", 768)
    for layer in encoder.layers:
        monkeypatch.setattr(layer.attn, "deterministic_flash_attn", True)
    _check_attention(encoder, True)
    monkeypatch.setattr(encoder.layers[24].attn, "deterministic_flash_attn", False)
    with pytest.raises(RuntimeError, match="layer 24"):
        _check_attention(encoder, True)


@pytest.mark.parametrize("fault", ["none", "nonfinite", "missing", "relaxed"])
def test_uninstrumented_path_on_cpu(trainer, fault):
    from contextlib import nullcontext

    from flashgliner.checkpointing.trainer import _trial

    from . import test_training as ref

    batches = [make_batch(trainer, i) for i in range(3)]
    policy = Policy(gc0=(measure(batches[0]),), gc14=(measure(batches[1]),))
    failure = {
        "none": nullcontext(),
        "nonfinite": pytest.raises(FloatingPointError, match="non-finite"),
        "missing": pytest.raises(RuntimeError, match="Missing delayed"),
        "relaxed": pytest.raises(RuntimeError, match="configuration"),
    }[fault]
    modes = []
    layers = trainer.model.encoder.layers

    original_hooks = dict(layers[0].mlp.Wi.weight._backward_hooks or {})

    def inspect(model, args):
        assert all(not layer._forward_pre_hooks for layer in layers)
        assert (layers[0].mlp.Wi.weight._backward_hooks or {}) == original_hooks
        modes.append(
            tuple(i for i, layer in enumerate(layers) if layer.gradient_checkpointing)
        )

    with (
        failure,
        trainer.model.register_forward_pre_hook(inspect),
        _trial(trainer, policy, 3, False, cuda=False, verify=False) as stats,
    ):
        for step, batch in enumerate(batches):
            _backward(trainer, batch, step)
            trainer.model.zero_grad()
            if step == 0 and fault == "nonfinite":
                trainer._skip_counter.add_(1)
        if fault == "missing":
            trainer._skip_counter = None
        if fault == "relaxed":
            trainer.config.strict_training = False
    assert modes == [ref.RECOMPUTED[i] for i in (0, 14, 25)]
    assert stats.completed == {0: 1, 14: 1, 25: 1}


def test_cuda_device_gate_rejects_cpu_and_multiple_gpus(monkeypatch):
    from flashgliner.checkpointing.trainer import _cuda_environment

    for count in (0, 2):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda n=count: n)
        with pytest.raises(RuntimeError, match="exactly one"):
            _cuda_environment()
