"""Negative controls for one dedicated CPU trainer."""

from contextlib import nullcontext
from copy import copy
from dataclasses import replace
from functools import wraps
from unittest.mock import patch

import gliner2
import pytest
import torch
from gliner2.models.boundary.model import BoundaryExtractorModel
from gliner2.training import GLiNER2Trainer

from flashgliner import checkpointing
from flashgliner.checkpointing import Policy, measure
from flashgliner.checkpointing import trainer as trial_api
from flashgliner.checkpointing.trainer import _trial, checkpoint_trial

from .test_training import make_batch, make_trainer


def test_checkpointing_exports():
    assert set(checkpointing.__all__) == {"Limits", "Decision", "Policy", "measure"}
    assert set(trial_api.__all__) == {"checkpoint_trial", "cuda_checkpoint_trial"}


def _backward(trainer, batch, step=0):
    return trainer._backward_one(batch, step, False, None)


def test_reject_reused_model_after_nonfinite_loss(trainer, tmp_path):
    def contaminate(model, args, result):
        return {"total_loss": result["total_loss"] * float("nan")}

    batch = make_batch(trainer)
    with (
        trainer.model.register_forward_hook(contaminate),
        pytest.raises(RuntimeError, match="Nonfinite loss"),
        checkpoint_trial(trainer, Policy(), expected_batches=1),
    ):
        _backward(trainer, batch)
    trainer.model.zero_grad()
    assert not trainer._loss_finite_flag
    other = GLiNER2Trainer(trainer.model, trainer.config)
    weight = trainer.model.encoder.layers[0].mlp.Wi.weight
    hooks = dict(weight._backward_hooks)
    assert len(hooks) == 2
    for owner in (trainer, other):
        with (
            pytest.raises(RuntimeError, match="fresh model"),
            checkpoint_trial(owner, Policy(), expected_batches=1),
        ):
            pytest.fail("Accepted two trainers on a single model")
        assert weight._backward_hooks == hooks
        assert "_backward_one" not in vars(owner)
        assert "_record_failed_batch" not in vars(owner)

    fresh = make_trainer(tmp_path / "fresh")
    fresh.model.load_state_dict(trainer.model.state_dict())
    with checkpoint_trial(fresh, Policy(), expected_batches=1):
        _backward(fresh, make_batch(fresh))
    assert fresh.model.encoder.layers[0].mlp.Wi.weight.grad.abs().max() > 0


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("fault", ["duplicate", "removed", "foreign"])
def test_changed_finite_hooks(trainer, verify, fault):
    batch = make_batch(trainer)
    with (
        pytest.raises(RuntimeError, match="finite-loss"),
        _trial(trainer, Policy(), 1, False, cuda=False, verify=verify) as stats,
    ):
        if fault == "duplicate":
            GLiNER2Trainer(trainer.model, trainer.config)
        elif fault == "removed":
            trainer._finite_grad_hook_handles[-1].remove()
        else:
            # The copied trainer has the handles, but the closure owns the original.
            other = copy(trainer)
            for handle in trainer._finite_grad_hook_handles:
                handle.remove()
            other._install_finite_grad_hooks()
            trainer._finite_grad_hook_handles = other._finite_grad_hook_handles
        _backward(trainer, batch)
    assert not stats.attempted


@pytest.mark.parametrize("mode", [0, 14, 25])
@pytest.mark.parametrize("fault", ["missing", "detached", "zero"])
def test_loss_connection(trainer, mode, fault):
    def replace_loss(model, args, result):
        loss = result["total_loss"]
        if fault == "missing":
            return {}
        if fault == "detached":
            return {"total_loss": loss.detach()}
        return {"total_loss": loss * 0}

    batch = make_batch(trainer)
    policy = Policy(gc0=(measure(batch),)) if mode == 0 else Policy()
    expected = (
        nullcontext()
        if fault == "zero"
        else pytest.raises(RuntimeError, match="total_loss")
    )
    with (
        trainer.model.register_forward_hook(replace_loss),
        expected,
        checkpoint_trial(
            trainer, policy, expected_batches=1, fixed14=mode == 14
        ) as stats,
    ):
        _backward(trainer, batch)
    assert stats.attempted == {mode: 1}
    assert stats.completed == ({mode: 1} if fault == "zero" else {})


def test_gc0_parameter_touch_does_not_prove_encoder_backward(trainer):
    def touch(model, args, result):
        return {"total_loss": model.encoder.layers[0].mlp.Wi.weight.sum() * 0}

    batch = make_batch(trainer)
    policy = Policy(gc0=(measure(batch),))
    with (
        trainer.model.register_forward_hook(touch),
        pytest.raises(RuntimeError, match="No encoder backward"),
        checkpoint_trial(trainer, policy, expected_batches=1) as stats,
    ):
        _backward(trainer, batch)
    assert stats.attempted == {0: 1} and not stats.completed


@pytest.mark.parametrize("interrupt", [False, True])
def test_activation_hook_cleanup_preserves_observers(trainer, interrupt):
    layer = trainer.model.encoder.layers[0]
    captured = []

    def capture(module, args, output):
        captured.append(output)

    def observer(gradient):
        if interrupt:
            raise KeyboardInterrupt

    batch = make_batch(trainer)
    policy = Policy(gc0=(measure(batch),))
    weight = layer.mlp.Wi.weight
    with layer.register_forward_hook(capture), weight.register_hook(observer):
        hooks = dict(weight._backward_hooks)
        with (
            pytest.raises(KeyboardInterrupt) if interrupt else nullcontext(),
            checkpoint_trial(trainer, policy, expected_batches=1),
        ):
            _backward(trainer, batch)
        assert list(layer._forward_hooks.values()) == [capture]
        assert weight._backward_hooks == hooks
        assert len(captured) == 1 and not captured[0]._backward_hooks


@pytest.mark.parametrize("verify", [True, False])
@pytest.mark.parametrize("when", ["before", "during"])
@pytest.mark.parametrize(
    "option,value",
    [
        ("on_capacity_exceeded", "skip_sample"),
        ("on_capacity_exceeded", "truncate_with_warning"),
        ("allow_invalid_samples", True),
    ],
)
def test_require_intact_targets(trainer, option, value, when, verify):
    if when == "before":
        setattr(trainer.config, option, value)
    with (
        pytest.raises(RuntimeError, match=option),
        _trial(trainer, Policy(), 1, False, cuda=False, verify=verify) as stats,
    ):
        if when == "before":
            pytest.fail("Trial accepted silent target changes")
        setattr(trainer.config, option, value)
        _backward(trainer, make_batch(trainer))
    if when == "during":
        assert not stats.attempted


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


@pytest.mark.parametrize(
    "name",
    [
        "train",
        "_backward_one",
        "_record_failed_batch",
        "_record_debug_batch",
        "_optimizer_step",
    ],
)
def test_keep_foreign_replacement(trainer, name):
    replacement = object()
    with (
        pytest.raises(RuntimeError, match="hooks changed"),
        checkpoint_trial(trainer, Policy(), expected_batches=1),
    ):
        setattr(trainer, name, replacement)
    assert vars(trainer)[name] is replacement
    delattr(trainer, name)


@pytest.mark.parametrize("override", ["class", "instance", "rebound"])
def test_failure_handler_conflict(trainer, override):
    def monitor(*args, **kwargs):
        pytest.fail("The trial called an existing monitor")

    target = type(trainer) if override == "class" else trainer
    handler = trainer._record_failed_batch if override == "rebound" else monitor
    with patch.object(target, "_record_failed_batch", handler):
        with (
            pytest.raises(RuntimeError, match="_record_failed_batch") as exc,
            checkpoint_trial(trainer, Policy(), expected_batches=1),
        ):
            pytest.fail("Conflicting monitor accepted")
        message = str(exc.value)
        if override == "class":
            assert "class" in message and "clean process" in message
        else:
            assert "instance" in message and "dedicated trainer" in message
        assert vars(target)["_record_failed_batch"] is handler
        assert "_backward_one" not in vars(trainer)
        assert "_flashgliner_checkpoint_trial" not in vars(trainer)
        assert "_flashgliner_checkpoint_trial" not in vars(trainer.model.encoder)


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
    ],
)
def test_unsupported_config(trainer, option, value):
    setattr(trainer.config, option, value)
    with (
        pytest.raises(RuntimeError, match=f"configuration.*{option}"),
        checkpoint_trial(trainer, Policy(), expected_batches=1),
    ):
        pytest.fail("Unsupported configuration accepted")


def test_report_multiple_conflicts_without_debug_values(trainer):
    trainer.config.num_workers = 2
    trainer.config.debug_global_steps = [911777]
    with pytest.raises(RuntimeError, match=r"num_workers=0.*debug_global_steps") as exc:
        with checkpoint_trial(trainer, Policy(), expected_batches=1):
            pytest.fail("Unsupported configuration accepted")
    assert "911777" not in str(exc.value)


def test_disabled_checkpointing_reports_trainer_option(trainer):
    trainer.config.gradient_checkpointing = False
    with (
        pytest.raises(RuntimeError, match="gradient_checkpointing=True"),
        checkpoint_trial(trainer, Policy(), expected_batches=1),
    ):
        pytest.fail("Disabled checkpointing accepted")


def test_training_only_model_reports_public_constructor(tmp_path):
    with patch.object(
        gliner2.AutoExtractor, "from_config", side_effect=BoundaryExtractorModel
    ):
        trainer = make_trainer(tmp_path)
    assert type(trainer.model) is BoundaryExtractorModel
    with (
        pytest.raises(
            TypeError, match=r"BoundaryExtractor.*got BoundaryExtractorModel"
        ) as exc,
        checkpoint_trial(trainer, Policy(), expected_batches=1),
    ):
        pytest.fail("Training-only model accepted")
    assert "AutoExtractor.from_config" in str(exc.value)
    assert "AutoExtractor.from_pretrained" in str(exc.value)
    assert "_backward_one" not in vars(trainer)
    assert "_record_failed_batch" not in vars(trainer)


@pytest.mark.parametrize(
    "change, message",
    [
        ("pool", "candidate_pool.*per_query.*shared"),
        ("encoder", "ModernBertModel.*Identity"),
        ("attention", "sdpa.*eager"),
        ("checkpointing", "gradient checkpointing"),
    ],
)
def test_model_requirement_errors(trainer, change, message):
    model = trainer.model
    if change == "pool":
        head = model.boundary_head
        head.settings = replace(head.settings, candidate_pool="shared")
    elif change == "encoder":
        model.encoder = torch.nn.Identity()
    elif change == "attention":
        model.encoder.config._attn_implementation = "eager"
    else:
        model.encoder.gradient_checkpointing_disable()
    with (
        pytest.raises(TypeError, match=message),
        checkpoint_trial(trainer, Policy(), expected_batches=1),
    ):
        pytest.fail("Unsupported model accepted")


@pytest.mark.parametrize(
    "change, message",
    [
        ("version", "Unsupported library version"),
        ("trainer", "instance override"),
        ("foreign", "upstream BoundaryExtractor"),
        ("fp32", "FP32 parameters"),
        ("duplicate", "25 distinct"),
        ("partial", "Checkpoint configuration changed"),
        ("kwargs", "non-reentrant"),
        ("layer", "Checkpoint configuration changed"),
        ("forward", "Custom model method"),
    ],
)
def test_refuse_modified_target(trainer, change, message, monkeypatch):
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
        pytest.raises((TypeError, RuntimeError), match=message),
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
    with pytest.raises(RuntimeError, match=r"FlashAttention 2.*sdpa"):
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
        assert all(
            not layer._forward_pre_hooks and not layer._forward_hooks
            for layer in layers
        )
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


@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize(
    "reason",
    ["non_cpu_mask", "mismatched_counts", "invalid_padding", "mismatched_inputs"],
)
def test_invalid_batch_never_counts_as_fallback(trainer, reason, fixed):
    batch = make_batch(trainer)
    if reason == "non_cpu_mask":
        batch.text_word_mask = batch.text_word_mask.to("meta")
    elif reason == "mismatched_counts":
        batch.original_lengths[0] -= 1
    elif reason == "invalid_padding":
        batch.attention_mask[0, 0] = 0
    else:
        batch.input_ids = batch.input_ids[:, :-1]
    assert Policy().for_batch(batch).reason == reason
    with (
        pytest.raises(RuntimeError, match="earlier trial check"),
        checkpoint_trial(trainer, Policy(), expected_batches=1, fixed14=fixed) as stats,
    ):
        with pytest.raises(RuntimeError, match="fixed-14" if fixed else reason):
            _backward(trainer, batch)
        assert not stats.attempted and not stats.completed and not stats.fallbacks
        with pytest.raises(RuntimeError, match="earlier trial check"):
            _backward(trainer, make_batch(trainer))


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_adam_epsilon(trainer, value):
    trainer.config.adam_epsilon = value
    with (
        pytest.raises(RuntimeError, match="adam_epsilon"),
        checkpoint_trial(trainer, Policy(), expected_batches=1),
    ):
        pytest.fail("Invalid epsilon accepted")
