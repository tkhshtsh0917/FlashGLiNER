"""Opt-in CPU verification and CUDA trials for GLiNER2 2.2.2."""

from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import partial, wraps
from importlib.metadata import version
from math import isfinite

import gliner2
import torch
import transformers
from gliner2.models.boundary import model as boundary
from gliner2.models.boundary.engine import BoundaryExtractor
from gliner2.training import trainer as upstream
from torch.utils.checkpoint import checkpoint
from transformers import modeling_layers
from transformers.models.modernbert import modeling_modernbert as modernbert
from transformers.models.modernbert.modeling_modernbert import (
    ModernBertEncoderLayer,
    ModernBertModel,
)

from flashgliner.fast_records import _is_upstream
from flashgliner.harness import _temporary_attribute

from ._auxiliary import AuxiliaryGuard
from ._inputs import InputAudit, InputCounts
from .policy import ROWS, Decision, Policy, measure

__all__ = ["checkpoint_trial", "cuda_checkpoint_trial"]

_GC14 = (0, 2, 4, 6, 8, 9, 11, 13, 15, 16, 18, 20, 22, 24)
_MODES = {0: (), 14: _GC14, 25: tuple(range(25))}
_OWNER = "_flashgliner_checkpoint_trial"
_SANITIZER = "ExtractorTrainer._install_finite_grad_hooks.<locals>.sanitize"
_TRAINER_METHODS = (
    "train",
    "_prepare_data",
    "_backward_one",
    "_optimizer_step",
    "_record_failed_batch",
    "_record_debug_batch",
    "_flush_delayed_counters",
)


@dataclass
class Counts:
    attempted: Counter[int] = field(default_factory=Counter)
    completed: Counter[int] = field(default_factory=Counter)
    fallbacks: Counter[str] = field(default_factory=Counter)
    switches: int = 0
    train_inputs: InputCounts = field(default_factory=InputCounts)
    eval_inputs: InputCounts = field(default_factory=InputCounts)


def _method_conflict(name: str, *, on_class: bool) -> RuntimeError:
    scope = "a class" if on_class else "an instance"
    message = f"Found {scope} override of GLiNER2Trainer.{name}."
    if name == "_record_failed_batch":
        remedy = (
            "Start a clean process without the class override."
            if on_class
            else "Use a dedicated trainer without this instance override."
        )
        message += (
            f" {remedy} The trial re-raises batch failures. Catch exceptions "
            "outside the trial and restore your guard before normal training resumes."
        )
    return RuntimeError(message)


def _check_methods():
    for name in _TRAINER_METHODS:
        method = vars(upstream.GLiNER2Trainer).get(name)
        if not _is_upstream(method, upstream, f"ExtractorTrainer.{name}"):
            raise _method_conflict(name, on_class=True)
    # In both pinned Transformers versions the model forward has exactly two wrappers.
    forward = ModernBertModel.forward
    for origin in ("transformers.utils.generic", "transformers.utils.output_capturing"):
        if getattr(forward, "__globals__", {}).get("__name__") != origin:
            raise RuntimeError("Custom ModernBERT forward")
        forward = getattr(forward, "__wrapped__", None)
    for method, module, name in (
        (forward, modernbert, "ModernBertModel.forward"),
        (ModernBertEncoderLayer.forward, modernbert, "ModernBertEncoderLayer.forward"),
        (
            ModernBertEncoderLayer.__call__,
            modeling_layers,
            "GradientCheckpointingLayer.__call__",
        ),
        (BoundaryExtractor.forward, boundary, "BoundaryExtractorModel.forward"),
    ):
        if not _is_upstream(method, module, name):
            raise RuntimeError(f"Custom model method: {name}")


def _cuda_environment():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one CUDA device")
    device = torch.device("cuda", torch.cuda.current_device())
    if (
        torch.__version__ != "2.14.1+cu130"
        or torch.version.cuda != "13.0"
        or version("kernels") != "0.17.3"
        or torch.cuda.get_device_capability(device) != (8, 0)
        or "A100-SXM4" not in torch.cuda.get_device_name(device)
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("Expected an A100 SXM4 with CUDA 13.0 and kernels 0.17.3")
    return device


def _check_attention(encoder, deterministic):
    backend = encoder.config._attn_implementation
    if backend not in ("flash_attention_2", "kernels-community/flash-attn2"):
        raise RuntimeError(f"Expected FlashAttention 2 for CUDA, got {backend!r}.")
    if encoder.config.hidden_size != 768 or encoder.config.num_hidden_layers != 25:
        raise RuntimeError("Expected the 310M ModernBERT configuration")
    for i, layer in enumerate(encoder.layers):
        if (
            type(layer.attn) is not modernbert.ModernBertAttention
            or layer.attn.layer_idx != i
            or layer.attn.config._attn_implementation != backend
            or layer.attn.deterministic_flash_attn is not deterministic
        ):
            raise RuntimeError(f"Unexpected FA2 settings at layer {i}")


def _positive_fp32(value):
    # Reject configuration values that underflow to zero in the optimizer.
    info = torch.finfo(torch.float32)
    return type(value) in (int, float) and info.tiny * info.eps <= value <= info.max


def _check_config(trainer, cuda):
    cfg = trainer.config
    if cfg.on_capacity_exceeded != "raise":
        raise RuntimeError(
            "Set on_capacity_exceeded='raise' to stop on target capacity overflow."
        )
    if not cfg.gradient_checkpointing:
        raise RuntimeError(
            "Set gradient_checkpointing=True in the trainer configuration "
            "before creating the trainer."
        )
    # Report all incompatible options together. Only include expected settings,
    # never the contents of a user configuration or its debug records.
    device = "cuda" if cuda else "cpu"
    conflicts = []
    if trainer.device.type != device or trainer.is_distributed:
        conflicts.append(f"one {device} device without distributed training")
    if cfg.fp16 or cfg.bf16 is not cuda:
        conflicts.append(f"fp16=False and bf16={cuda}")
    if cfg.batch_size != ROWS or cfg.gradient_accumulation_steps != 1:
        conflicts.append(f"batch_size={ROWS} and gradient_accumulation_steps=1")
    if cfg.num_workers != 0:
        conflicts.append("num_workers=0")
    if cfg.compile_model or cfg.use_lora:
        conflicts.append("compile_model=False and use_lora=False")
    if not _positive_fp32(cfg.adam_epsilon):
        conflicts.append("finite positive adam_epsilon")
    if not _positive_fp32(cfg.max_grad_norm):
        conflicts.append("finite positive max_grad_norm")
    if cfg.debug_global_steps:
        conflicts.append("empty debug_global_steps")
    if cfg.skip_step_errors or not cfg.strict_training or cfg.ignore_nonfinite_losses:
        conflicts.append(
            "strict_training=True, skip_step_errors=False and ignore_nonfinite_losses=False"
        )
    if type(cfg.deterministic) is not bool or (not cuda and not cfg.deterministic):
        conflicts.append("boolean deterministic" if cuda else "deterministic=True")
    if conflicts:
        raise RuntimeError(
            "Unsupported checkpoint trial configuration. Expected "
            + ", ".join(conflicts)
            + "."
        )
    model = trainer.model
    if type(model) is not BoundaryExtractor:
        raise TypeError(
            f"Expected the upstream BoundaryExtractor, got {type(model).__name__}. "
            "Build a boundary model with AutoExtractor.from_config or "
            "AutoExtractor.from_pretrained before creating the trainer."
        )
    pool = model.boundary_head.settings.candidate_pool
    if pool != "per_query":
        raise TypeError(
            f"Expected candidate_pool='per_query', got {pool!r}. "
            "Use a compatible checkpoint and keep its original pool."
        )
    encoder = model.encoder
    if type(encoder) is not ModernBertModel:
        raise TypeError(f"Expected ModernBertModel, got {type(encoder).__name__}.")
    if not cuda and encoder.config._attn_implementation != "sdpa":
        raise TypeError(
            "CPU trials require attn_implementation='sdpa', "
            f"got {encoder.config._attn_implementation!r}."
        )
    if encoder.gradient_checkpointing is not True:
        raise TypeError(
            "Enable non-reentrant gradient checkpointing on all 25 encoder "
            "layers before starting the trial."
        )


def _check_target(trainer, *, cuda=False, auxiliary=None):
    expected_transformers = "5.22.1" if cuda else "5.20.2"
    if (
        gliner2.__version__ != "2.2.2"
        or transformers.__version__ != expected_transformers
        or torch.__version__.split("+")[0] != "2.14.1"
    ):
        raise RuntimeError(
            "Unsupported library version for checkpoint trial. Expected "
            f"gliner2==2.2.2, torch==2.14.1 and transformers=={expected_transformers}."
        )
    if type(trainer) is not upstream.GLiNER2Trainer:
        raise TypeError("Expected an unmodified GLiNER2Trainer")
    _check_methods()
    _check_config(trainer, cuda)
    model = trainer.model
    device = _cuda_environment() if cuda else torch.device("cpu")
    if trainer.device.index not in (None, device.index) or any(
        p.device != device or p.dtype != torch.float32 for p in model.parameters()
    ):
        raise RuntimeError("Expected FP32 parameters on the active device")
    layers = tuple(model.encoder.layers)
    if (
        len(layers) != 25
        or len(set(layers)) != 25
        or any(type(layer) is not ModernBertEncoderLayer for layer in layers)
    ):
        raise TypeError("Expected 25 distinct ModernBERT layers")
    if auxiliary is None and _OWNER in vars(model.encoder):
        raise RuntimeError("Checkpoint trial already active")
    for module in (model, model.encoder, *layers):
        owned = (
            module is model
            and auxiliary is not None
            and vars(module).get("forward") is auxiliary.bindings[model, "forward"]
        )
        if (
            "forward" in vars(module) and not owned
        ) or module._compiled_call_impl is not None:
            raise RuntimeError("Custom or compiled model forward")
    if cuda:
        _check_attention(model.encoder, trainer.config.deterministic)
    return layers


def _check_finite_hooks(trainer, parameters):
    # GLiNER2 2.2.2 registers one closure on every trainable parameter.
    # A previous trainer's closure can still zero this trainer's gradients.
    error = (
        "Missing or conflicting GLiNER2 finite-loss hooks. Load a fresh model "
        "and construct exactly one trainer for it."
    )
    handles = getattr(trainer, "_finite_grad_hook_handles", None)
    if (
        not parameters
        or not isinstance(handles, list)
        or len(handles) != len(parameters)
    ):
        raise RuntimeError(error)
    sanitizer = None
    for parameter, handle in zip(parameters, handles, strict=True):
        hooks = parameter._backward_hooks
        key = getattr(handle, "id", None)
        if not hooks or key not in hooks:
            raise RuntimeError(error)
        if sanitizer is None:
            sanitizer = hooks[key]
            if (
                not _is_upstream(sanitizer, upstream, _SANITIZER)
                or sanitizer.__code__.co_freevars != ("self",)
                or sanitizer.__closure__[0].cell_contents is not trainer
            ):
                raise RuntimeError(error)
        if hooks[key] is not sanitizer:
            raise RuntimeError(error)
        # Other observers are allowed and must remain installed.
        if len(hooks) > 1 and any(
            i != key and _is_upstream(hook, upstream, _SANITIZER)
            for i, hook in hooks.items()
        ):
            raise RuntimeError(error)


def _check_flags(layers, fn, selected):
    if (
        type(fn) is not partial
        or fn.func is not checkpoint
        or fn.args
        or fn.keywords.keys() != {"use_reentrant"}
        or fn.keywords["use_reentrant"] is not False
    ):
        raise RuntimeError("Expected standard non-reentrant checkpointing")
    for i, layer in enumerate(layers):
        if (
            layer.gradient_checkpointing is not (i in selected)
            or getattr(layer, "_gradient_checkpointing_func", None) is not fn
        ):
            raise RuntimeError(f"Checkpoint configuration changed at layer {i}")


def _require_finite(tensors, description):
    # Reduce on device without a parameter-sized boolean mask. Transfer
    # a single verdict, even for a model with hundreds of parameters.
    bounds = []
    for tensor in tensors:
        if tensor is not None and tensor.numel():
            bounds.extend(torch.aminmax(tensor.detach()))
    if not bounds or not torch.isfinite(torch.stack(bounds)).all():
        raise RuntimeError(f"Nonfinite {description}")


@contextmanager
def _observe(layers, fn, selected, *, verify):
    # Pre-hooks also run on checkpoint replay, even when replay stops early.
    calls = Counter()
    reached_output = False
    reached_weight = False

    def witness_output(grad):
        nonlocal reached_output
        reached_output = True

    def witness_weight(grad):
        nonlocal reached_weight
        reached_weight = True

    def watch_output(layer, args, output):
        # The upstream zero-loss fallback touches weights directly. Require
        # a path through the original activation, even when no layers replay.
        if calls[0] == 1:
            if not output.requires_grad:
                raise RuntimeError("No encoder backward path through layer 0")
            stack.enter_context(output.register_hook(witness_output))

    def observe(i, layer, args):
        _check_flags(layers, fn, selected)
        if not layer.training:
            raise RuntimeError("Training mode changed during a batch")
        calls[i] += 1

    with ExitStack() as stack:
        for i, layer in enumerate(layers):
            if i not in selected:
                stack.enter_context(
                    _temporary_attribute(layer, "gradient_checkpointing", False)
                )
            if verify:
                stack.enter_context(
                    layer.register_forward_pre_hook(partial(observe, i))
                )
        _check_flags(layers, fn, selected)
        if verify:
            stack.enter_context(layers[0].register_forward_hook(watch_output))
            stack.enter_context(layers[0].mlp.Wi.weight.register_hook(witness_weight))
        yield
        _check_flags(layers, fn, selected)
        if verify and any(calls[i] != 1 + (i in selected) for i in range(25)):
            raise RuntimeError("Unexpected layer replay counts")
        if verify and not (reached_output and reached_weight):
            raise RuntimeError("No encoder backward pass")


class _TrialState:
    """Remember the first failure without keeping its traceback or tensors."""

    def __init__(self):
        self.failure = None

    def check(self):
        if self.failure is not None:
            raise RuntimeError(f"An earlier {self.failure} failed")

    @contextmanager
    def protect(self, source="trial check"):
        self.check()
        try:
            yield
            # A nested call may have caught another guard's exception.
            self.check()
        except BaseException:
            self.failure = self.failure or source
            raise


@contextmanager
def _claim(obj, owner):
    attrs = vars(obj)
    try:
        if attrs.setdefault(_OWNER, owner) is not owner:
            raise RuntimeError("Checkpoint trial already active")
        yield
    finally:
        if attrs.get(_OWNER) is owner:
            del attrs[_OWNER]


def checkpoint_trial(
    trainer,
    policy: Policy,
    *,
    expected_batches: int,
    fixed14=False,
    max_missing_entities: int | None = None,
    allow_truncation=False,
):
    """Check one dedicated CPU trainer, with optional fixed-14 comparison arm."""
    return _trial(
        trainer,
        policy,
        expected_batches,
        fixed14,
        cuda=False,
        verify=True,
        max_missing_entities=max_missing_entities,
        allow_truncation=allow_truncation,
    )


def cuda_checkpoint_trial(
    trainer,
    policy: Policy,
    *,
    expected_batches: int,
    verify: bool,
    fixed14=False,
    max_missing_entities: int | None = None,
    allow_truncation=False,
):
    """Run a dedicated, pinned BF16 trainer. Use verify=False for measurements.

    The caller sets deterministic mode on the trainer and every FA2 layer.
    Benchmark code must separately verify actual attention dispatch before timing.
    Leave this context outside the measured interval to drain delayed counters.
    """
    return _trial(
        trainer,
        policy,
        expected_batches,
        fixed14,
        cuda=True,
        verify=verify,
        max_missing_entities=max_missing_entities,
        allow_truncation=allow_truncation,
    )


@contextmanager
def _trial(
    trainer,
    policy,
    expected_batches,
    fixed14,
    *,
    cuda,
    verify,
    max_missing_entities=None,
    allow_truncation=False,
):
    if type(verify) is not bool:
        raise TypeError("Choose a verification or timing trial explicitly")
    if type(expected_batches) is not int or expected_batches <= 0:
        raise ValueError("Expected a positive number of micro-batches")
    if type(policy) is not Policy or type(fixed14) is not bool:
        raise TypeError("Invalid trial options")
    layers = _check_target(trainer, cuda=cuda)
    deterministic = trainer.config.deterministic
    if verify and not deterministic:
        raise RuntimeError("Verification requires deterministic algorithms")
    model, encoder = trainer.model, trainer.model.encoder
    parameters = tuple(p for p in model.parameters() if p.requires_grad)
    if not layers[0].mlp.Wi.weight.requires_grad:
        raise RuntimeError("The first encoder input projection must be trainable")
    fn = getattr(layers[0], "_gradient_checkpointing_func", None)
    _check_flags(layers, fn, _MODES[25])
    owner = object()
    counts = Counts()
    inputs = InputAudit(trainer, counts, max_missing_entities, allow_truncation)
    previous = None
    last_position = None
    original = trainer._backward_one
    update = trainer._optimizer_step
    state = _TrialState()
    train = trainer.train
    updating = False

    def abort(batch, *, data_loader_step, error):
        # Never mask the original exception, even after a failed backward.
        state.failure = state.failure or "trial check"
        raise error

    @state.protect()
    def block_debug(*args, **kwargs):
        # Upstream writes the batch before it calls _backward_one.
        raise RuntimeError("Debug batch recording is disabled during trials")

    @state.protect()
    def guarded_update():
        nonlocal updating
        if updating:
            raise RuntimeError("Optimizer update already in progress")
        inputs.check()
        auxiliary.check()
        if counts.attempted != counts.completed:
            raise RuntimeError("Cannot update during an incomplete backward")
        if not _positive_fp32(trainer.config.max_grad_norm):
            raise RuntimeError("Expected finite positive max_grad_norm")
        updating = True
        try:
            applied = update()
        finally:
            updating = False
        if applied is not True:
            raise RuntimeError("Optimizer update was skipped")
        norm = trainer._last_grad_norm
        if isinstance(norm, torch.Tensor) and norm.ndim == 0:
            ok = torch.isfinite(norm.detach())
        elif type(norm) in (int, float):
            ok = isfinite(norm)
        else:
            raise RuntimeError("Expected a scalar gradient norm")
        if verify:
            _require_finite(parameters, "parameter after optimizer step")
            if not ok:
                raise RuntimeError("Nonfinite gradient norm after optimizer step")
        else:
            auxiliary.defer(ok)
        return applied

    @state.protect()
    def check_evaluation(module, args, kwargs, output):
        batch = args[0] if args else kwargs.get("batch")
        if module.training or getattr(batch, "targets", None) is None:
            return
        loss = output.get("total_loss")
        if not isinstance(loss, torch.Tensor) or not torch.isfinite(loss).all():
            raise RuntimeError("Missing or nonfinite evaluation loss")

    def check_installed():
        state.check()
        if updating:
            raise RuntimeError("Optimizer update already in progress")
        if (
            trainer.model is not model
            or model.encoder is not encoder
            or tuple(encoder.layers) != layers
        ):
            raise RuntimeError("Model changed during trial")
        if (
            getattr(trainer, _OWNER, None) is not owner
            or getattr(encoder, _OWNER, None) is not owner
            or trainer.train is not run_train
            or "_flush_delayed_counters" in vars(trainer)
            or trainer._backward_one is not backward
            or trainer._record_failed_batch is not abort
            or trainer._record_debug_batch is not block_debug
            or trainer._optimizer_step is not guarded_update
        ):
            raise RuntimeError("Trial hooks changed")
        if trainer.config.deterministic is not deterministic or (
            torch.are_deterministic_algorithms_enabled() is not deterministic
            or torch.is_deterministic_algorithms_warn_only_enabled()
        ):
            raise RuntimeError("Deterministic algorithm settings changed")
        auxiliary.check()
        if verify:
            _check_target(trainer, cuda=cuda, auxiliary=auxiliary)
        else:
            _check_config(trainer, cuda)
            if cuda:
                _check_attention(encoder, deterministic)
        inputs.check()
        current = tuple(p for p in model.parameters() if p.requires_grad)
        if len(current) != len(parameters) or any(
            p is not initial for p, initial in zip(current, parameters, strict=True)
        ):
            raise RuntimeError("Trainable parameters changed during trial")
        _check_finite_hooks(trainer, current)
        _check_flags(layers, fn, _MODES[25])

    @wraps(train)
    @state.protect("training run")
    def run_train(*args, **kwargs):
        # Reject saved trial methods before upstream resets the optimizer.
        if (
            getattr(trainer, _OWNER, None) is not owner
            or trainer.train is not run_train
        ):
            raise RuntimeError("Expired checkpoint trial train method")
        return train(*args, **kwargs)

    @state.protect()
    def backward(batch, step, use_amp, amp_dtype, *, is_last_micro=True):
        nonlocal previous, last_position
        check_installed()
        if not model.training or not encoder.training or not is_last_micro:
            raise RuntimeError("Expected one complete training micro-batch")
        if not cuda and torch.is_autocast_enabled("cpu"):
            raise RuntimeError("Disable CPU autocast for the entire trial")
        if use_amp is not cuda or (cuda and amp_dtype is not torch.bfloat16):
            raise RuntimeError("Unexpected autocast mode")
        if (
            counts.attempted != counts.completed
            or counts.attempted.total() >= expected_batches
        ):
            raise RuntimeError("Unexpected or incomplete micro-batch")
        position = (trainer.epoch, step)
        if last_position is not None:
            epoch, index = last_position
            if position not in ((epoch, index + 1), (epoch + 1, 0)):
                raise RuntimeError("Discontinuous micro-batch sequence")
        last_position = position
        with state.protect("input check"):
            inputs.consume(batch)
        if fixed14:
            if measure(batch) is None:
                raise RuntimeError("Invalid fixed-14 comparison batch")
            decision = Decision(14, "fixed")
        else:
            decision = policy.for_batch(batch)
            if decision.reason not in ("qualified", "unconfigured", "outside_limits"):
                raise RuntimeError(f"Invalid checkpoint trial batch: {decision.reason}")
        mode = decision.layers
        counts.attempted[mode] += 1
        if mode == 25:
            counts.fallbacks[decision.reason] += 1
        if previous is not None and previous != mode:
            counts.switches += 1
        previous = mode
        with _observe(layers, fn, _MODES[mode], verify=verify):
            with auxiliary.trainer_forward(batch):
                loss = original(
                    batch, step, use_amp, amp_dtype, is_last_micro=is_last_micro
                )
            # The reported loss is detached by design. Inspect the original
            # output metadata before accepting a synthetic zero-loss backward.
            source_loss = trainer._last_train_outputs.get("total_loss")
            if (
                not isinstance(source_loss, torch.Tensor)
                or not source_loss.requires_grad
            ):
                raise RuntimeError("Expected a differentiable total_loss")
        check_installed()
        # Upstream clears its skip counter before raising at a logging boundary.
        # Retain the verdict even when the caller catches that error.
        if not verify:
            auxiliary.defer(trainer._loss_finite_flag)
        if verify and (not trainer._loss_finite_flag or not torch.isfinite(loss).all()):
            raise RuntimeError("Nonfinite loss")
        if verify:
            # The two layer-0 witnesses establish reachability only. Inspect
            # the actual accumulated gradients after every hook has run.
            _require_finite((p.grad for p in parameters), "parameter gradient")
        counts.completed[mode] += 1
        return loss

    with _claim(trainer, owner), _claim(encoder, owner), ExitStack() as stack:
        for name in _TRAINER_METHODS:
            if name in vars(trainer):
                raise _method_conflict(name, on_class=False)
        stack.enter_context(_temporary_attribute(trainer, "train", run_train))
        stack.enter_context(
            _temporary_attribute(trainer, "_record_failed_batch", abort)
        )
        stack.enter_context(_temporary_attribute(trainer, "_backward_one", backward))
        stack.enter_context(
            _temporary_attribute(trainer, "_record_debug_batch", block_debug)
        )
        auxiliary = AuxiliaryGuard(model, stack, state, verify=verify)
        stack.enter_context(
            _temporary_attribute(trainer, "_optimizer_step", guarded_update)
        )
        if verify:
            stack.enter_context(
                model.register_forward_hook(check_evaluation, with_kwargs=True)
            )
        inputs.install(stack, state)
        check_installed()
        yield counts
        if state.failure and not verify:
            # A caught logging failure may have reset the trainer's skip counter.
            # Report the deferred loss error before the generic failed-run error.
            auxiliary.finish()
        check_installed()
        if cuda or not verify:
            if counts.completed and trainer._skip_counter is None:
                raise RuntimeError("Missing delayed loss counter")
            trainer._flush_delayed_counters()
        auxiliary.finish()
        if (
            counts.attempted != counts.completed
            or counts.completed.total() != expected_batches
        ):
            raise RuntimeError("Micro-batch counts do not match the plan")
