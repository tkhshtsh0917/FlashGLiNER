"""Strict loss handling for GLiNER2 2.2.2 per-query trials."""

from contextlib import contextmanager
from functools import partial

import torch
from gliner2.models.boundary import model as boundary
from gliner2.models.boundary import records
from gliner2.processing.targets import TargetCapacityError

from flashgliner import fast_records
from flashgliner.harness import _temporary_attribute


class _AuxiliaryError(Exception):
    """Carry the cause past the upstream per-loss exception handlers."""


def _groups(batch, targets):
    # An absent spec for a negative row is normal. Never silently orphan gold.
    specs = getattr(batch, "record_specs", None) or ()
    rows = targets.records
    for i in range(len(batch)):
        tasks = specs[i] if i < len(specs) else None
        gold = (rows[i] or ()) if i < len(rows) else ()
        if gold and (not tasks or any(r.task_index not in tasks for r in gold)):
            raise ValueError("Missing Record specification for a supervised task")
        if tasks:
            for task, spec in tasks.items():
                yield i, spec, [r for r in gold if r.task_index == task]


def _record_loss(model, batch, core, candidates, targets):
    # Adapted from GLiNER2 2.2.2 BoundaryExtractorModel._record_loss
    # (Apache-2.0). Keep reduction order but never skip a failed group.
    if model.boundary_settings.candidate_pool != "per_query":
        raise RuntimeError("Expected per_query Record aggregation")
    states = core["query_states"]
    objects = torch.zeros((), device=states.device)
    fields = torch.zeros((), device=states.device)
    n_objects = n_fields = 0
    for i, spec, gold in _groups(batch, targets):
        group = model.record_decoder.forward_group(spec, states[i], candidates, i)
        # Only now is the number of surviving latent hypotheses known.
        loss = records.compute_group_loss(group, gold)
        no = int(loss.get("object_count", 1))
        nf = int(loss.get("field_count", 1))
        objects = objects + loss["object_loss"] * no
        fields = fields + loss["field_loss"] * nf
        n_objects += no
        n_fields += nf
    obj = objects / max(n_objects, 1)
    field = fields / max(n_fields, 1)
    total = model.boundary_settings.record_loss_weight * (obj + field)
    return {"object": obj, "field": field, "total": total}


class _BoundaryTerms(torch.overrides.TorchFunctionMode):
    """Observe only this head's loss computation, without patching torch or GLiNER2."""

    def __init__(self):
        super().__init__()
        self.raw = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        # GLiNER2 2.2.2 sanitizes ten scalars *inside* _compute_losses.
        # A hook on the head alone can see only the sanitized components.
        if func is torch.nan_to_num:
            self.raw.append(args[0].detach())
        return func(*args, **(kwargs or {}))


class AuxiliaryGuard:
    """Scope replacements and the deferred finite flag to one model and trial."""

    def __init__(self, model, stack, state, *, verify):
        self.model = model
        self.decoder = getattr(model, "record_decoder", None)
        self.group = records.RecordHead.forward_group
        self.verify = verify
        self.state = state
        self._calling = False
        self._in_forward = False
        self._expected_batch = None
        self._seen_forward = False
        self._finite = None
        self.bindings = {}
        stack.callback(self.bindings.clear)
        if (
            self.group is not fast_records._forward_group
            and not fast_records._is_upstream(
                self.group, records, "RecordHead.forward_group"
            )
        ):
            raise RuntimeError("Custom Record forward_group")
        self.head = model.boundary_head
        if (
            type(self.head) is not boundary.BoundaryHead
            or "_compute_losses" in vars(self.head)
            or not fast_records._is_upstream(
                type(self.head)._compute_losses,
                boundary,
                "BoundaryHead._compute_losses",
            )
        ):
            raise RuntimeError("Custom boundary loss")
        compute = partial(self._boundary_losses, self.head._compute_losses)
        stack.enter_context(_temporary_attribute(self.head, "_compute_losses", compute))
        self.bindings[self.head, "_compute_losses"] = compute
        self.hook = stack.enter_context(
            self.head.register_forward_hook(self._head_output)
        )
        for name in (
            "_classification_loss",
            "_relation_loss",
            "_record_loss",
            "forward",
        ):
            if name in vars(model) or not fast_records._is_upstream(
                getattr(type(model), name), boundary, f"BoundaryExtractorModel.{name}"
            ):
                raise RuntimeError(f"Custom auxiliary loss or forward: {name}")
            run = getattr(model, name)
            if name == "_record_loss":
                run = partial(_record_loss, model)
            wrapper = partial(self._forward if name == "forward" else self._call, run)
            self.bindings[model, name] = wrapper
            stack.enter_context(_temporary_attribute(model, name, wrapper))
        # Module.__call__ runs pre-hooks before forward, even hooks installed
        # after this guard. Cover the entire call on this model only.
        if (
            "_call_impl" in vars(model)
            or type(model)._call_impl is not torch.nn.Module._call_impl
        ):
            raise RuntimeError("Custom model call implementation")
        invoke = partial(self._invoke, model._call_impl)
        self.bindings[model, "_call_impl"] = invoke
        stack.enter_context(_temporary_attribute(model, "_call_impl", invoke))
        self.check()

    def check(self):
        self.state.check()
        if any(getattr(obj, k) is not v for (obj, k), v in self.bindings.items()):
            raise RuntimeError("Auxiliary loss hooks changed")
        if (
            self.model.boundary_head is not self.head
            or self.head._forward_hooks.get(self.hook.id) != self._head_output
        ):
            raise RuntimeError("Boundary head or loss checks changed")
        if getattr(self.model, "record_decoder", None) is not self.decoder:
            raise RuntimeError("Record decoder changed")
        if self.model.enable_records and self.decoder is None:
            raise RuntimeError("Enabled Records require a Record decoder")
        if records.RecordHead.forward_group is not self.group or (
            self.decoder is not None
            and (
                type(self.decoder) is not records.RecordHead
                or "forward_group" in vars(self.decoder)
            )
        ):
            raise RuntimeError("Record group changed")

    def _preflight(self, batch, *, return_candidates):
        targets = getattr(batch, "targets", None)
        if targets is None:
            # Inference collation also replaces classification labels with zeros.
            raise ValueError("Training requires build_targets=True")
        # Check metadata only. Negative groups can also train the decoder.
        if not return_candidates and (
            (self.model.enable_relations and targets.edge_targets is not None)
            or (
                self.model.enable_records
                and targets.records is not None
                and any(batch.record_specs or ())
            )
        ):
            raise ValueError("Auxiliary training requires return_candidates=True")
        if not self.model.enable_records or targets.records is None:
            return
        cap = self.decoder.instance_embed.shape[0]
        for _, spec, gold in _groups(batch, targets):
            if spec.mode == "anchorless" and len(gold) > cap:
                raise TargetCapacityError(
                    f"Anchorless group has {len(gold)} gold instances, capacity {cap}"
                )

    @contextmanager
    def trainer_forward(self, batch):
        # Only the trainer's single forward can reuse its delayed finite flag.
        self._expected_batch = batch
        self._seen_forward = False
        try:
            yield
            if not self._seen_forward:
                raise RuntimeError("Missing trainer forward")
        finally:
            self._expected_batch = None
            self._seen_forward = False

    def _invoke(self, call, *args, **kwargs):
        with self.state.protect("model call"):
            if self._calling or self._in_forward:
                raise RuntimeError("Model forward already in progress")
            self._calling = True
            try:
                return call(*args, **kwargs)
            finally:
                self._calling = False

    def _forward(self, forward, batch, **kwargs):
        with self.state.protect("auxiliary loss call"):
            self.check()
            if self._in_forward:
                raise RuntimeError("Model forward already in progress")
            managed = self._expected_batch is not None
            if managed:
                if batch is not self._expected_batch or self._seen_forward:
                    raise RuntimeError(
                        "Unexpected model forward during trainer backward"
                    )
                self._seen_forward = True
            self._in_forward = True
            try:
                return self._run_forward(forward, batch, managed, kwargs)
            finally:
                self._in_forward = False

    def _run_forward(self, forward, batch, managed, kwargs):
        training = self.model.training
        if training:
            self._preflight(
                batch, return_candidates=kwargs.get("return_candidates", True)
            )
        try:
            output = forward(batch, **kwargs)
        except _AuxiliaryError as exc:
            error = exc.__cause__
        else:
            if training:
                loss = output.get("total_loss")
                if not isinstance(loss, torch.Tensor) or loss.ndim != 0:
                    raise RuntimeError("Expected a scalar training total_loss")
                if self.verify or not managed:
                    self._check_loss(loss, combined=True)
            return output
        raise error

    def defer(self, ok):
        # Include the trainer's own loss flag and clipping norm in the same
        # verdict. Later finite batches must never erase a previous failure.
        self._finite = ok if self._finite is None else self._finite & ok

    def _check_loss(self, terms, *, combined=False):
        ok = torch.isfinite(terms.detach()).all()
        if not self.verify:
            self.defer(ok)
        elif not ok:
            if combined:
                raise RuntimeError("Nonfinite loss after combining training terms")
            raise RuntimeError("Nonfinite loss before GLiNER2 sanitization")

    def _boundary_losses(self, compute, *args, **kwargs):
        if not self.verify and not self.model.training:
            return compute(*args, **kwargs)
        with _BoundaryTerms() as terms:
            result = compute(*args, **kwargs)
        if len(terms.raw) != 10 or any(t.ndim for t in terms.raw):
            raise RuntimeError("Unexpected boundary loss sanitization")
        self._check_loss(torch.stack(terms.raw))
        return result

    def _head_output(self, module, args, output):
        # The weighted sum can overflow even if every component is finite.
        if self.verify or self.model.training:
            if output.total_loss is not None:
                self._check_loss(output.total_loss)
            elif len(args) > 4 and args[4] is not None:
                raise RuntimeError("Missing supervised boundary loss")

    def _call(self, fn, *args, **kwargs):
        try:
            result = fn(*args, **kwargs)
            if result is not None and (self.verify or self.model.training):
                if isinstance(result, dict):
                    self._check_loss(torch.stack([v.detach() for v in result.values()]))
                else:
                    self._check_loss(result)
            return result
        except (RuntimeError, ValueError, IndexError) as error:
            raise _AuxiliaryError() from error

    def finish(self):
        # Only one device readback per timing trial, outside the measured loop.
        if self._finite is not None and not self._finite:
            raise RuntimeError("Nonfinite loss or gradient norm during timing")
