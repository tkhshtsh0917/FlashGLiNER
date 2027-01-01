"""Reversible inference features for a dedicated GLiNER2 extractor."""

from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from inspect import getattr_static
from threading import Lock
from typing import Any

from .diagnostics import InferenceDiagnostics

_OWNER = "_flashgliner_harness_owner"


@dataclass(frozen=True)
class InferenceSession:
    """Configuration at installation and cumulative fallback counts."""

    model: Any
    version: str
    backend: str | None
    requested: tuple[str, ...]
    enabled: tuple[str, ...]
    fallbacks: Counter[str]


@contextmanager
def _temporary_attribute(model, name, value):
    """Restore a plain instance attribute even if its setter was interrupted."""
    attrs = vars(model)
    missing = object()
    if getattr_static(model, name, missing) is missing:
        raise TypeError(f"Cannot replace delegated attribute {name}")
    original = attrs.get(name, missing)
    try:
        setattr(model, name, value)
        yield
    finally:
        # Restore only our own writes. An absent instance attribute must
        # resolve through the class again, including the original descriptor.
        if attrs.get(name) is value:
            if original is missing:
                del attrs[name]
            else:
                attrs[name] = original


def _validate_record_methods(model, *, records, group_decode):
    from gliner2.models.boundary import engine
    from gliner2.models.boundary import records as upstream_records

    from .fast_records import _is_upstream

    names = ["_decode_records"]
    if records:
        names.append("_candidate_span_probability")
    for name in names:
        fn = vars(type(model)).get(name)
        if name in vars(model) or not _is_upstream(
            fn, engine, f"BoundaryExtractor.{name}"
        ):
            raise TypeError(f"Expected the upstream Record method {name}")
    if group_decode and (
        engine.decode_group is not upstream_records.decode_group
        or not _is_upstream(engine.decode_group, upstream_records, "decode_group")
    ):
        raise TypeError("Expected the upstream decode_group")


@contextmanager
def inference_harness(
    model: Any,
    *,
    relations: bool = True,
    records: bool = True,
    group_decode: bool = False,
    diagnostics: InferenceDiagnostics | None = None,
) -> Iterator[InferenceSession]:
    """Install once on an idle eval-mode extractor, restoring it on exit.

    By default, transfer relation metadata in bulk and reuse Record scores
    within a sample. Enable group_decode to batch nonexclusive field reads.
    Use the original public extraction methods on session.model. The
    caller owns the model and the optional one-file training patch.
    Pass fresh diagnostics to count adapter work in a serial session.
    Do not install or remove adapters while requests are in flight.
    """
    from .fast_records import _require_supported_version

    version = _require_supported_version()
    if diagnostics is not None and type(diagnostics) is not InferenceDiagnostics:
        raise TypeError("Expected InferenceDiagnostics or None")
    if not all(isinstance(flag, bool) for flag in (relations, records, group_decode)):
        raise TypeError("Feature switches must be booleans")
    from gliner2.models.boundary.engine import BoundaryExtractor

    # A proxy may forward assignment to a different object's attribute table.
    if type(model) is not BoundaryExtractor or model._compiled_call_impl is not None:
        detail = (
            "an in-place compiled BoundaryExtractor"
            if type(model) is BoundaryExtractor
            else type(model).__name__
        )
        raise TypeError(
            f"Expected an unwrapped GLiNER2 boundary extractor, got {detail}"
        )
    if _OWNER in vars(model):
        raise RuntimeError("A harness is already active on this model")
    if model.training:
        raise ValueError("Call model.eval() before entering inference_harness")

    # Validate all active paths before installing even the first adapter.
    if relations and model.enable_relations:
        from .fast_relations import _validate_generator

        _validate_generator(model.relation_pair_generator)
    if (
        (records or group_decode)
        and model.enable_records
        and model.boundary_settings.candidate_pool == "per_query"
    ):
        _validate_record_methods(model, records=records, group_decode=group_decode)

    requested = tuple(
        name
        for name, flag in (
            ("relations", relations),
            ("records", records),
            ("group_decode", group_decode),
        )
        if flag
    )
    enabled = []
    fallbacks = Counter()
    lock = Lock()

    def fallback(reason):
        with lock:
            fallbacks[reason] += 1

    backend = getattr(
        getattr(getattr(model, "encoder", None), "config", None),
        "_attn_implementation",
        None,
    )
    owner = object()

    def release():
        if vars(model).get(_OWNER) is owner:
            del vars(model)[_OWNER]

    with ExitStack() as stack:
        counts = None
        if diagnostics is not None:
            counts = stack.enter_context(diagnostics._collect())
        stack.callback(release)
        if vars(model).setdefault(_OWNER, owner) is not owner:
            raise RuntimeError("A harness is already active on this model")
        if relations:
            if not model.enable_relations:
                fallback("relations.disabled")
            else:
                from .fast_relations import bulk_relations

                stack.enter_context(
                    bulk_relations(model, on_fallback=fallback, counts=counts)
                )
                enabled.append("relations")
        # bulk_groups needs the original _decode_records before the cache wraps it.
        for feature, active in (
            ("group_decode", group_decode),
            ("records", records),
        ):
            if not active:
                continue
            if not model.enable_records:
                fallback(feature + ".disabled")
            elif model.boundary_settings.candidate_pool != "per_query":
                fallback(feature + ".pool")
            else:
                if feature == "group_decode":
                    from .fast_decode import bulk_groups

                    stack.enter_context(
                        bulk_groups(model, on_fallback=fallback, counts=counts)
                    )
                else:
                    from .record_cache import cached_record_scores

                    stack.enter_context(
                        cached_record_scores(model, on_fallback=fallback, counts=counts)
                    )
                enabled.append(feature)
        yield InferenceSession(
            model,
            version,
            backend,
            requested,
            tuple(k for k in requested if k in enabled),
            fallbacks,
        )
