"""Compare one repeatable GLiNER2 request with and without FlashGLiNER."""

import json

from flashgliner import inference_harness
from flashgliner.diagnostics import InferenceDiagnostics


def compare_request(model, request):
    """Run ten serial calls on one idle boundary extractor in eval mode.

    Pass a function that calls extract on its argument and returns the full
    prediction with spans and confidence scores. Keep the schema, input,
    precision and backend fixed. Let extraction errors propagate.
    """

    def read(extractor, stage):
        result = request(extractor)
        if not isinstance(result, (dict, list)):
            raise TypeError(f"Expected a prediction dictionary or list at {stage}")
        try:
            return json.dumps(result, ensure_ascii=False, allow_nan=False).encode()
        except ValueError as error:
            raise ValueError(f"Invalid prediction at {stage}") from error

    reference = read(model, "upstream call 1")
    if read(model, "upstream call 2") != reference:
        raise RuntimeError("Upstream results differ. Check reproducibility first.")

    reports = []
    for group in (False, True):
        baseline = None
        for trace in (False, True):
            stage = f"group_decode={group}, diagnostics={trace}"
            stats = InferenceDiagnostics() if trace else None
            with inference_harness(
                model, group_decode=group, diagnostics=stats
            ) as session:
                prediction = read(session.model, stage)
            if prediction != reference:
                raise ValueError(f"Prediction changed with {stage}")
            if read(model, f"removal after {stage}") != reference:
                raise ValueError(
                    f"Prediction changed after removing adapters for {stage}"
                )

            status = {
                "requested": session.requested,
                "enabled": session.enabled,
                "fallbacks": dict(session.fallbacks),
            }
            if stats is None:
                baseline = status
            else:
                if status != baseline:
                    raise ValueError(f"Diagnostics changed adapter status for {stage}")
                reports.append(
                    {"group_decode": group, **status, "counts": stats.snapshot()}
                )
    return reports
