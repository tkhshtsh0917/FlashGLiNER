# Python API

## inference_harness

```text
inference_harness(model, *, relations=True, records=True, group_decode=False)
```

A context manager for one idle GLiNER2 boundary extractor in evaluation mode. All switches are independent and require booleans. Use the model's usual extraction methods within the context. The context does not apply or remove the process-wide Record patch.

| Argument | Behavior when enabled |
| --- | --- |
| `relations` | Transfer compact relation metadata together. Routed and noncompact generation stay upstream. |
| `records` | Cache candidate probabilities for a single sample's Record decode. A different candidate object bypasses the cache. |
| `group_decode` | Batch field reads for nonexclusive Record groups. |

Invalid input types or overrides on active paths raise `TypeError`. Training mode raises `ValueError`. An unsupported version or a second context on the same model raises `RuntimeError`.

## InferenceSession

| Attribute | Meaning |
| --- | --- |
| `model` | The extractor passed by the caller. |
| `version` | GLiNER2 version seen at installation. |
| `backend` | Value of `model.encoder.config._attn_implementation` at entry, or `None`. All three tested DeBERTa backends reported `eager`. Check the encoder class and use a CUDA profiler to confirm which kernel ran. |
| `requested` | Tuple of selected features. |
| `enabled` | Tuple of adapters installed on the model at context entry. A request can bypass them. Trace the adapter calls to confirm use on a given input. |
| `fallbacks` | Cumulative reason counts. Use `dict(session.fallbacks)` for a snapshot. |

### Fallbacks

Counts describe individual fallback events. Some occur at installation and some occur per call. A single request can increment several counters. An empty counter does not prove a speedup. For example, an entity-only request can bypass every installed adapter without triggering a fallback.

The final prediction count can also mislead. In our [eight-sentence test](verification.md#eight-sentence-request), two models evaluated 64 relation candidates each and returned zero relations.

| Reason | Explanation |
| --- | --- |
| `relations.disabled`, `records.disabled`, `group_decode.disabled` | The model has the corresponding head disabled. |
| `records.pool`, `group_decode.pool` | Record optimizations require per-query candidates. |
| `relations.routed`, `relations.noncompact` | The generator received routing information or a noncompact request. |
| `records.outside`, `records.other_candidates` | A score lookup has no active cache or uses other candidates. |
| `group_decode.exclusive`, `group_decode.training` | The original group decoder handles the group or the model has switched to training. |

## fast_records

`fast_records.apply()` installs a process-wide patch. `fast_records.revert()` restores the functions owned by that copy. Both return `None`. Nested ownership is unsupported. A different copy attempting to install, an unsupported version, a missing PyTorch operation or a conflicting replacement raises `RuntimeError`.

See [training](../guides/training.md) for the recommended lifetime and notebook setup.
