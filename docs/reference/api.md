# Python API

| Task | Entry point | Lifetime |
| --- | --- | --- |
| Extract relations and Records | [`inference_harness`](#inference_harness) | One model, inside a context |
| Train with Records | [`fast_records`](#fast_records) | All Record heads in one process |
| Inspect a batch or test selective recomputation | [Checkpointing trial](#checkpointing-trial) | One decision or one dedicated trainer |

## inference_harness

```text
inference_harness(model, *, relations=True, records=True, group_decode=False, diagnostics=None)
```

A context manager for one idle GLiNER2 boundary extractor in evaluation mode. The three feature switches are independent and require booleans. Use the model's usual extraction methods within the context. The context does not apply or remove the process-wide Record patch.

| Argument | Behavior when enabled |
| --- | --- |
| `relations` | Transfer compact relation metadata together. Routed and noncompact generation stay upstream. |
| `records` | Cache candidate probabilities for a single sample's Record decode. A different candidate object bypasses the cache. |
| `group_decode` | Batch field reads for nonexclusive Record groups. |

Pass `diagnostics=None` (default) or a fresh [InferenceDiagnostics](#inferencediagnostics) object. Collecting counts leaves all feature settings unchanged.

Invalid input types or overrides on active paths raise `TypeError`. Training mode raises `ValueError`. An unsupported version or a second context on the same model raises `RuntimeError`.

## InferenceSession

| Attribute | Meaning |
| --- | --- |
| `model` | The extractor passed by the caller. |
| `version` | GLiNER2 version seen at installation. |
| `backend` | Value of `model.encoder.config._attn_implementation` at entry, or `None`. All three tested DeBERTa backends reported `eager`. Check the encoder class and use a CUDA profiler to confirm which kernel ran. |
| `requested` | Tuple of selected features. |
| `enabled` | Tuple of adapters installed on the model at context entry. A request can bypass them. Use diagnostic counters to confirm activity on a given input. |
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

## InferenceDiagnostics

Import `InferenceDiagnostics` from `flashgliner.diagnostics`. Dedicate
one instance to one serial harness session. `snapshot()` returns an
independent `dict[str, int]` of totals for all samples and requests.

| Key | What increments the count |
| --- | --- |
| `compact_calls` | Each successful return from compact relation generation, including an empty batch. |
| `compact_pairs` | Each candidate pair returned by those calls, before final predictions. |
| `cache_lookups` | Each Record score lookup in the current sample's cache for the same candidate object. |
| `cache_hits` | Each such lookup with an existing key, including a cached zero or `None`. |
| `eligible_groups` | Each group entering the nonexclusive decoder in evaluation mode, including empty groups. |
| `nonempty_groups` | Each eligible group with at least one instance, before thresholding. |

All keys start at zero. A zero can also mean the adapter was disabled or
the call went upstream. Check `session.enabled` and [fallbacks](#fallbacks).
For a worked example, [trace one request](../guides/inference.md#trace-one-request).

The collector retains only aggregate counts after successful exit. It
stores no inputs, model references or tensors. Calling `snapshot()` before
completion or after an escaping exception raises `RuntimeError`. Once
collection starts, reuse raises `RuntimeError` even if setup or extraction
fails. The collector cannot detect exceptions swallowed inside the context.
Concurrent requests within a diagnostic session are unsupported.

## fast_records

`fast_records.apply()` installs a process-wide patch. `fast_records.revert()` restores the functions owned by that copy. Both return `None`. Nested ownership is unsupported. A different copy attempting to install, an unsupported version, a missing PyTorch operation or a conflicting replacement raises `RuntimeError`.

See [training](../guides/training.md) for the recommended lifetime and notebook setup.
[Compare two updates](../guides/verify-records.md) to verify installation, execution and removal.

## Compatibility planning

For 1.0 we plan to preserve the documented inference context and session
attributes, the existing diagnostic counters and their units, and the
single-owner Record patch including standalone use. The comparison
scripts, their output, private GLiNER2 bindings and exact error messages
can change between releases. Checkpointing remains experimental.

## Checkpointing trial

!!! warning "Experimental API"
    FlashGLiNER 0.2.0 introduced `flashgliner.checkpointing`.
    Follow the [trial setup](../install.md#checkpointing-trials) for the
    required dependency versions. The experimental API may change.

| Import from | Entry points | Effect |
| --- | --- | --- |
| `flashgliner.checkpointing` | `Limits`, `Policy`, `Decision`, `measure` | Inspect CPU masks and select a layer count. No trainer changes. |
| `flashgliner.checkpointing.trainer` | `checkpoint_trial`, `cuda_checkpoint_trial` | Temporarily control a dedicated trainer. The CPU and CUDA requirements differ. |

The trial returns its counters through the context manager. Treat those
objects as reports. Their constructors and the internal training hooks
are implementation details.

### Inspect a batch

```python
from flashgliner.checkpointing import Decision, Limits, Policy, measure
```

| Call | Result |
| --- | --- |
| `Limits(slots, tokens, word_width, words)` | Four positive Python integers. Pass them in the order below or use keywords. |
| `measure(batch)` | A `Limits` instance or `None` if the input cannot qualify for less recomputation. |
| `Policy(gc0=(), gc14=())` | An immutable policy. Each argument is a tuple of `Limits`. Use a trailing comma for a one-element tuple. |
| `policy.decide(shape, *, rows=32)` | A `Decision` for a measured shape. Useful when testing boundaries. |
| `policy.for_batch(batch)` | A `Decision` for the current CPU batch, including a reason if the masks fail validation. |

Given a 32-row batch after collation, the four dimensions are

| Field | Source |
| --- | --- |
| `slots` | Number of elements in `attention_mask`, including padding |
| `tokens` | Sum of the binary token mask, including the schema |
| `word_width` | Second dimension of `text_word_mask` |
| `words` | Sum of the word mask, including any prepended choice words |

Use two-dimensional, right-padded CPU masks with `torch.long` tokens and
`torch.bool` words. When present, companion inputs must match the mask
shapes and per-row length lists must agree with the masks. The decision
checks shape and counts. It cannot validate the labels or estimate free memory.

`Decision.layers` is the number of layers to checkpoint. The encoder still
executes all 25 layers in the forward pass. A match requires all four values
to be at or below the limits of **one** entry. The policy checks `gc0` first,
then `gc14`. See the [worked example](../guides/checkpointing.md#choose-a-mode).

| `Decision.reason` | Interpretation |
| --- | --- |
| `qualified` | A range matched. Read `layers` to distinguish 0 from 14. |
| `unconfigured`, `outside_limits` | No ranges were supplied or none covered the batch. Keep 25. |
| `row_count`, `unknown_shape`, `invalid_shape` | The row count or shape cannot qualify. Keep 25. |
| `missing_mask`, `non_cpu_mask`, `invalid_mask`, `empty_mask`, `mask_dtype` | Check the location, dimensions and types of the collated masks. Keep 25. |
| `mismatched_inputs`, `mismatched_counts`, `invalid_counts`, `invalid_width`, `non_binary`, `invalid_padding` | Inspect the batch before training. The policy selects 25, but the model can still reject the input. |

### Run a trial

Import these context managers from `flashgliner.checkpointing.trainer`.
They require the [dedicated trainer setup](../guides/checkpointing.md#choose-the-model-and-trainer).

```text
checkpoint_trial(trainer, policy, *, expected_batches, fixed14=False,
                 max_missing_entities=None, allow_truncation=False)
cuda_checkpoint_trial(trainer, policy, *, expected_batches, verify, fixed14=False,
                      max_missing_entities=None, allow_truncation=False)
```

- `expected_batches` is a positive integer. Include every training micro-batch
  inside the context, including warmup. Exclude evaluation batches.
- `policy` must be a `Policy`. With `fixed14=False`, an empty policy retains
  full checkpointing. Each training batch gets a fresh decision.
- **`fixed14=True` bypasses all policy limits.** It forces the same 14 layers
  on every measurable batch and raises on an unmeasurable batch. Test this
  control separately for memory safety.
- CPU always verifies. On CUDA, pass a boolean `verify` explicitly. Use
  `True` for deterministic checks and `False` for [timing](../guides/checkpointing.md#prepare-a-cuda-trial).
  The flag controls checks. Configure determinism and FA2 separately.

Call `trainer.train(...)` through the trainer instance inside the context.
A reference saved before entry bypasses the trial's wrapper for that call.
Let errors propagate out of the context. See the
[guarded training path](../guides/checkpointing.md#use-the-guarded-training-path).

The standalone policy returns a conservative decision for malformed inputs.
In both trial modes the trainer rejects them before counting an attempt.
The trainer's backward path requires measurable 32-row training batches.
A direct model call does not enforce that size. During verification, the trial checks
the training loss, all non-None trainable gradients, the trainer's reported
gradient norm, the updated trainable weights and supervised evaluation loss.
These scans can synchronize the GPU. Timing mode omits the full gradient
and weight scans and skips evaluation loss checks. It still checks the
trainer's reported gradient norm and training loss flags at context exit.
Both modes require the original trainer update method and positive, finite
FP32 values for `max_grad_norm` and `adam_epsilon`.

All training batches require collated targets (`build_targets=True`),
including classification-only batches. Keep candidate generation enabled
for supervised Record and relation heads. During verification, `model(batch)` and
`model(batch=batch)` both check the combined loss on evaluation batches
with targets. Prediction without targets skips the combined loss check.

Both trials propagate Record and relation exceptions, including OOM and
`TargetCapacityError`, before the affected optimizer update. Capacity depends
on learned slots for anchorless groups and surviving candidates for latent
groups. A failure recorded by a guard invalidates the trial even if caught.
Verification rejects nonfinite classification, boundary, Record and
relation terms and the combined training loss before backward. This
includes boundary components that GLiNER2 would replace with zero.
Timing defers this check until context exit. Discard all updates and saved state
from a failed run. See [Record and relation checks](../guides/checkpointing.md#check-record-and-relation-losses).

Both contexts yield a `Counts` object. Read it after a successful exit.
Treat the counters as read-only.

Both require `on_capacity_exceeded="raise"`. Leave `max_missing_entities=None`
when `allow_invalid_samples=False`. With `True`, supply a nonnegative integer
limit per context for missing training entity positions. Supervised
evaluation collation inside the trial permits zero entity misses.
These counters cover the `entities` task only.
Separate [supervision checks](../guides/checkpointing.md#preserve-record-and-relation-targets)
apply to relation roles, classification names and unaligned structured values.
To accept intentional word truncation, set `allow_truncation=True`.
See [input checks and resumption](../guides/checkpointing.md#account-for-unaligned-entities).

Use one freshly constructed model per trainer. If the trial reports a
finite-loss hook conflict, reload the weights into a fresh model and build
a new trainer. Do not remove or replace existing gradient hooks to bypass
the check.

| Attribute | Meaning |
| --- | --- |
| `attempted` | Training micro-batches that reached mode selection, keyed by 0, 14 or 25 |
| `completed` | Backward calls that passed the immediate checks, keyed by selected mode. Timing does not count layer replays. |
| `fallbacks` | Only `unconfigured` and `outside_limits` for valid 25-layer decisions |
| `switches` | Changes between consecutive attempted modes. The first selection counts as zero changes. |
| `train_inputs`, `eval_inputs` | Separate input diagnostics. Counts reflect collation, including rejected batches. |

Each input report has the following fields. A failed or incomplete check
cannot establish that the source data was intact.

| Field | Unit |
| --- | --- |
| `invalid_rows`, `sanitized_rows` | Training records that validation would discard or change, respectively. Changes include loss of effective Record field constraints |
| `input_rows`, `dropped_rows` | Rows offered to the collator and rows it omitted |
| `truncated_rows` | Rows actually shortened by the effective word limit |
| `affected_rows`, `missing_entities` | Rows with unresolved entity positions and number of such positions, counted with an explicit budget |
| `incomplete_batches` | Collations that failed before the counts could be completed |
| `prebuilt_batches` | Training batches without a matching in-context collation |

Start a fresh `trainer.train()` run with all gradients set to `None`.
The trial checks supervision per training batch and per evaluation row
collated inside the context. For [manual evaluation](../guides/checkpointing.md#check-record-and-relation-losses),
call `ExtractorCollator` with the trainer's processor, `is_training=False`,
`architecture="boundary"` and `build_targets=True` inside the trial.
Match the trainer's limits and `dedupe_contained_entity_spans` setting.
Batches prepared outside the trial bypass input checks and do not
contribute to `eval_inputs`. Verification checks the combined loss when
the model is in evaluation mode and the batch has targets. Call
`model.eval()` before the forward pass and restore training mode before
the next training step.
An accepted row can still have a reversed relation or an unintended
all-zero classification target. Check the collated values against the source.
See [input constraints](../guides/checkpointing.md#preserve-record-and-relation-targets)
before converting raw records.

An invalid option type raises `TypeError`. An invalid batch budget raises
`ValueError`. Incompatible models can raise `TypeError`. Record capacity
overflows raise `TargetCapacityError`. Unsupported setups,
changed hooks, missing or detached training loss, incomplete runs and
failed checks can raise `RuntimeError`. GLiNER2 can raise `FloatingPointError`
when it reads delayed nonfinite loss counters, including at CUDA trial exit.
See [failure handling](../guides/checkpointing.md#handle-out-of-memory-errors)
before reusing a trainer.
