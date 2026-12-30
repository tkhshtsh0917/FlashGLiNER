# Changelog

## Unreleased

- Invalidate checkpointing trials when `trainer.train(...)` called through
  the trial wrapper fails, including during the final save. Reject nested
  `model(...)` calls from hooks and batch substitutions during trainer backward.
- Require built targets even for classification-only training. Check the
  combined training loss and block further guarded calls after an input,
  forward, backward or optimizer failure, even if the caller catches it.
- Propagate Record and relation errors during checkpointing trials.
  Check classification, boundary and auxiliary terms before GLiNER2
  replaces nonfinite values with zero. Verification stops before backward.
  Timing rejects the run on exit, including nonfinite gradient norms.
- Reject overridden optimizer steps and invalid FP32 clipping limits
  or Adam epsilon values during checkpointing trials.
- Restrict the Record index fallback to unsupported operations so that an
  out-of-memory error cannot trigger a second allocation attempt.
- Reject invalid trial batches, ambiguous classification task prefixes,
  inconsistent relation role sets and debug batch recording.
  Check gradients, updated weights and evaluation
  losses during verification. Verify that wheel tests run the full suite.

## 0.2.0rc1

- Added opt-in CPU verification and a separate CUDA trial for per-batch activation checkpointing in GLiNER2 2.2.2.
  Adaptive checkpointing selects 0, 14 or 25 layers from user-supplied
  batch limits. With no matching limits, all 25 layers are recomputed.
  The fixed 14-layer option is a benchmark control that bypasses these limits.
  Existing training and inference defaults are unchanged.
- Clarified checkpointing errors for incompatible models and conflicting
  failure handlers. Documented how to restore application safeguards after a trial.
- Added trial checks for stale gradient hooks, missing or detached losses
  and settings that can drop training targets. Verification now checks
  that gradients reach the first encoder layer's output.
- Added comparisons of continuous and resumed updates on a small ModernBERT model.
- Guarded trials against replaced parameters, empty task batches and
  silent label removal. Isolated input lists across runs and added an
  explicit budget for unaligned training entities when allowing invalid samples.
  Evaluation counts are separate and missing evaluation entities stop the trial.
- Added trial checks for lost Record field constraints, mixed relation roles,
  empty evaluation rows, classification batches without choices and existing
  gradients at training startup. Isolated dataset row tracking across runs.
- Extended installed-wheel checks to Python 3.11 with GLiNER2 2.2.2.
- Documented how to inspect batch limits, interpret trial counters and
  compare recomputation modes independently of the Record patch.

## 0.1.0 (2026-12-27)

- Added a process-wide Record training patch with explicit installation and removal.
- Added a model-scoped inference context for bulk relation metadata transfer
  and per-sample reuse of Record candidate probabilities.
- Added opt-in bulk reads for nonexclusive Record groups.
- Added checks for unsupported GLiNER2 versions, common method overrides
  and competing installations of the training patch.
- Added optional dependencies for FlashAttention 2 via Hugging Face Kernels,
  FlashDeBERTa and DisentangledFlash. Model loading stays under user control.
- Added synthetic CPU comparisons against GLiNER2 2.1.0, 2.2.0 and 2.2.2.
