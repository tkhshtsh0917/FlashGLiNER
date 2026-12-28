# Changelog

## Unreleased

- Added opt-in CPU verification and a separate CUDA trial for per-batch activation checkpointing in GLiNER2 2.2.2.
  The existing training and inference defaults are unchanged.
- Clarified checkpointing errors for incompatible models and conflicting
  failure handlers. Documented how to restore application safeguards after a trial.
- Added trial checks for stale gradient hooks, missing or detached losses
  and settings that can drop training targets. Verification now checks
  that gradients reach the first encoder layer's output.
- Added comparisons of continuous and resumed updates on a small ModernBERT model.
- Guarded trials against replaced parameters, empty task batches and
  silent label removal. Isolated input lists across runs and added an
  optional training budget for unaligned entities with separate evaluation counts.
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
