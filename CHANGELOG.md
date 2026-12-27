# Changelog

## Unreleased

- Added opt-in CPU verification and a separate CUDA trial for per-batch activation checkpointing in GLiNER2 2.2.2.
  The existing training and inference defaults are unchanged.
- Compare continuous and resumed updates on a small ModernBERT model.
- Test the installed wheel on Python 3.11 with GLiNER2 2.2.2 as well as Python 3.12.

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
