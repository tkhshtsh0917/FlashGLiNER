# Changelog

## 0.5.0

- Check two CPU Record training updates against unmodified GLiNER2. The
  offline example verifies known positives, compares gradients and AdamW
  state, then repeats the check after removing the patch. Use the installed
  package or a standalone file. Find `examples/verify_record_training.py`
  in the source distribution and Git tag.
- Explain when preprocessing warnings make an inference comparison
  inconclusive. Test key order, fallback changes and diagnostic ordering.
- Check the locked dependency versions inside the isolated wheel test
  process. Keep the library modules, public API and requirements unchanged.

## 0.4.0

- Compare an inference request against GLiNER2 before timing. Find
  `examples/verify_inference.py` in the source distribution and Git tag.
  The guide includes CPU examples for Fastino and Japanese ModernBERT.
- Keep the inference guide's output checks active under `python -O`.
  Check diagnostics separately from the group decoding switch.
- Compare core test IDs across two CPU dependency stacks in CI.
  The experimental checkpointing trials keep their existing requirements.
- Keep the library modules, public API and dependency requirements unchanged.

## 0.3.0

- Pass an optional `InferenceDiagnostics` from `flashgliner.diagnostics` to
  `inference_harness`. Inspect compact relation pairs, Record score reuse
  and eligible groups after a successful serial session. The default
  feature switches and `InferenceSession` fields stay the same.
- Reject a saved trial `train` method after its context exits. Guarded CPU
  backward steps also reject an enclosing CPU autocast context.
- Preview checkpoint choices across a sequence of collated CPU batches
  using the existing policy API.
- Link the packaged README to the matching release's documentation.

## 0.2.0

### Experimental activation checkpointing

- Try per-batch activation checkpointing on a dedicated GLiNER2 2.2.2
  trainer with a 25-layer ModernBERT encoder and a `per_query` boundary
  model. Installing FlashGLiNER leaves training and inference unchanged.
- Supply limits for padded token slots, valid tokens, padded word width
  and valid words. The policy selects 0 or 14 layers to recompute when a
  batch fits. It keeps all 25 layers checkpointed when no limits match
  or none are configured. A fixed 14-layer control bypasses these limits.
- Verify a training run on CPU or use the separate CUDA trial. Check
  replay counts, losses, gradients and updated weights in verification
  mode. Discard the run and its checkpoints if a trial fails, including
  when the timing mode reports a nonfinite value on exit.
- Check for lost Record field constraints, ambiguous classification
  prompts and missing targets. Set an explicit budget for unaligned
  training entities when allowing invalid samples. Missing evaluation
  entities stop the trial.
- Propagate Record and relation errors. Reject nested model calls,
  incompatible trainer overrides and stale gradients at startup.

### Record training and testing

- Limit the Record index fallback to unsupported operations. An
  out-of-memory error now propagates without a second allocation attempt.
- Compare continuous and resumed updates on a small ModernBERT model.
  Run installed-wheel tests on Python 3.11 as well as 3.12 with
  GLiNER2 2.2.2 and check that all collected tests run.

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
