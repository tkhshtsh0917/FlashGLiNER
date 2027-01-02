---
hide:
  - toc
---

<div class="intro" markdown>

# FlashGLiNER

Reduce repeated reads from the GPU when training with Records or extracting relations and structured fields with GLiNER2. Keep your existing model, schema and attention backend.

[Install FlashGLiNER](install.md){ .md-button }

[Release notes and downloads](https://github.com/tkhshtsh0917/FlashGLiNER/releases/tag/v0.4.0)

</div>

## Choose a starting point

| Your workload | Where to start | Scope |
| --- | --- | --- |
| Check a checkpoint or choose an encoder backend | [Models and attention](guides/compatibility.md) | Boundary and Span compatibility |
| Check output and choose settings to time | [Compare one request](guides/compare.md) | Two CPU examples using public checkpoints |
| Extract relations or structured fields | [Inference context](guides/inference.md) | One idle boundary extractor |
| Find out which adapters handled a request | [Trace one request](guides/inference.md#trace-one-request) | Optional counts for a serial session |
| Verify the Record patch before training | [Compare two updates](guides/verify-records.md) | Offline CPU check with the package or one file |
| Train on examples with Records | [Record patch](guides/training.md) | All Record heads in one process |
| Experiment with activation checkpointing | [Compare recomputation modes](guides/checkpointing.md) | [Trial setup](install.md#checkpointing-trials) for one 25-layer ModernBERT trainer |
| Check an existing integration | [Verification](reference/verification.md) | CPU regression tests and A100 inference checks |

If you only extract entities, the relation and Record optimizations have no work to do. Start with a small set of representative requests to check whether the paths run.

## A first call

If you already have a GLiNER2 boundary extractor, text and a schema, keep the extraction call inside a context. To start from a public checkpoint, [run a complete relation example](guides/compatibility.md#run-a-relation-request).

```python
from flashgliner import inference_harness

model.eval()
with inference_harness(model) as session:
    result = session.model.extract(text, schema)
    print(session.enabled, dict(session.fallbacks))
```

The context requests relation metadata transfer and Record score reuse. Record options require a per-query candidate pool. [Group decoding](guides/inference.md#group-decoding) is a separate option. Importing the package leaves GLiNER2 unchanged.

See the [Python API](reference/api.md) for defaults and the [change history](reference/sources.md) for scope.
