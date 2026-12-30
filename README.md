# FlashGLiNER

FlashGLiNER reduces repeated GPU-to-host reads in
[GLiNER2](https://github.com/fastino-ai/GLiNER2) boundary models during
relation extraction, Record extraction and Record training. Keep your
checkpoint, tokenizer, schema and attention backend.

[Documentation](https://tkhshtsh0917.github.io/FlashGLiNER/) ·
[Installation](https://tkhshtsh0917.github.io/FlashGLiNER/install.html) ·
[Release notes](https://github.com/tkhshtsh0917/FlashGLiNER/releases/tag/v0.1.0)

| Checkpoint | What FlashGLiNER can accelerate |
| --- | --- |
| Boundary with `per_query`, including the Japanese ModernBERT models | Relations, Record extraction and Record training when the corresponding heads are enabled |
| Boundary with `shared`, including Fastino `small-v1`, `base-v1`, `multi-v1` and `multi-Decide` | Relations only. GLiNER2 handles Records through its dense path. |
| Span, including Fastino `Decide` and `Decide-1B` | None. Use GLiNER2 directly. |

Entity-only requests do not use these optimizations. Keep the checkpoint's
candidate pool. Changing it can change predictions.

**Release candidate 0.2.0rc1.** To try [adaptive activation
checkpointing](docs/guides/checkpointing.md) with a 25-layer ModernBERT
encoder and GLiNER2 2.2.2, follow the [candidate setup](docs/install.md#release-candidate).
You opt in for one trainer and supply the batch limits. The stable v0.1.0
packages below cover Record training and extraction.

From an extracted source archive or checkout, install PyTorch first, then
run `python -m pip install ".[train]"`. Record training and inference support
GLiNER2 2.1.0, 2.2.0 and 2.2.2. Only the checkpointing trials require the
pinned stack, including GLiNER2 2.2.2 and PyTorch 2.14.1. The source archive
includes the tests. Use the matching checkout for the linked guides.

## Install v0.1.0

Use Python 3.11 or later and GLiNER2 **2.1.0, 2.2.0 or 2.2.2**. The examples
use Python 3.12. In a fresh environment, install [PyTorch for your device](https://pytorch.org/get-started/locally/)
first. FlashGLiNER already requests `gliner2[local]`.

**Using an existing environment or Colab?** Omit the example pin
`"gliner2==2.2.2"` if you already have a compatible version. Preview the
command with `--dry-run` and check for changes to GLiNER2, PyTorch and
Transformers before installing.

Choose one command to install the wheel from
[GitHub Releases](https://github.com/tkhshtsh0917/FlashGLiNER/releases/tag/v0.1.0).

```bash
# Inference
python -m pip install "https://github.com/tkhshtsh0917/FlashGLiNER/releases/download/v0.1.0/flashgliner-0.1.0-py3-none-any.whl" "gliner2==2.2.2"

# Inference and training
python -m pip install "flashgliner[train] @ https://github.com/tkhshtsh0917/FlashGLiNER/releases/download/v0.1.0/flashgliner-0.1.0-py3-none-any.whl" "gliner2==2.2.2"

# ModernBERT training with FlashAttention 2 via Hugging Face Kernels
python -m pip install "flashgliner[train,fa2] @ https://github.com/tkhshtsh0917/FlashGLiNER/releases/download/v0.1.0/flashgliner-0.1.0-py3-none-any.whl" "gliner2==2.2.2"
```

For DeBERTa inference, replace `train,fa2` in the last command with
`flashdeberta` (Linux with CUDA and Triton, unavailable on macOS) or
`disentangled-flash`. For training, keep `train` and replace only `fa2`.
Extras install dependencies. [Select the backend](docs/guides/compatibility.md)
when loading the model. Different backends or dependency versions can
change predictions. You can also [install from source](docs/install.md#from-the-source-directory).

The `fa2` extra supports precompiled Hub kernels. Before relying on cached
kernels offline, repeat a request in a fresh process with `HF_HUB_OFFLINE=1`
and verify the backend. We observed a fallback to eager attention even
with a cached binary. See [installation](docs/install.md) for details.

## Inference

This CPU example downloads a pinned Fastino checkpoint on first use.
The model uses a shared candidate pool, so we enable only the relation
adapter.

```python
import torch
from gliner2 import AutoExtractor
from huggingface_hub import snapshot_download
from flashgliner import inference_harness

folder = snapshot_download(
    "fastino/gliner2.5-base-v1",
    revision="07d99c0ba5d15cb3b24e0a236fa99bdd4ef87a5c",
    allow_patterns=["*.json", "encoder_config/config.json", "model.safetensors"],
)
model = AutoExtractor.from_pretrained(
    folder, map_location="cpu", attention_backend="standard"
).eval()
schema = model.create_schema()
schema.relations(["works_for"])

with torch.no_grad(), inference_harness(model, records=False) as session:
    result = session.model.extract(
        "Alice Brown works for North Pine in Boston.", schema
    )
    print(result)
    print(session.enabled, dict(session.fallbacks))
```

Expect `("relations",)` and an empty fallback counter. These describe
adapter installation and fallback events. Use a trace to verify which
paths a particular request ran.

For repeated requests, enter the context once on an idle, unwrapped
boundary extractor in evaluation mode. Finish all requests before exit.
By default the context batches compact relation metadata and caches Record
scores per sample on `per_query` models. Set `group_decode=True` to batch
field reads for nonexclusive Record groups. See the
[inference guide](docs/guides/inference.md) for comparison and cleanup.

## Record training

The patch accelerates boundary Record heads with `candidate_pool="per_query"`.
Shared-pool checkpoints such as Fastino `base-v1` use the upstream dense
path. Check that PyTorch exposes `torch.nonzero_static` before installation.

Use a dedicated process with your existing Trainer and datasets. Importing
FlashGLiNER leaves GLiNER2 unchanged. Apply the patch once, then remove
it even if training raises an exception.

```python
from flashgliner import fast_records

fast_records.apply()
try:
    trainer.train(train_data=train_data, eval_data=eval_data)
finally:
    fast_records.revert()
```

The patch changes Record methods across the process, including during
inference. Use one owner and one import path. Restart the runtime before
switching from a standalone notebook copy. The
[training guide](docs/guides/training.md) covers setup and removal.

## Development

The full source checkout includes the guides and development scripts.
The Python source distribution includes the package and CPU tests.

- Follow the [CPU test setup](docs/reference/verification.md#run-the-checks) to pin dependencies and hide CUDA devices before starting pytest.
- Run `mise run build` to build the source distribution and wheel and check their contents.
- Run `mise run docs` for a strict Zensical build or `mise run docs-serve` for a live preview.

See the [documentation](docs/index.md), [API reference](docs/reference/api.md)
and [changelog](CHANGELOG.md).

## License

[Apache 2.0](LICENSE). The Record patch, relation generator, group
decoder and checkpointing trial adapt GLiNER2 code. See the [upstream license](LICENSE-gliner2)
and [source notes](docs/reference/sources.md).
