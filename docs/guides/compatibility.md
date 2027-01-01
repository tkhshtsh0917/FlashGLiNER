# Choose a model and attention backend

GLiNER2 loads the encoder and the extraction head saved with a checkpoint. FlashGLiNER keeps both. The **extraction head** and **candidate pool** determine which optimizations apply. The attention backend determines how the encoder runs.

## Check the model first

These are the saved settings in the [Fastino GLiNER2.5 collection](https://huggingface.co/collections/fastino/gliner25-models). Each model links to the configuration at the revision examined.

| Model | Encoder | Head and pool | FlashGLiNER features |
| --- | --- | --- | --- |
| [small-v1](https://huggingface.co/fastino/gliner2.5-small-v1/blob/b5d42bf7dc7d01c40304ae4ed43c2f13c325a75b/config.json) | DeBERTa-v3 xsmall | Boundary, shared | Relations |
| [base-v1](https://huggingface.co/fastino/gliner2.5-base-v1/blob/07d99c0ba5d15cb3b24e0a236fa99bdd4ef87a5c/config.json) | DeBERTa-v3 base | Boundary, shared | Relations |
| [multi-v1](https://huggingface.co/fastino/gliner2.5-multi-v1/blob/7b005274e82da37dcf1f5fd9d6a2ef413c6a004c/config.json) | mDeBERTa-v3 base | Boundary, shared | Relations |
| [multi-Decide](https://huggingface.co/fastino/GLiNER2.5-multi-Decide/blob/36e46e4c94b7307e8bd59b23b6dfa36519a23269/config.json) | mDeBERTa-v3 base | Boundary, shared | Relations |
| [Decide](https://huggingface.co/fastino/GLiNER2.5-Decide/blob/9d1bfb848cd16d93ee56ccbc59cd92bf0f284d90/config.json) | DeBERTa-v3 large | Span | Use GLiNER2 directly |
| [Decide-1B](https://huggingface.co/fastino/GLiNER2.5-Decide-1B/blob/da610f69e987dcba7f3df3085c1e47c3c8888d58/config.json) | ModernBERT family | Span | Use GLiNER2 directly |

- **Boundary, shared.** The upstream dense path handles Records in training and inference. The context can still batch relation metadata on compact calls. A request that only classifies text or extracts entities gets no benefit.
- **Boundary, per_query.** Models with the relevant heads enabled, including the [Japanese ModernBERT models](https://huggingface.co/collections/tkhshtsh0917/gliner25-japanese), can also use the [Record training patch](training.md) and both [Record inference options](inference.md).
- **Span.** Calling `inference_harness` raises `TypeError`. Use the original model directly.

For a measured example, see [A100 inference checks](../reference/verification.md#a100-inference-checks). The same checkpoint can return different predictions when you switch its attention backend.

[Compare one request](compare.md) on a shared or per-query checkpoint
to see which adapters did work and whether predictions matched.

Keep the checkpoint's candidate pool. Switching from `shared` to `per_query` changes which candidates the model scores.

## Run a relation request

Start on CPU with the standard backend and GLiNER2 2.2.2. The first load downloads public weights. Use `AutoExtractor` to select the saved head.

```python
import torch
from gliner2 import AutoExtractor
from huggingface_hub import snapshot_download
from flashgliner import inference_harness

model_id = "fastino/gliner2.5-base-v1"
revision = "07d99c0ba5d15cb3b24e0a236fa99bdd4ef87a5c"
folder = snapshot_download(
    model_id,
    revision=revision,
    allow_patterns=["*.json", "encoder_config/config.json", "model.safetensors"],
)
model = AutoExtractor.from_pretrained(folder, attention_backend="standard").eval()

text = "Alice Brown works for North Pine in Boston."
schema = model.create_schema()
schema.relations(["works_for"])

with torch.no_grad(), inference_harness(model) as session:
    result = session.model.extract(text, schema, include_confidence=True)
    print(result)
    print(session.enabled, dict(session.fallbacks))
```

For this checkpoint the default context enables `("relations",)`. The counter `records.pool` records a skipped installation even if the request contains no Records. Pass `records=False` for a relation-only context. The [fallback counters](../reference/api.md#fallbacks) describe FlashGLiNER features, not attention kernel selection.

## Select one DeBERTa backend on CUDA

All three supported GLiNER2 versions accept `attention_backend`. The following commands reproduce the GLiNER2 version in our A100 checks, [2.2.2](https://pypi.org/project/gliner2/2.2.2/). For an existing environment, [preview dependency changes](../install.md#choose-your-environment) first.

| Backend | Additional installation | Value for `attention_backend` |
| --- | --- | --- |
| [FlashDeBERTa](https://github.com/Knowledgator/FlashDeBERTa) | `python -m pip install ".[flashdeberta]" "gliner2==2.2.2"` | `"flashdeberta"` |
| [DisentangledFlash](https://github.com/delyan-boychev/disentangled-flash) | `python -m pip install ".[disentangled-flash]" "gliner2==2.2.2"` | `"disentangled_flash"` |

This example requires a CUDA device with BF16 support. Replace the loading step in the DeBERTa relation example. Choose the final device when loading. DisentangledFlash registers device-specific hooks and rejects a later device change.

```python
backend = "flashdeberta"  # or "disentangled_flash"
model = (
    AutoExtractor.from_pretrained(
        folder, map_location="cuda", attention_backend=backend
    )
    .eval()
    .bfloat16()
)

print(type(model.encoder).__name__)
print(type(model.encoder.encoder).__name__)
```

Build the schema again on the new model. Check the encoder class before measuring. If FlashDeBERTa is missing, GLiNER2 can load the standard encoder instead of `FlashDebertaV2Model` without a warning. DisentangledFlash replaces the inner encoder with `DebertaV2OptimizedEncoder` and may use PyTorch or Triton. The `session.backend` string is a Transformers setting. In our tests it read `eager` for all three DeBERTa backends. Use a CUDA profiler to verify actual execution.

FlashGLiNER never selects a backend automatically. For a [correctness comparison](../reference/verification.md), hold the backend and precision fixed. Changing either can change scores and predictions near the threshold.

## Use FlashAttention 2 with ModernBERT

Install the [`fa2` extra](../install.md#optional-attention-backends) on a compatible CUDA system. For a local **ModernBERT** checkpoint, set the attention implementation on the GLiNER2 configuration. The `folder` below must point to your ModernBERT checkpoint.

GLiNER2 2.2.2 loads the saved tokenizer and rejects `tokenizer=` in
`AutoExtractor.from_pretrained`. If you use a custom word splitter, pass it as
`word_splitter=` on every load and [verify the resulting word boundaries](checkpointing.md#what-a-restart-test-covers).

```python
from pathlib import Path
from gliner2 import AutoExtractor, ExtractorConfig

folder = Path("/path/to/modernbert-checkpoint")  # Replace with your local directory.
config = ExtractorConfig.from_pretrained(str(folder / "config.json"))
config.attn_implementation = "flash_attention_2"
model = AutoExtractor.from_pretrained(str(folder), config=config).to("cuda")
# For inference on a BF16-capable GPU, set model.eval().bfloat16().
print(model.encoder.config._attn_implementation)
```

GLiNER2 2.2.2 rejects `attn_implementation` as a direct loader keyword. For inference, use evaluation mode and FP16 or BF16 on supported hardware. For training, use your recipe's mixed precision settings.

When native `flash-attn` is unavailable, [Transformers](https://huggingface.co/docs/transformers/en/attention_interface#kernels) can load [kernels-community/flash-attn2](https://huggingface.co/kernels-community/flash-attn2). This was the reported backend on both Japanese models in our [A100 checks](../reference/verification.md#gpu-checks-for-the-extras). A native installation can take precedence. If the reported implementation is `eager` or `sdpa`, the requested FA2 path is inactive.

### Check offline execution

A matching prebuilt kernel must exist for your hardware and software. In the target environment, warm up the model online, preserve the Hub cache, then repeat in a **new process** with `HF_HUB_OFFLINE=1`. Verify the selected backend and compare outputs. A successful online run alone does not establish offline support.

On an A100, we verified this replay with PyTorch 2.16.0, Transformers 5.27.1, kernels 0.19.3 and huggingface-hub 2.8.0. With PyTorch 2.14.1, Transformers 5.22.1 and kernels 0.17.3, the offline 130M run fell back to eager attention despite a cached CUDA binary. The cached version reference was missing, and fetching that reference alone still left an incomplete snapshot. See [GPU checks for the extras](../reference/verification.md#gpu-checks-for-the-extras).

For reproducible runs, record the GPU, PyTorch and CUDA builds, Transformers, kernels, Hub client and model revision. Profile a real request before reporting speed. For CPU execution, use the original CPU configuration.
