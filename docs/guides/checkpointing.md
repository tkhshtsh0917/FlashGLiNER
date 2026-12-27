# Verify selective checkpointing

!!! warning "Development build only"
    The trial requires GLiNER2 2.2.2 and PyTorch 2.14.1. The CPU suite pins
    Transformers 5.20.2. The experimental CUDA path has no validated GPU
    limits or timing results. Installing the wheel leaves training unchanged.

Activation checkpointing trades computation for memory. A checkpointed layer
discards intermediate activations and recomputes them during the backward pass.
Saving training state to disk is a separate operation.

## Choose a mode

Read the CPU masks **after** augmentation and collation. A decision uses padded
token slots (rows times width), valid tokens, padded word width and valid
words, including any schema choices placed before the text. All four values
must fit **one** set of limits for a mode. Limits from different batches
cannot be combined axis by axis.

The following numbers are small synthetic test cases. They are unsuitable
for estimating hardware capacity.

```python
from flashgliner.checkpointing import Limits, Policy

small = Limits(slots=480, tokens=418, word_width=4, words=128)
medium = Limits(slots=512, tokens=450, word_width=5, words=160)
policy = Policy(gc0=(small,), gc14=(medium,))

assert policy.decide(small).layers == 0
assert policy.decide(medium).layers == 14
assert policy.decide(Limits(544, 482, 6, 192)).layers == 25
assert Policy().decide(small).reason == "unconfigured"
```

Use `policy.for_batch(batch)` for the current batch. The policy tries zero
layers first, then 14, and keeps all 25 otherwise. The default policy has
no qualified ranges. Missing masks, device tensors, rows other than 32 and
out-of-range shapes retain 25 layers with an explanation in `decision.reason`.
This decision cannot repair an invalid batch or guarantee that it fits.

## Run the offline checks

Use Python 3.11 or 3.12 in a dedicated CPU environment. From the checkout
or extracted development sdist, run

```sh
python -m pip install "gliner2[local,train]==2.2.2" torch==2.14.1 transformers==5.20.2 pytest==9.2.0
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 \
  TOKENIZERS_PARALLELISM=false PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python -m pytest -q -W error tests/checkpointing
```

The tests build a 25-layer ModernBERT model with hidden size 16, a local
tokenizer and a boundary head. Each comparison uses the same Record patch.
Each batch has one Record example and 31 entity examples. No model download
or external dataset is needed.

The trial in `flashgliner.checkpointing.trainer` requires an unmodified,
dedicated CPU trainer with deterministic FP32 SDPA, `per_query`, zero workers,
no gradient accumulation and non-reentrant checkpointing on all 25 layers.
It verifies layer calls inside each training micro-batch and restores the
flags before returning. It counts attempted and completed backward passes
separately from optimizer updates. The instrumentation affects timing.

| Mode | Layers recomputed | Expected layer entries |
| --- | --- | --- |
| Full | 25 | 50 |
| Fixed control | 14 | 39 |
| Adaptive | 0, 14 or 25 | 25, 39 or 50 |

## What a restart test covers

The 12-update test compares inputs, targets, proposals, losses, gradients,
weights, optimizer, scheduler and random state. It writes training state after
updates two and three, on either side of a change from 14 to 25 layers.
Each restart builds a new trainer and replays the remaining synthetic inputs.
The test saves its own sampler, progress and random states. The upstream
weight file alone does not restore this training run.

After an interrupted backward pass, the guard removes its hooks and restores
the flags it owns. Partial gradients may remain. Discard them and restore
a known training state before continuing. A replaced model requires a new
trial. The trial propagates out-of-memory errors and never retries a batch.

To compare two trusted wheels from the checkout, run this command in the
same pinned environment. Each subprocess imports code from just one wheel.

```sh
python scripts/compare_wheels.py /path/to/flashgliner-0.1.0-py3-none-any.whl dist/*.whl
```

## Prepare a CUDA trial

Use a separate environment with PyTorch 2.14.1+cu130, Transformers 5.22.1,
kernels 0.17.3 and one visible A100 SXM4. The target is the 40 GB device.
Measurements on an 80 GB card cannot qualify a 40 GB memory budget.
Use the 25-layer Japanese ModernBERT 310M encoder, FP32 parameters, BF16
autocast, FlashAttention 2 and a dedicated, uncompiled single-device trainer.
Keep the CPU masks, 32 rows, zero workers and one micro-batch per update.
Use strict training with no error skipping. Initialize all layers with
standard non-reentrant checkpointing.

Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before CUDA initialization. For
verification set `deterministic=True` on the training config and
`deterministic_flash_attn=True` on every attention module. Check the global
PyTorch setting again after trainer construction. For normal timing start a
fresh process with both flags false.

The example assumes an initialized trainer and a known number of micro-batches.
Start with an empty policy. Supply limits only after a separate capacity test.

```python
from flashgliner.checkpointing import Policy
from flashgliner.checkpointing.trainer import cuda_checkpoint_trial

with cuda_checkpoint_trial(
    trainer, Policy(), expected_batches=planned, verify=True
) as counts:
    trainer.train()
print(counts.completed, counts.fallbacks, counts.switches)
```

Use `fixed14=True` for the fixed control. Verification counts layer replays,
witnesses a gradient and reads the loss. Check actual FA2 calls, dtype and
determinism separately. A backend setting alone cannot prove execution.

Use `verify=False` only after verification. This omits the trial's layer
and gradient hooks and per-batch loss readback. The upstream trainer still
maintains its own hooks and device counters. Time the synchronized interval
inside the context. The final counter check can invalidate the entire run
on exit. Discard any failed run, including subsequent updates from that run.
Report optimizer updates separately from backward counts.
