# Verify selective checkpointing

!!! warning "Development build only"
    Start with the [development checkout](../install.md#development-checkout).
    The trial requires GLiNER2 2.2.2 and PyTorch 2.14.1. No memory limits
    ship with the package. Qualification on the target 40 GB device is pending.
    Installing the package leaves training unchanged.

Activation checkpointing trades computation for memory. A checkpointed layer
discards intermediate activations and recomputes them during the backward pass.
Saving training state to disk is a separate operation.

If you already use full checkpointing on a 25-layer ModernBERT encoder,
you can test whether saving more activations for smaller batches saves time.
If your trainer already runs without checkpointing, selecting zero layers
cannot remove any more recomputation.

| Goal | First step |
| --- | --- |
| Check the selection logic without a model | [Try three synthetic batch shapes](#choose-a-mode) |
| Exercise a trainer without a GPU or model download | [Run the offline checks](#run-the-offline-checks) |
| Test your own local weights | [Create a fresh model and trainer](#choose-the-model-and-trainer) |
| Evaluate a CUDA configuration | [Prepare a CUDA trial](#prepare-a-cuda-trial) and [compare the runs](../reference/verification.md#evaluate-a-checkpointing-change) |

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
For details on each reason, see the [policy reference](../reference/api.md#inspect-a-batch).

To inspect a decision without moving a batch to a GPU, run this example
after the one above. Both masks have 32 rows.

```python
from types import SimpleNamespace

import torch
from flashgliner.checkpointing import measure

batch = SimpleNamespace(
    attention_mask=torch.ones((32, 13), dtype=torch.long),
    text_word_mask=torch.ones((32, 4), dtype=torch.bool),
)
assert measure(batch) == Limits(416, 416, 4, 128)
decision = policy.for_batch(batch)
assert (decision.layers, decision.reason) == (0, "qualified")
```

In training, keep the limits fixed and measure each collated batch again.
Random label augmentation can change the padded width even for identical rows.
Start with full checkpointing and test potential ranges on your own device
before using them. Include the largest inputs and transitions between modes.

## Choose the model and trainer

Both trials require the exact GLiNER2 `BoundaryExtractor` class with a
`per_query` head and a `ModernBertModel` encoder. The training-only
`BoundaryExtractorModel` shares the forward pass but lacks public extraction
methods such as `extract_entities()`. A loss-only evaluation can succeed
even if a later extraction metric would fail.

Use `AutoExtractor.from_config` for a new model or
`AutoExtractor.from_pretrained` for saved weights. Choose a compatible
boundary checkpoint. Changing a shared pool to `per_query` changes the
candidates the model scores. Check the type again after reloading weights.
If the model object changes, start a new trial.

!!! warning "Use one trainer per model instance"
    GLiNER2 2.2.2 attaches gradient hooks to the parameters when it builds
    a trainer. After a nonfinite loss, an earlier trainer's hook can zero
    gradients even when a new trainer reports a finite loss. The trial
    checks the upstream hooks on trainable parameters and rejects missing,
    duplicate or foreign finite-loss hooks. It leaves existing hooks in place.
    For another run, load the weights into a **fresh model**, then build its trainer.
    Clearing gradients or creating another trainer around the same model
    leaves the old hooks in place.

    Use the default `load_state_dict(..., assign=False)` to copy weights.
    If you need `assign=True`, load **before** constructing the trainer
    and optimizer. Replacing parameters can leave the optimizer attached
    to the old weights. The trial checks trainable parameter identities and
    order before and after backward. Keep the first layer's Wi trainable.

For one CPU update, start in the [offline environment](#run-the-offline-checks)
with a local 25-layer checkpoint directory `folder` and 32 compatible
examples in `train_data`. Keep CUDA hidden in the process that runs the
example. Supply any tokenizer or word splitter arguments your checkpoint
requires when loading it. This example discards the temporary training output.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from gliner2 import AutoExtractor, ExtractorConfig
from gliner2.training import GLiNER2Trainer, TrainingConfig

from flashgliner.checkpointing import Policy
from flashgliner.checkpointing.trainer import checkpoint_trial

folder = Path(folder)
model_config = ExtractorConfig.from_pretrained(str(folder / "config.json"))
model_config.attn_implementation = "sdpa"
model = AutoExtractor.from_pretrained(str(folder), config=model_config)
with TemporaryDirectory() as output:
    config = TrainingConfig(
        output_dir=output,
        batch_size=32,
        max_steps=1,
        num_workers=0,
        pin_memory=False,
        gradient_checkpointing=True,
        gradient_accumulation_steps=1,
        strict_training=True,
        skip_step_errors=False,
        ignore_nonfinite_losses=False,
        on_capacity_exceeded="raise",
        allow_invalid_samples=False,
        deterministic=True,
        fp16=False,
        bf16=False,
        fused_optimizer=False,
        eval_strategy="no",
    )
    trainer = GLiNER2Trainer(model.train(), config)
    with checkpoint_trial(trainer, Policy(), expected_batches=1) as counts:
        trainer.train(train_data=train_data)
    assert counts.completed == {25: 1}
    assert counts.fallbacks == {"unconfigured": 1}
    assert trainer.global_step == 1
```

The empty policy keeps all 25 layers checkpointed. Set
`gradient_checkpointing=True` before constructing the trainer.
For CUDA, follow the [FlashAttention 2 setup](compatibility.md#use-flashattention-2-with-modernbert)
and [CUDA trial settings](#prepare-a-cuda-trial) instead.

## Check what the trainer consumed

Use the number of training micro-batches the trainer will actually run as
`expected_batches`. For example, with 33 rows, a batch size of 32 and one
epoch, the GLiNER2 2.2.2 training loader drops the last row. Expect one
micro-batch. Account for any step limit, warmup inside the trial and
the starting position of a resumed run.

- Compare the sampler plan with the input and **target** order at model
  entry. GLiNER2 can shuffle a list in place. The trial isolates dictionary
  lists before dataset preparation. Give every comparison arm, including
  the upstream baseline, a fresh copy from the same untouched source.
  Record the original order before calling any trainer.
- Keep `on_capacity_exceeded="raise"`. A capacity overflow always stops
  the trial. Check both `trainer.config.max_len` and the model's `max_len`:
  the latter can apply when the first is unset. Actual cuts stop the trial
  unless you explicitly pass `allow_truncation=True`. A cut can turn a
  Record value beyond the retained text into an absent value.
- Start each independent `trainer.train()` run with no existing gradients.
  Loading weights into an existing model can leave gradients from a previous
  backward pass. When starting fresh, call `model.zero_grad(set_to_none=True)`
  after restoring weights. The trial rejects even zero-filled gradient
  buffers and leaves them intact. For manual backward probes, manage
  gradients yourself.
- After augmentation, a training batch must have at least one extraction
  query or classification group with choices and matching labels. A task
  name alone can survive removal of every choice. During supervised
  evaluation **each row** must meet this requirement. Otherwise an empty
  batch can lower the reported mean loss. A query with no positive
  mentions remains a valid negative example.
- When using GLiNER2 2.2.2's optional `train(row_order_attempt_id=...)`,
  pinning can drop the row metadata and stop the run after backward.
  Use `pin_memory=False` in all comparison arms for this check. To keep
  pinning enabled, independently check consumed inputs and targets without
  relying on that metadata. Ordinary training does not require an attempt ID.
  The trial makes a shallow copy of a supplied `ExtractorDataset` for each
  loader so enabling tracking cannot change the caller's row format.
- Check that the model returns a differentiable `total_loss`. If it is
  missing or detached, GLiNER2 can construct a zero loss that still touches
  parameters. The trial checks the original loss after backward and stops
  before the optimizer step in this case. Verification also checks whether
  the gradient reached the first layer's output and input projection weight.
  A connected loss may legitimately produce zero gradients. Compare gradients
  and updated weights against a deterministic baseline.

Read the [trial counters](../reference/api.md#run-a-trial) after the context
exits successfully. Even matching counts leave these checks to the caller.

### Preserve Record and relation targets

Use the `input` and `output` format for raw training records, including
JSONL. Put `record_metadata` inside `output`. With `validate_data=True`, GLiNER2
2.2.2 converts training records through `InputExample` and can lose
per-field constraints. Evaluation skips this validation. A non-anchor
field with `cardinality="optional_one"` can become a list field during
training even when the gold mention count stays the same.

The trial stops before training if that conversion changes the effective
`cardinality` or `exclusive` setting. Explicit defaults are fine. Compare
the compiled `record_specs` with your source in both training and evaluation.
Keep validation enabled unless you independently validate every input.
If you construct `InputExample` objects or datasets yourself, check the
original records **before conversion**. The trial cannot recover constraints
that were already lost.

Use either `head` and `tail` or a set of custom role names for each
relation. Mixing them can silently drop an endpoint during conversion.
The trial checks for mixed roles before serializing `InputExample` objects,
during raw validation and during supervised collation.

### Account for unaligned entities

Keep `allow_invalid_samples=False` by default. For example, a labeled
substring may occur in a sentence but fail to align with word boundaries.
If you accept a limited number of such misses during training, set
`allow_invalid_samples=True` on the training config and pass an explicit
`max_missing_entities` to either trial. The following CPU example assumes a
fresh trainer with that setting and a single 32-row update. The limit of
one is illustrative. Set zero to collect diagnostics and stop on the first
affected batch.

```python
from flashgliner.checkpointing import Policy
from flashgliner.checkpointing.trainer import checkpoint_trial

with checkpoint_trial(
    trainer, Policy(), expected_batches=1, max_missing_entities=1
) as counts:
    trainer.train(train_data=train_data)

print(counts.train_inputs)
print(counts.eval_inputs)
```

- The budget is cumulative across all training batches collated in the
  context, including warmup. A batch exceeding it stops before backward.
  Evaluation with targets always stops on a missing entity. Neither mode
  accepts dropped rows. The trial disables dummy fallback rows during
  supervised evaluation. Plain prediction is unchanged.
- The counter tracks unresolved entity positions in GLiNER2's CPU labels.
  One row can contribute multiple misses. Truncation can also cause a miss.
  These counts cannot tell you why a position failed, or recover labels
  removed by augmentation, filtering or earlier preprocessing.
- With `validate_data=True`, the trial checks raw training records before
  upstream validation. It stops if sanitization would discard rows or edit
  labels, even with a budget. This extra pass costs startup time and memory.
  Already constructed datasets bypass that check. Validate their source
  separately. Keep the same validation settings across arms.
- Use a dedicated processor and the standard trainer loader with zero
  workers. With a budget, collate each training batch inside the context
  immediately before use. A reused or prebuilt batch cannot establish
  how many rows were lost. Strict mode accepts prebuilt batches and reports
  them separately. Verify their preprocessing independently.
- Save the consumed budget alongside the last successful checkpoint.
  On resume, pass the remaining allowance. A new context starts at zero
  consumed and does not restore these counters from the trainer.
  If an error occurs, use the counters only to diagnose the failed run.

### Compare the same inputs across runs

| Trainer configuration | Trial option | What you can reuse |
| --- | --- | --- |
| `allow_invalid_samples=False` | Omit `max_missing_entities` | Raw inputs or independently checked, prebuilt training batches. The trial reports prebuilt batches separately. |
| `allow_invalid_samples=True` | Set `max_missing_entities` to zero or a positive integer | Raw inputs only. Collate each training batch inside the trial immediately before use, even with a zero limit. |

Start each comparison with the same raw rows, sampler order and random
state. Use the standard loader with zero workers. Verify that augmented
inputs and targets match across runs. Keep collation inside the timed
interval for every run when measuring trainer throughput. Report any
measurements that exclude collation separately.

## Handle out-of-memory errors

GLiNER2 2.2.2 can skip a batch after a CUDA out-of-memory error during
training, even with `strict_training=True` and `skip_step_errors=False`.
Its default failure handler can write the batch text and schema to
`failed_batches.jsonl`. A later batch can fill the missing update.

During a trial, FlashGLiNER temporarily replaces `_record_failed_batch`
on the trainer instance to re-raise the original error before that handler
writes samples or skips the batch. It rejects competing overrides.

| Where the override lives | How to proceed |
| --- | --- |
| Trainer instance | Create a dedicated trainer and skip the application code that installs the override. Assigning the original bound method back still leaves an instance override. |
| Trainer class | Start a clean process without the class patch. A new instance in the patched process inherits the same override. |

If the application manages its override with a context manager, exit that
context before starting a trial. Avoid deleting another component's override.
Keep application notifications outside the trial, as in the CUDA example
below. Let failures propagate. Avoid logging the batch or exception text.

!!! warning "Before resuming ordinary training"
    The trial removes its own handler on exit. It cannot reinstall an
    application guard that was absent at entry. Re-enable and check your
    application's stop-on-error guard before calling `train()` outside the
    trial, including after a restart. An outer exception handler alone
    cannot catch an error the upstream trainer has already handled.

Check the planned, attempted and completed micro-batches, the consumed
input order and the actual optimizer updates. A completed backward pass
can still be followed by an optimizer failure. An evaluation failure
can occur after weights have changed.

## Run the offline checks

Follow the [CPU setup](../install.md#development-checkout) in a development
checkout or extracted development sdist. After installing dependencies,
keep the following settings in the shell where you run the tests and examples.

```sh
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -m pytest -q -W error tests/checkpointing
```

The tests build a 25-layer ModernBERT model with hidden size 16, a local
tokenizer and a boundary head. The 12-update comparisons use the same Record
patch and batches with one Record example and 31 entity examples. No model download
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
a known training state before continuing. Create a fresh model and trainer
before restoring training state. The trial propagates batch failures and
never retries a batch.

To compare two trusted wheels from the checkout, run this command in the
same pinned CPU environment. Build in a clean checkout. The build replaces
same-named artifacts in `dist/`. Keep the two files in separate directories
and verify their paths and SHA-256 digests before comparing them. Replace the
paths below with the exact files. The script accepts identical inputs.

```sh
base=/path/to/baseline/flashgliner-0.1.0-py3-none-any.whl
trial=/path/to/candidate/flashgliner-0.2.0.dev1-py3-none-any.whl
shasum -a 256 "$base" "$trial"
python scripts/compare_wheels.py "$base" "$trial"
```

## Prepare a CUDA trial

Use the [CUDA development setup](../install.md#development-checkout)
with PyTorch 2.14.1+cu130, Transformers 5.22.1,
kernels 0.17.3 and one visible A100 SXM4. The target is the 40 GB device.
Measurements on an 80 GB card cannot qualify a 40 GB memory budget.
Use the 25-layer Japanese ModernBERT 310M encoder, FP32 parameters, BF16
autocast, FlashAttention 2 and a dedicated, uncompiled single-device trainer.
Keep the CPU masks, 32 rows, zero workers and one micro-batch per update.
Use strict training with no error skipping. Initialize all layers with
standard non-reentrant checkpointing. Leave LoRA, distributed training,
compilation and `debug_global_steps` disabled.

Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before CUDA initialization. For
verification set `deterministic=True` on the training config and
`deterministic_flash_attn=True` on every attention module. Check the global
PyTorch setting again after trainer construction. For normal timing start a
fresh process with both flags false.

The example assumes an initialized trainer, a training dataset `train_data`
and a known number of training micro-batches `planned`.
Start with an empty policy. Supply limits only after a separate capacity test.

```python
import logging

import torch

from flashgliner.checkpointing import Policy
from flashgliner.checkpointing.trainer import cuda_checkpoint_trial

try:
    with cuda_checkpoint_trial(
        trainer, Policy(), expected_batches=planned, verify=True
    ) as counts:
        trainer.train(train_data=train_data)
except torch.cuda.OutOfMemoryError:
    logging.error("Checkpoint trial stopped after a CUDA out-of-memory error")
    raise

print(counts.completed, counts.fallbacks, counts.switches)
```

Use `fixed14=True` only for a separately tested fixed control. It bypasses
the policy limits, even with an empty policy. Verification counts layer replays,
witnesses a gradient and reads the loss. Check actual FA2 calls, dtype and
determinism separately. A backend setting alone cannot prove execution.

Use `verify=False` only after verification. This omits the trial's layer
and gradient hooks and per-batch loss readback. It still checks trainer
settings, ownership of the upstream hooks and the loss tensor's
`requires_grad` flag. Those checks alone cannot prove that the loss
depends on the encoder. The upstream trainer maintains its own hooks and
device counters. Time the synchronized interval
inside the context. The final counter check can invalidate the entire run
on exit. Discard any failed run, including subsequent updates from that run.
Report optimizer updates separately from backward counts.
