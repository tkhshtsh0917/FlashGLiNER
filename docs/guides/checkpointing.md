# Verify selective checkpointing

!!! warning "Experimental in 0.2.0"
    Follow the [trial setup](../install.md#checkpointing-trials) for
    GLiNER2 2.2.2 and PyTorch 2.14.1. Installing FlashGLiNER leaves training
    unchanged. Measure safe limits on your own hardware before enabling
    adaptive selection. The package ships without preset limits.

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
| Integrate a trial into an existing training loop | [Check the call path and training mode](#use-the-guarded-training-path) |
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
This conservative return value applies to the standalone policy. Inside a
trial, the trainer rejects invalid inputs before counting a backward attempt.
Use complete 32-row training batches and plan for any discarded tail. Calling
the model directly bypasses the trainer's batch-size check. The trial still
accepts measurable batches outside the limits and uses all 25 layers.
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

### Preview a sequence on CPU

Run this after the examples above. Count decisions for the whole sequence,
including batches that fall back to full checkpointing.

```python
from collections import Counter


def preview(batches, policy):
    return Counter((d.layers, d.reason) for d in map(policy.for_batch, batches))


batches = [
    SimpleNamespace(
        attention_mask=torch.ones((32, width), dtype=torch.long),
        text_word_mask=batch.text_word_mask,
    )
    for width in (13, 14, 15, 14, 13)
]
assert preview(batches, policy) == {
    (0, "qualified"): 2,
    (14, "qualified"): 2,
    (25, "outside_limits"): 1,
}
assert preview(batches, Policy()) == {(25, "unconfigured"): 5}
```

Use a **separate rehearsal** of your training loader. Iterating the live loader
consumes batches and may change random draws. Match the sampler, augmentation,
collation and seeds. Count training and evaluation separately. Treat the counts
as estimates if the order or augmentation can change.

`outside_limits` means a measurable batch missed both ranges. `unconfigured`
means there are no ranges. Investigate other reasons such as `row_count` before
interpreting the histogram. A mode count alone cannot establish memory safety,
speed or whether the trainer will accept the inputs.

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
example. GLiNER2 2.2.2 loads the saved tokenizer and rejects `tokenizer=`.
The example uses the default word splitter. If you trained with a custom
splitter, pass it as `word_splitter=` to `AutoExtractor.from_pretrained`
[every time you reload the model](#what-a-restart-test-covers).
This example discards the temporary training output.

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

## Use the guarded training path

**For a fresh run, call `trainer.train(...)` inside the trial.**
To continue an interrupted run, use a [manual update loop](#what-a-restart-test-covers)
that preserves the restored optimizer state.

**Catch exceptions outside the trial.**
The context temporarily replaces methods on that trainer instance. A bound
method or `functools.partial(trainer.train, ...)` saved before entry still
calls the original method. For example, a final save can fail after every
backward pass succeeded. If you catch that error inside a callback using
the saved method, the trial can exit normally. A `train` reference obtained
inside a trial expires on exit, even if you start another trial.

Keep CPU autocast off throughout a CPU trial. An enclosing
`torch.autocast("cpu")` can change precision even when the trainer disables
mixed precision. The guarded backward step rejects that context.

For the one-update CPU example above, you can put the trial in a helper
that receives a fresh trainer and 32 rows. If you use a callback, have it
look up `train` on that trainer and run it synchronously inside the context.

```python
from flashgliner.checkpointing import Policy
from flashgliner.checkpointing.trainer import checkpoint_trial


def run_one_update(trainer, rows):
    if len(rows) != 32:
        raise ValueError("Expected exactly 32 training rows")
    with checkpoint_trial(trainer, Policy(), expected_batches=1) as counts:
        trainer.train(train_data=rows)
    return counts
```

For a manual loop, call `trainer.model.train()` before training and again
after every evaluation. This sets training mode recursively. Leave all
layers in training mode through backward. Setting only the parent modules'
`training` attributes can leave individual layers in evaluation mode.

| What you need to know | How to check it |
| --- | --- |
| Which mode did the trial select? | Read `counts.completed` after successful exit. It counts completed backward passes by selected mode. |
| Did the layers actually replay? | Use CPU verification or CUDA with `verify=True`. Each selected layer must run twice and each other layer once. Across 25 layers, expect 25, 39 or 50 entries for modes 0, 14 or 25. |
| Did the optimizer update the expected weights? | Compare optimizer state and updated weights with a reference run. Count successful updates separately. |

CUDA timing with `verify=False` skips the per-layer hooks. A layer left
in evaluation mode can skip recomputation while the counters still show
the selected mode. Discard timings from a mixed-mode run.

## Check what the trainer consumed

Use the number of training micro-batches the trainer will actually run as
`expected_batches`. For example, with 33 rows, a batch size of 32 and one
epoch, the GLiNER2 2.2.2 training loader drops the last row. Expect one
micro-batch. Account for any step limit, warmup inside the trial and
the starting position of a resumed run.

- Pass lists, file paths or GLiNER2 datasets. Convert tuples and single-use
  iterators to lists before entry. The trial rejects iterators before reading
  any items, including for evaluation. Reject empty training lists in your
  application. GLiNER2 2.2.2 can fall back to the trainer's existing dataset
  when you pass `train_data=[]`.
- Compare the sampler plan with the input and **target** order at model
  entry. GLiNER2 can shuffle a list in place. The trial isolates dictionary
  lists before dataset preparation. Give every comparison arm, including
  the upstream baseline, a fresh copy from the same untouched source.
  Record the original order before calling any trainer.
- Keep `on_capacity_exceeded="raise"`. This protects the target builder. The
  Record decoder has a separate capacity limit. Check both `trainer.config.max_len` and the model's `max_len`:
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
  evaluation the trial checks **each row** at collation time inside the
  context. Empty batches can lower the reported mean loss. A query
  with no positive mentions remains a valid negative example.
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
- Use finite positive values within the FP32 range for `adam_epsilon` and
  `max_grad_norm`. GLiNER2 always clips gradients. A zero limit erases
  the gradient signal. Both trial modes require the original trainer
  `_optimizer_step` method and reject skipped updates.
  Verification checks every available trainable gradient
  before counting the backward pass. After the trainer's optimizer step,
  it checks the trainable weights and reported norm. A failure at that
  point can leave changed weights. Restore a known checkpoint before retrying.
  A missing or nonfinite supervised evaluation loss also stops verification.
  Check optimizer state, custom metrics and manual updates separately.
  A manual call to `_optimizer_step()` with all gradients set to `None`
  can advance the scheduler without updating any weights. Use the standard
  training loop for update accounting.
- Leave debug recording disabled. The trial blocks the trainer's debug
  writer even if a callback changes `debug_global_steps` after entry.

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

For raw JSON, explicitly set the Record mode and the natural anchor where
applicable. Without metadata, training validation can infer a Record spec
while evaluation produces none. The trial preserves this upstream behavior.
Check both paths before interpreting the comparison.

Use the same role names for every occurrence of a relation within a row.
Choose either `head` and `tail` or a consistent pair of custom names.
For example, if one `sells` pair uses `head` and `tail` and the next uses
`seller` and `product`, GLiNER2 can silently drop the second pair.

**Pass a dictionary as `output` for training and supervised evaluation.**
In GLiNER2 2.2.2, `Schema.relations()` creates empty `head` and `tail`
placeholders even if you pass endpoint values in its configuration.
Call `build()` on a fresh `Schema` for each row. If you reuse a builder,
deep-copy the result of `build()` before editing it. A shallow copy shares
the `relations` list, so edits to one row can change earlier rows.

Fill in the gold endpoints for each positive relation.
For example, the entry for “North sells tea” should be
`{"sells": {"head": "North", "tail": "tea"}}`. Empty endpoints can pass
the role check and produce no positive pairs.

The trial checks dictionaries during training validation and supervised
collation. An unbuilt `Schema` can bypass the role check in evaluation
or when training with `validate_data=False`, because GLiNER2 resolves the
builder after that check. For `InputExample` objects, the trial also checks
for reserved roles that serialization would drop.

**Keep role order consistent.** The check compares sets of role names.
With training validation enabled, GLiNER2 2.2.2 can normalize a raw
`tail`, `head` pair to `head`, `tail` during training and preserve the
original order during evaluation. Write `head` first and `tail` second.
For custom roles, keep the keys in the same order across examples.
Compare ordered endpoint coordinates in the collated targets with the
intended direction. Reversed pairs can have identical edge counts.

Choose distinct classification task names. GLiNER2 2.2.2 takes the first task
whose name is a prefix of the rendered prompt. A row listing `food` before
`food_origin` can assign the first task's labels to both. The trial rejects
this order during supervised collation, including when GLiNER2 resolves
a schema builder. Descriptions and examples can create a collision even
with the longer name first. For example, `"food "` (trailing space) matches
`"food [DESCRIPTION] ..."`. Evaluation checks the actual prompt. Training
checks possible first descriptions, examples and synthetic label prefixes
even if augmentation omits them on the current pass. It can conservatively
reject a name that extends one of those prefixes. A shared marker alone
does not cause a rejection when the following text differs. Remove trailing
spaces and choose names where neither is a prefix of the other.

Check classification values against the exact choice strings before
collation. With choices `["yes", "no"]`, an evaluation label of `"Yes"`
can produce `[0, 0]`, just like an intentionally empty list. The trial
can accept both. Compare the positive choices with the source annotation.

For untruncated rows, the trial compares sampled relation endpoints and
structured fields with their resolved positions during collation. An explicit
value such as `ort` inside the word `North` can have no token span and
stop the trial. Omitted optional fields and empty lists are allowed.
For a choice field shared across Records, an optional scalar `null` or
`""` may remain empty. If GLiNER2 resolves that absence to a span
(for example, `null` matching the choice `"None"`), the trial stops.
Use the literal string `"None"` only for an intended selection. Within a
row, avoid mixing `null` and `"None"` for the same choice field of the
same Record type. GLiNER2 can merge these records before building targets.
The trial rejects the ambiguity in either order when the field survives
augmentation.

**Remove missing entries from choice lists before collation.** The alignment
check skips ordinary text lists that mix empty and explicit values. In a
choice field, GLiNER2 converts each item to a selection string first.
Both `[null, "tea"]` and `["", "tea"]` can stop training or supervised
evaluation with `Unaligned explicit value in json_structures`. If `"None"`
is a choice, `[null, "tea"]` can silently select **both** `"None"` and
`"tea"`. Keep the literal label `"None"` only when intended.

Suppose the first Record declares `"type": {"value": "food", "choices": ["food", "tea"]}`.
The declaration takes a single choice. In a second Record sharing those
choices, use `"type": ["tea"]` if only tea was selected and the text
contains “tea”. Training validation checks plain list entries against
the input text, even for shared choices. A label absent from the text
can pass evaluation but stop training. For no selection in that second
Record, use `"type": []`. Putting `[]` inside the declaration as `value`
fails training validation.

An omitted key can still produce a positive target. In a GLiNER2 2.2.2
example with two Records sharing the choices `["food", "none"]`, omitting
`type` from the second Record selected `"none"` without an error. Supplying
`"type": []` kept that field empty in both training and evaluation.

The alignment check also skips tasks removed by augmentation, prebuilt
batches and intentionally truncated rows. The entity budget applies only
to `entities` and cannot waive Record or relation alignment failures.

Check the meaning of the resolved spans separately. A match in the
choice prefix can be valid for a selection field but incorrect for an
ordinary text value. Check that omitted fields stay empty, that each
relation has two intended endpoints and that self-pairs are allowed
if they are the only possible match. Avoid special tokens such as
`[SEP_TEXT]` in classification labels. Check that each task still has
one label per choice after tokenization. The trial does not rewrite targets.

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
  Supervised evaluation batches collated inside the trial stop on any
  missing entity. The guarded collators reject dropped rows and disable
  dummy fallback rows during supervised evaluation. Plain prediction
  is unchanged.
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

## Check Record and relation losses

GLiNER2 2.2.2 can drop an entire Record group or an auxiliary loss after
an exception. It can also replace a nonfinite term with zero. A finite
total loss and a matching update count can therefore hide lost supervision.

Both trial contexts guard the dedicated model's training forward pass,
including calls to `model(batch)`. A Record or relation
`OutOfMemoryError`, `TargetCapacityError`, `RuntimeError`, `ValueError` or
`IndexError` propagates before the affected update. Let the exception
leave the context. On the [guarded training path](#use-the-guarded-training-path),
a failed input check, model call, trainer backward, trainer optimizer
update or `trainer.train()` call invalidates the whole trial.
This includes errors after the last backward pass, such as a failed
checkpoint save. Even if you catch an error inside the block, further
guarded calls and normal exit from the trial will fail. Partial
gradients may remain. Discard the failed run and its saved state.
Calling the optimizer directly bypasses the trainer's update guard.

For manual training, always collate with `build_targets=True`, including
classification-only batches and queries with no matches. Inference
collation can replace classification labels with zeros and lose Record
and relation targets. The trial rejects training batches with no target
object. Keep `return_candidates=True` for active Record or relation tasks.
Classification-only and entity-only training do not require candidates.

For manual evaluation, collate the original rows **inside the trial**.
Set `architecture="boundary"` explicitly. The collator defaults to
`"span"`, which omits the boundary query layouts. Copy the trainer's
limits and entity deduplication setting. For example, if you keep both
`North` and `North sells` as mentions of the same type, the collator's
default can silently drop the shorter mention.

Here `pairs` contains the original `(text, schema)` pairs for one batch.
Run this example between training steps. It restores the model's previous
mode even if evaluation raises an exception. We checked this manual example
against the trainer's evaluation loop on CPU. The CUDA autocast branch
of this example remains unverified.

```python
import torch
from gliner2.training.trainer import ExtractorCollator

config = trainer.config
model = trainer.model
collate_eval = ExtractorCollator(
    trainer.processor,
    is_training=False,
    architecture="boundary",
    build_targets=True,
    max_len=config.max_len or model.config.max_len,
    max_gold_per_query=model.config.boundary_head.get("max_gold_per_query", 32),
    on_capacity_exceeded=config.on_capacity_exceeded,
    allow_invalid_samples=config.allow_invalid_samples,
    dedupe_contained_entity_spans=config.dedupe_contained_entity_spans,
)
was_training = model.training
model.eval()
try:
    batch = collate_eval(pairs)
    with (
        torch.no_grad(),
        torch.autocast(
            device_type=trainer.device.type, dtype=torch.bfloat16, enabled=config.bf16
        ),
    ):
        loss = model(batch=batch).total_loss
finally:
    model.train(was_training)
```

Call the model through `model(batch=batch)` so PyTorch runs the hooks.
With verification enabled, the combined evaluation loss check requires
both evaluation mode and `batch.targets`. Calling `torch.no_grad()` alone
leaves the model's training mode unchanged. For prediction without targets,
GLiNER2 can still compute classification loss against all-zero labels.
Exclude that value from supervised metrics.

Passing a batch prepared outside the trial directly to the model bypasses
the per-row supervision and missing-entity checks. In that case
`eval_inputs` has no record of those rows. Zero reported misses alone
cannot establish coverage. Compare `eval_inputs.input_rows` with the
number of rows you expected to collate.

Use read-only observers. A hook must not call the same model again, even
with the same batch or under `torch.no_grad()`. The trial rejects nested
`model(...)` calls. Calling `model.forward(...)` directly from a hook
can bypass this protection and run the encoder again. A trainer backward
pass must use its original batch exactly once. Hooks that alter outputs
or gradients can invalidate a comparison.

For an anchorless group, compare the number of gold instances with the
decoder's learned instance slots (`record_instance_queries`). A latent group
needs enough surviving candidates to cover its gold instances. That count
is available only after decoding. Both overflows raise `TargetCapacityError`.
The anchorless limit does not apply to natural groups. A group with no
gold instances can still contribute a loss. A gold instance without
a matching task specification is an error.

The trial checks the original classification loss, all ten boundary
components, their weighted total, the Record and relation losses and
the final combined training loss. Finite terms can overflow when added.
GLiNER2 replaces NaN and infinity with zero inside the boundary head,
so checking only the returned total would miss some failures. The trial
observes the ten inputs to `torch.nan_to_num` during the head's loss
computation and rejects an unexpected count. Verification also checks
classification and boundary losses during supervised evaluation.

| Mode | When a nonfinite training loss term is reported |
| --- | --- |
| CPU or CUDA with `verify=True` | Immediately, before backward and the affected optimizer update. |
| CUDA with `verify=False` | The trial checks its device flag on exit. GLiNER2 can raise earlier when it reads its own counters. Updates and saves may already have occurred. Discard the entire run, including its checkpoints. |

Use fresh state for every timing run. The context restores methods and
hooks, but it cannot undo optimizer updates. A missing or zero relation
term can be legitimate when there are no applicable pairs. Compare
supervision and individual losses against a reference run.

## Handle out-of-memory errors

GLiNER2 2.2.2 can skip a batch after a CUDA out-of-memory error during
training, even with `strict_training=True` and `skip_step_errors=False`.
Its default failure handler can write the batch text and schema to
`failed_batches.jsonl`. A later batch can fill the missing update.

During a trial, FlashGLiNER temporarily replaces `_record_failed_batch`
on the trainer instance to re-raise the original error before that handler
writes samples or skips the batch. It rejects competing overrides.
The separate [auxiliary checks](#check-record-and-relation-losses) cover
errors that would otherwise be caught inside the model.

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

These checks cover **checkpointing only** and require GLiNER2 2.2.2.
For the [full CPU suite](../reference/verification.md#run-the-checks),
use the instructions for your GLiNER2 version.

- **Release wheel.** Follow the [CPU wheel setup](../install.md#checkpointing-trials).
  In that same environment, run `python -m pip install "pytest==9.2.0"`.
  Skip the source install. Installing `.[train]` would replace the wheel.
- **Source build.** Follow the [CPU checkout setup](../install.md#development-checkout).
  It includes pytest and runs the same checks.

Run from the matching 0.2.0 checkout or extracted source distribution.
The `-I` flag keeps the current directory off Python's initial import path
and ignores `PYTHONPATH`. Keep these shell settings for the CPU examples.

```sh
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
unset PYTEST_ADDOPTS PYTEST_PLUGINS
python -I -m pytest -q -W error tests/checkpointing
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

The restart tests use a **manual update loop**. In GLiNER2 2.2.2,
`trainer.train()` creates a new data loader, optimizer and scheduler
and resets the step and epoch to zero. Calling it after restoring a
checkpoint starts a new optimization run with the loaded weights.
To continue the same run, use a loop that preserves the restored
training state and picks up at the next batch.

**Resuming training.** The 12-update CPU test restarts AUTO in two separate
runs. One resumes after update 2, immediately before the switch from 14 to
25 checkpointed layers. The other resumes after update 3, immediately after
that same switch. Each run restores the model, optimizer, scheduler, sampler,
training progress and random states in a fresh trainer. It replays the
remaining synthetic inputs and compares inputs, targets, proposals, losses,
gradients and training state with an uninterrupted run.

**Reloading weights for evaluation.** A separate CPU test reuses a batch
prepared before saving. It restores the boundary head's consistency,
gold injection and soft IoU settings separately, then compares losses and
candidates. The test reuses the collator's targets without splitting the
text again. The model still builds dense boundary targets during evaluation.
The weight file alone cannot restore the optimizer, sampler or random states.

**When starting from raw text**, keep the original word splitter, dictionary
version and settings. In GLiNER2 2.2.2, `trainer.load_checkpoint(path)` can
leave the trainer using its previous processor while the new model uses
the default splitter. Load a fresh model with
`AutoExtractor.from_pretrained(str(folder), word_splitter=splitter)` and create
a new trainer. Collate the same raw examples again with the same sampling
settings and random state. Compare token IDs, word positions, masks and
targets before resuming. A change in Japanese word boundaries, for example,
can prevent a labeled mention from aligning.

**Run this comparison in a separate process** or restore the saved sampler
and random states again after the check. Training collation consumes
randomness. Preparing an extra batch can change the next update even if
the row order stays the same.

After an interrupted backward pass, the guard removes its hooks and restores
the flags it owns. Partial gradients may remain. Discard them and restore
a known training state before continuing. Create a fresh model and trainer
before restoring training state. The trial propagates batch failures and
never retries a batch.

For a release audit, [compare the two installed versions using trusted wheel files](../reference/verification.md#compare-two-wheels).

## Prepare a CUDA trial

Use the [CUDA trial setup](../install.md#development-checkout)
with PyTorch 2.14.1+cu130, Transformers 5.22.1,
kernels 0.17.3 and one visible A100 SXM4. The target is the 40 GB device.
Measurements on an 80 GB card cannot qualify a 40 GB memory budget.
Use the 25-layer Japanese ModernBERT 310M encoder, FP32 parameters, BF16
autocast, FlashAttention 2 and a dedicated, uncompiled single-device trainer.
Set `bf16=True` and `fp16=False` in `TrainingConfig`. Keep the model
weights in FP32 throughout training and avoid `model.bfloat16()`.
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
and a known number of training micro-batches `planned` for a fresh run.
The trainer must already have `deterministic=True` for verification.
Start with an empty policy. Supply limits only after a separate capacity test.

```python
import logging

import torch

from flashgliner.checkpointing import Policy
from flashgliner.checkpointing.trainer import cuda_checkpoint_trial

assert trainer.config.deterministic and torch.are_deterministic_algorithms_enabled()
for layer in trainer.model.encoder.layers:
    layer.attn.deterministic_flash_attn = trainer.config.deterministic

policy = Policy()  # Start at 25 layers until you qualify your own limits.
try:
    with cuda_checkpoint_trial(
        trainer, policy, expected_batches=planned, verify=True
    ) as counts:
        trainer.train(train_data=train_data)
except torch.cuda.OutOfMemoryError:
    logging.error("Checkpoint trial stopped after a CUDA out-of-memory error")
    raise

assert trainer.global_step == planned == counts.completed.total()
print(counts.completed, counts.fallbacks, counts.switches)
```

Use `fixed14=True` only for a separately tested fixed control. It bypasses
the policy limits, even with an empty policy. Verification counts layer replays,
witnesses a gradient and reads the loss. Check actual FA2 calls, dtype and
determinism separately. A backend setting alone cannot prove execution.

Use `verify=False` only after verification. For an isolated training
measurement use a disposable output directory, `logging_steps > planned`,
`eval_strategy="no"` and `profile_first_n_steps=0` to avoid periodic logging,
evaluation and profiling inside the timed interval.

Timing omits the trial's layer
and gradient hooks, gradient and parameter scans, evaluation loss checks
and per-batch loss readback. It still checks trainer
settings, ownership of the upstream hooks and the loss tensor's
`requires_grad` flag. Those checks alone cannot prove that the loss
depends on the encoder. The upstream trainer maintains its own hooks and
device counters. The trial accumulates loss flags and the trainer's
reported gradient norm check on the device. Time the synchronized interval
inside the context. Accept results only after the context exits successfully.
Discard a failed run, including any updates or checkpoints made before exit.
Report optimizer updates separately from backward counts.
