# Verification

The CPU suite uses synthetic inputs, small Record heads and the upstream boundary extractor's methods. It runs offline without downloading a model.

## Run the checks

Use Python 3.12 and a separate environment for each GLiNER2 version.
The wheel matrix also includes Python 3.11 with GLiNER2 2.2.2.
Set `version` to `2.1.0`, `2.2.0` or `2.2.2` and keep the same shell
for setup and testing.

```bash
version=2.2.2
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
unset PYTEST_ADDOPTS PYTEST_PLUGINS
```

**Choose one installation path.** Run the full suite by passing `tests`.
Pytest then collects the checkpointing tests only for GLiNER2 2.2.2.
Selecting `tests/checkpointing` directly skips the core tests and bypasses
the version check during collection.

**Release wheel.** If you already followed the
[CPU wheel setup](../install.md#checkpointing-trials) for 2.2.2, keep that
environment, run `python -m pip install "pytest==9.2.0"` and skip the
install command below.

Otherwise, start with a fresh virtual environment. If another build of
FlashGLiNER 0.4.0 is already installed, pip may keep it. Run this command
in the directory containing the verified release wheel.

```bash
python -m pip install "./flashgliner-0.4.0-py3-none-any.whl[train]" "gliner2==$version" torch==2.14.1 transformers==5.20.2 pytest==9.2.0
```

In the same environment, change to the root of the extracted 0.4.0 source
distribution or matching checkout. Do not install `.` from that directory.
Run the tests against the installed package in isolated Python.

```bash
python -I -m pytest -q -W error tests
```

**Working tree.** To test the source files directly, run these commands
from the root of a Git checkout. To build and verify a local wheel from
that checkout, see [Test a wheel](#test-a-wheel).

```bash
python -m pip install "gliner2[local,train]==$version" torch==2.14.1 transformers==5.20.2 pytest==9.2.0
python -m pytest -q -W error tests
```

The checks cover the following cases.

| Area | Compared with upstream |
| --- | --- |
| Training | Natural, latent and anchorless groups, candidate order, losses, input and parameter gradients, missing gradients, list targets on supported 2.2 releases. |
| Relations | Ordered metadata, proposal tensors and gradients over randomized masks, spans and ties. |
| Records | Ordered decoded fields, probabilities, repeated spans, nearby thresholds, exclusive fields, empty inputs and per-sample cache lifetime. |
| [Inference diagnostics](api.md#inferencediagnostics) | Ordered predictions, empty and nonempty pair batches, per-sample score reuse, delegated groups and session cleanup. |
| [Two training updates](../guides/verify-records.md) | Tiny DeBERTa-v2 and ModernBERT models, known Record positives, observation on and off, skipped groups, incomplete installation, missing updates and restoration. |
| [Comparison example](../guides/compare.md) | Same ten calls with normal and optimized Python code, both pools, two thresholds, deliberate differences and invalid outputs. |
| DeBERTa | A two-layer DeBERTa-v2 with random weights and a local tokenizer. Check both candidate pools, inference output, adapter coverage, restoration, loss and gradient bytes, and rejection of Span models. |
| Installation | All switch combinations with and without the patch, exception cleanup, duplicate owners and common overrides. |

The [checkpointing trial](../guides/checkpointing.md) runs only in the
pinned 2.2.2 test environment. Both Python versions exercise continuous
updates, interruption and restoration. The AUTO test resumes after updates
2 and 3, just before and just after the same switch from 14 to 25 checkpointed
layers. The separate [weight reload test](../guides/checkpointing.md#what-a-restart-test-covers)
uses a batch prepared before saving. The suite injects errors during forward,
backward, the optimizer step and evaluation. Those tests exercise cleanup and accounting
on CPU. Regression tests cover a second trainer attached to the same model,
missing and detached losses, a zero loss with a valid backward path and
target capacity overflow. They cannot establish GPU memory capacity or speed.

### Evaluate a checkpointing change

1. **Capacity.** Run the heaviest batches and transitions first, with
   optimizer state allocated. Track peak allocated and reserved memory,
   failures and skipped inputs. Repeat the same inputs and include evaluation,
   saving and a restart. A full-checkpoint fallback can still exhaust memory.
2. **Correctness.** Repeat the baseline from identical initial state to
   establish determinism. Check the consumed inputs and targets, proposals,
   loss terms, gradients, updated weights, optimizer, scheduler and random
   state. Compare again after switching modes, exiting and restarting.
   GLiNER2 2.2.2 can replace a nonfinite loss with zero. In manual loops,
   check the original loss and record the nonfinite count before resetting
   counters in every arm, including the baseline. Check finiteness before
   comparing bytes. Two identical NaNs do not establish a valid update.
3. **Timing.** Use fresh processes with the same training settings in every
   arm. Alternate the order of the arms while preserving input order within
   each arm. Exclude warmup and synchronize the GPU at both timing boundaries.
   Collate the same source rows afresh in each arm when auditing missing
   entities. Include collation in each timed block and report the timing
   boundaries. Measure a separate run that includes startup, evaluation,
   extraction and saving. Count one-time setup only once when estimating
   the duration of a longer run.

Compare adaptive selection with both full checkpointing and a fixed
14-layer control if that control fits. Keep the Record patch, model,
attention backend, precision and allocator identical. Record the exact
versions, hardware, batch mix, mode counts and limits with the result.
The [trial counters](api.md#run-a-trial) cannot verify sample order or
prove that optimizer updates succeeded.

Before timing, check the [training path](../guides/checkpointing.md#use-the-guarded-training-path)
on the same setup with verification enabled. After evaluation, call
`trainer.model.train()` before the next manual training step. Verification
checks replay counts for each layer. Timing records the mode selected for
each backward pass without observing those replays.

Verify the targets independently of the speed comparison. Two runs can
agree on the same incorrect labels. With augmentation disabled, compare
the ordered relation endpoints, positive classification choices and Record
field types with the original annotations in both training and evaluation.
Then restore the training settings and compare the augmented targets across
runs. See [target checks](../guides/checkpointing.md#preserve-record-and-relation-targets).

Outside the timed interval, check the effective optimizer groups at startup
and after loading state. A restored group can override the configured
learning rate, weight decay or Adam epsilon. Require finite nonnegative
rates and decay, and a finite positive epsilon. Check model weights and
optimizer state for nonfinite values at entry and after the final update
in every arm. A finite clipping norm cannot rule out a bad final update.

### Verify auxiliary loss handling on CUDA

CPU tests inject exceptions and exercise real Record capacity limits. Run
the following checks separately on an A100 with FA2 and BF16 before
drawing conclusions about device behavior.

First check the loaded model's `enable_records` and `enable_relations`.
Older configurations can disable both heads. For a comparison of both
tasks, run a positive example for each and confirm that its loss and
gradient reach the intended head. A successful update with other tasks
cannot establish that coverage.

1. With `verify=True`, mix natural, latent and anchorless groups with
   relations. Switch through 0, 14 and 25 layers. Compare all loss terms,
   gradients, updated weights, optimizer and random state byte for byte
   with a deterministic full-checkpoint baseline.
2. In a disposable process, constrain the CUDA allocator with
   `torch.cuda.set_per_process_memory_fraction`. Confirm that a real OOM
   originates inside the auxiliary head on the first batch. Require zero
   updates, no `failed_batches*.jsonl`, restored methods and hooks, and
   release of live allocations after cleanup. Measure reserved memory separately.
3. Exceed the anchorless slot count and supply more latent gold instances
   than surviving candidates. Require `TargetCapacityError` and zero
   updates in both cases. Include passing controls at the limits.
4. Alternate timing blocks against the previous build with identical modes
   and inputs. Profile a separate run to check for added synchronizations
   inside the loop. Outside the timing comparison, inject a nonfinite
   classification loss, boundary component and weighted total separately.
   Require immediate rejection during verification, including supervised
   evaluation. With `verify=False`, require rejection at context exit for
   each training fault and for a nonfinite clipping norm followed by a
   finite update.

## Activation checkpointing on a 40 GB A100

### Workload and controls

We trained a 25-layer ModernBERT 310M encoder on synthetic Japanese inputs with the Record patch enabled in all three configurations. Each update used one batch of 32 examples. We used a single A100-SXM4-40GB, GLiNER2 2.2.2, PyTorch 2.14.1+cu130, Transformers 5.22.1, kernels 0.17.3, FlashAttention 2 and BF16 autocast with FP32 weights. The run used Python 3.12.3, NVIDIA driver 580.82.07 and the native allocator with expandable segments enabled.

The benchmark uses SudachiPy 0.7.0 with the core dictionary (20261015) and split mode C. For each batch, AUTO checks four upper bounds together. These values apply only to this experiment. FlashGLiNER ships without preset limits.

| Checkpointed layers | Padded token slots | Valid tokens | Padded word width | Valid words |
| --- | --- | --- | --- | --- |
| 0 | 21,792 | 8,911 | 485 | 3,331 |
| 14 | 47,424 | 33,276 | 1,082 | 26,571 |

AUTO tries zero layers first, then 14. It uses 25 if neither row fits. Full uses v0.1.0. Fixed and AUTO use v0.2.0. Comparing Fixed with AUTO isolates the checkpoint policy. Comparisons with Full include the version change. These measurements cover the synthetic workload only. They cannot establish annotation quality or end-to-end performance on a production dataset.

### Peak memory and deterministic checks

Each memory run includes 115 updates and two passes over heavy inputs. The last two columns report reserved memory growth on the repeat pass and after evaluation, saving and restart. All values are in GiB.

| Configuration | Peak allocated | Peak reserved | Repeat growth | After events |
| --- | --- | --- | --- | --- |
| Full (25) | 10.3933 | 11.4453 | 0 | 0 |
| Fixed (14) | 30.4105 | 31.125 | 0 | 0 |
| AUTO | 27.6646 | 28.4102 | 0 | 0 |

All 1,300 planned fingerprint comparisons matched bit for bit in deterministic mode. The checks covered losses, gradients, updated weights and optimizer state. Full repeats the baseline. Fixed and AUTO process the same 12 batches in the switching test. Fixed keeps 14 layers throughout. AUTO follows the sequence 0, 14, 25, 25, 14, 0 twice.

The reload check compares each run with itself before and after restoring the saved training state. It compares two fingerprints, one for the training state and one for the evaluation losses and candidates on the same prepared batch. The resume checks compare subsequent updates with the uninterrupted baseline.

| Configuration | Check | Matched / planned |
| --- | --- | --- |
| Full (25) | Repeated baseline | 272/272 |
| Fixed (14) | Fixed batches and consecutive updates | 176/176 |
| Fixed (14) | Switching test inputs at a constant 14 layers | 96/96 |
| Fixed (14) | Training state reload and evaluation | 2/2 |
| Fixed (14) | Resume after update 2 | 80/80 |
| Fixed (14) | Resume after update 3 | 72/72 |
| AUTO | Fixed batches and consecutive updates | 176/176 |
| AUTO | Mode transitions | 96/96 |
| AUTO | After exiting AUTO | 176/176 |
| AUTO | Training state reload and evaluation | 2/2 |
| AUTO | Resume after update 2 | 80/80 |
| AUTO | Resume after update 3 | 72/72 |

### Update time

We timed training in nondeterministic mode. After five warmup updates, we synchronized the GPU, started the clock before collation and synchronized again after the last update. Each timed block includes fresh collation. The four paired blocks per configuration exclude the extra baseline controls used to measure drift. The second seed reverses the block order. We measured drift as the slowest of four extra baseline blocks divided by the fastest, minus one. The protocol allows one extension from 80 to 160 timed updates if baseline drift exceeds 3%.

| Seed | Timed updates per block | Initial drift | Selected drift | Full (25) (ms/update) | Fixed (14) (ms/update) | AUTO (ms/update) |
| --- | --- | --- | --- | --- | --- | --- |
| 42 | 80 | 0.50% | 0.50% | 502.88 | 469.69 | 391.05 |
| 142 | 80 | 1.72% | 1.72% | 501.91 | 466.88 | 388.20 |

Times are medians of block averages. Time saved is 1 − candidate time / reference time. The total uses the sums of the same four blocks. A win means the candidate took less time.

| Seed | Comparison | Median time saved | Total time saved | Wins |
| --- | --- | --- | --- | --- |
| 42 | AUTO vs Full (25) | 22.24% | 22.33% | 4/4 |
| 42 | AUTO vs Fixed (14) | 16.74% | 17.04% | 4/4 |
| 42 | Fixed (14) vs Full (25) | 6.60% | 6.38% | 4/4 |
| 142 | AUTO vs Full (25) | 22.66% | 22.59% | 4/4 |
| 142 | AUTO vs Fixed (14) | 16.85% | 16.79% | 4/4 |
| 142 | Fixed (14) vs Full (25) | 6.98% | 6.98% | 4/4 |

### Measured trainer time and long-run estimate

The measured mean covers two runs of 300 updates per configuration. Each includes startup, two evaluations of 3,200 rows, three saves and one separately timed eight-sentence extraction. The estimate scales the remaining training time to 44,595 updates, adds startup once, 14 evaluations of 31,035 rows and 15 saves, and excludes extraction. We measured only the 300-update runs for this comparison.

| Configuration | Measured 300 updates (s) | Estimated 44,595 updates (min) |
| --- | --- | --- |
| Full (25) | 198.48 | 432.67 |
| Fixed (14) | 187.68 | 406.61 |
| AUTO | 172.64 | 368.99 |

| Comparison | Measured time saved | Estimated time saved |
| --- | --- | --- |
| AUTO vs Full (25) | 13.02% | 14.72% |
| AUTO vs Fixed (14) | 8.01% | 9.25% |
| Fixed (14) vs Full (25) | 5.44% | 6.02% |

### AUTO selections per block

Counts are per block. The timing rows count the five warmup updates, which are excluded from elapsed time. The trainer row covers 300 training updates and excludes evaluation. A zero count means that block provides no timing evidence for that mode.

| Block | 0 layers | 14 layers | 25 layers | Switches |
| --- | --- | --- | --- | --- |
| Seed 42 | 81 | 4 | 0 | 8 |
| Seed 142 | 81 | 4 | 0 | 8 |
| Trainer | 285 | 15 | 0 | 28 |


In the 115-update memory test, AUTO selected 0, 14 and 25 layers for 14, 98 and 3 updates respectively. All 3 full-checkpoint selections followed inputs outside the limits. The deterministic switching test covered four 25-layer batches. Neither the timed blocks nor the 300-update runs selected 25 layers.

We computed savings from unrounded times. The 44,595-update estimates exclude extraction and do not measure long-run memory stability.

## Japanese ModernBERT reference measurements

These are earlier **A100 SXM4 80 GB** measurements with Japanese
[130M](https://huggingface.co/tkhshtsh0917/gliner2.5-ja-modernbert-130m)
and [310M](https://huggingface.co/tkhshtsh0917/gliner2.5-ja-modernbert-310m)
checkpoints using `per_query`, BF16 and FA2. All inputs were synthetic.
Neither experiment enabled adaptive checkpointing.

### Record training and dense extraction

We measured the v0.1.0 release candidate against unmodified GLiNER2 2.2.2
with PyTorch 2.14.1 and Transformers 5.22.1. The training batch contained
four Record examples and 28 entity examples. Times cover one update without
activation checkpointing, evaluation or saving. Inference used one document
with 16 job postings. Each configuration had its own upstream control.

| Operation | 130M median ms | 310M median ms |
| --- | --- | --- |
| Update with the Record patch | 207.66 → 136.59 | 231.93 → 162.13 |
| Default inference | 256.37 → 173.38 | 241.88 → 183.89 (inconclusive) |
| Inference with group decoding | 254.23 → 58.31 | 230.90 → 59.91 |

The default 310M inference control varied by 4.45% initially and 3.18%
on retry, both over the 3% limit. The table shows the retry for context.
The 130M group decoding control was also close to that limit at 2.98%.

### How prediction density changes the picture

This separate pre-release study used GLiNER2 2.1.0. Both arms used the
Record patch, relation adapter and Record score cache. Only the second
enabled group decoding. Values are median end-to-end request times in the
reverse-order run, including tokenization and JSON output.

| Japanese document | Returned Records | 130M ms | 310M ms |
| --- | --- | --- | --- |
| Notice, 1,494 characters | 0 | 36.64 → 33.38 | 41.56 → 38.43 |
| One final posting, 1,502 characters | 1 | 44.50 → 35.08 | 49.43 → 40.16 |
| 16 postings, 1,641 characters | 16 | 179.97 → 61.03 | 177.99 → 62.83 |
| Late posting, 10,538 characters | 0 for 130M, 1 for 310M | 61.35 → 58.37 | 98.33 → 88.88 |

For the long sparse request, the 130M saving of 4.86% missed the 5% target.
Text and relation counts varied too. Check your own request mix before
enabling group decoding.

## Checks with Fastino checkpoints

For the six [pinned checkpoints](../guides/compatibility.md), we built the GLiNER2 2.2.2 models on the PyTorch meta device with their saved configurations and tokenizers. All 1,954 state-dict names and shapes matched the safetensors headers. All four shared-pool models enabled only the relation adapter. Both Span models raised the expected error. This check reads no tensor values.

We also ran actual **base-v1** weights on CPU in FP32 with PyTorch 2.14.1, Transformers 5.20.2 and GLiNER2 2.2.2. We tested the standard encoder and DisentangledFlash 1.1.2 using its PyTorch backend. Two synthetic English requests produced one and 64 relation candidates. For each backend separately, candidate data and the full ordered JSON matched GLiNER2 with the default context, with group decoding requested and after removal. Both Record switches kept upstream decoding.

Switching the encoder backend changed 100 of 163 confidence values by at most `7.16e-7` on these inputs. The extracted text, spans and order stayed the same. The largest difference depends on the inputs and environment. Check the same backend before and after installing the harness. These CPU checks establish no CUDA performance result.

## GPU checks for the extras

We installed the v0.1.0 wheel with `uv pip install` in ten separate Python 3.12 environments on one A100 SXM4 80 GB. We tested five configurations on each of two stacks, with GLiNER2 2.2.2 and huggingface-hub 2.8.0. The Japanese checkpoints also used SudachiPy and the core dictionary. No environment contained native `flash-attn`.

| PyTorch | CUDA | Transformers | kernels for FA2 | Triton | Online | Offline FA2 replay |
| --- | --- | --- | --- | --- | --- | --- |
| 2.14.1 | 13.0 | 5.22.1 | 0.17.3 | 3.8.0 | 5/5 | 130M fell back to eager. 310M untested. |
| 2.16.0 | 13.2 | 5.27.1 | 0.19.3 | 3.9.0 | 5/5 | Both models matched their online outputs. |

The first stack pinned PyTorch and Transformers. The second let the resolver choose them. Each environment passed dependency checks. The profiler recorded these CUDA launches per input or update on both stacks.

| Wheel extras | Model and operation | CUDA evidence |
| --- | --- | --- |
| None | Fastino base-v1 inference | Neither optional DeBERTa kernel ran |
| `fa2` | Japanese 130M and 310M inference | 19 and 25 FA2 forward launches |
| `train,fa2` | Japanese 130M and 310M, one update each | 19 and 25 forward launches and as many main backward launches |
| `flashdeberta` | Fastino base-v1 inference | 12 FlashDeBERTa launches |
| `disentangled-flash` | Fastino base-v1 inference | 12 DisentangledFlash launches |

With each stack and attention backend held fixed, we reproduced the upstream inference output during and after the harness. On a synthetic four-row training batch, candidates, losses, gradients, updated weights, optimizer and random states matched across the original run, repeat, patched run and restoration. These checks measure activation and correctness. They do not measure speed.

Changing the dependency stack can change predictions. On the eight-sentence request below, FlashDeBERTa returned 43 relations on the first stack and 45 on the second. DisentangledFlash returned 45 and 43 respectively. Pin the environment when reproducing results. For offline use, [check the cache in a new process](../guides/compatibility.md#check-offline-execution).

## A100 inference checks

These two timing tables report the v0.1.0 study. Only the relation
adapter was active. The comparison example does no timing.

We tested the six [pinned checkpoints](../guides/compatibility.md) on an A100 SXM4 80 GB with GLiNER2 2.2.2, PyTorch 2.14.1+cu130, Transformers 5.22.1 and BF16. We loaded each Boundary checkpoint three times, once per attention backend. We compared each with the same model and backend inside FlashGLiNER, then checked again after removal. We used the original pool and a threshold of 0.5.

**Within each backend**, all 12 comparisons preserved the relation candidates and ordered JSON, including spans and confidence scores, on both a one-sentence and an eight-sentence request. The shared pool kept Record decoding upstream. The two Span checkpoints ran classification directly in GLiNER2 and the harness rejected both as expected.

**Between backends**, even the number of predicted relations changed. On the eight-sentence input, base-v1 returned 44 with standard attention, 43 with FlashDeBERTa and 45 with DisentangledFlash. This happened in GLiNER2 before applying the harness. The same 64 span pairs reached the relation scorer. With FlashDeBERTa one score fell from 0.5 to 0.498046875. With DisentangledFlash another rose from 0.4921875 to 0.50390625. On multi-v1 the ordered Records differed even after removing confidence scores. Treat a change of attention backend as a separate accuracy decision.

### Eight-sentence request

**Only the relation adapter was active in both timing tables.** The checkpoints use `candidate_pool="shared"`, so `session.enabled` was `("relations",)`. The timings include GLiNER2's own Record decoding. They give no estimate of Record inference or training speedups.

Each cell shows the median time per request in milliseconds, **GLiNER2 → GLiNER2 with FlashGLiNER**. The percentage measures the time saved within the same backend. Compare each cell horizontally across the arrow. We did not alternate different attention backends against one another.

| Model | Standard | FlashDeBERTa 0.0.9 | DisentangledFlash 1.1.2 |
| --- | ---: | ---: | ---: |
| small-v1 | 57.63 → 48.09 (16.5%) | 49.39 → 39.89 (19.2%) | 44.74 → 35.55 (20.5%) |
| base-v1 | 59.26 → 49.85 (15.9%) | 54.25 → 44.38 (18.2%) | 50.08 → 40.10 (19.9%) |
| multi-v1 | 57.64 → 48.24 (16.3%) | 51.10 → 41.42 (18.9%) | 45.67 → 36.04 (21.1%) |

We used one synthetic English document about eight people and their employers. Each model in the table evaluated 64 relation candidates and returned eight Records. Both small-v1 and multi-v1 returned **zero final relations** on this document. The measured savings come from processing candidates and do not measure extraction accuracy. We excluded multi-Decide because the short input generated no relation candidates. Both requests returned no relations with that checkpoint.

### One-sentence request

We timed the shorter input separately on the two optional backends. All six cases produced one relation candidate, one final relation and one Record. The median savings ranged from 0.17% to 0.87%. **None met the 5% speed criterion.** For small-v1 with DisentangledFlash, p95 latency increased by 11.34% in one order.

| Model | FlashDeBERTa, ms | DisentangledFlash, ms |
| --- | ---: | ---: |
| small-v1 | 35.87 → 35.81 | 30.97 → 30.89 |
| base-v1 | 35.51 → 35.35 | 30.55 → 30.43 |
| multi-v1 | 35.20 → 34.90 | 30.96 → 30.87 |

When deciding whether to enable the relation adapter, test requests with a representative number of candidate pairs. Counting just the relations in the final output can hide the work of processing rejected candidates.

### Measurement details

- The schema requested a natural Record named `employment` with a `person` anchor and string fields for person, company and city, plus the `works_for` relation. With the default settings, only relation processing changed on these shared-pool checkpoints.
- Each timed request included preprocessing, inference, decoding and CUDA synchronization. We excluded model loading, context setup, compilation and profiling. A separate profiler run recorded a FlashDeBERTa or DisentangledFlash kernel for each of the 12 layers where requested. DisentangledFlash used the padded path.
- We ran four pairs of blocks in both orders, with upstream controls before and after. Each block included three warm-ups and 16 measured calls. If control drift exceeded 3%, we repeated once with 32. A speed claim required control drift at most 3%, three wins or more, at least 5% lower median and total time, at most 3% higher p95 in either order and at most 5% more peak allocated memory.

## Test a wheel

With uv available, run the following in a checkout. The build script stages an explicit file list, builds a source archive and derives the wheel from that archive. It verifies both archives before writing them to `dist/`.

```bash
python scripts/build_dist.py
python -m pip install --force-reinstall --no-deps dist/flashgliner-0.4.0-py3-none-any.whl
python scripts/test_wheel.py "$version"
```

Use this sequence in the test environment above. The wheel check runs from a temporary directory, checks the module's install path and runs the tests shipped in the source archive. The runner hides GPUs, ignores inherited pytest settings and verifies
the test modules and counts for the selected GLiNER2 version. Skips and
deselections fail the check.

### Repeat the core checks on a second stack

CI keeps the full 2.2.2 suite on PyTorch 2.14.1 and Transformers 5.20.2.
It also checks the same core test IDs on PyTorch 2.16.0, Transformers
5.27.1 and kernels 0.19.3. The second run covers inference and Record
training. The [experimental checkpointing trials](../install.md#checkpointing-trials)
still require their original versions.

To repeat both checks, start with the full 2.2.2 wheel environment above
on Python 3.12. Use a separate virtual environment for the second run.
Run from the checkout with the same wheel in `dist/` for both.

```bash
work=$(mktemp -d)
python scripts/test_wheel.py 2.2.2 --write-core-ids "$work/core.txt"
uv venv --python 3.12 "$work/core"
py="$work/core/bin/python"
uv pip install --python "$py" --torch-backend=cpu \
  dist/flashgliner-0.4.0-py3-none-any.whl "gliner2[local,train]==2.2.2" \
  torch==2.16.0 transformers==5.27.1 kernels==0.19.3 pytest==9.2.0
uv pip check --python "$py"
"$py" scripts/test_wheel.py 2.2.2 --check-core-ids "$work/core.txt"
```

The second command that runs `test_wheel.py` checks the five package
versions against `uv.lock` inside the isolated Python process and requires the same named core cases.
This comparison checks coverage. Each environment compares predictions
against its own GLiNER2 baseline.

## Compare two wheels

This comparison requires the [CPU checkpointing environment](../install.md#checkpointing-trials)
with GLiNER2 2.2.2, PyTorch 2.14.1, Transformers 5.20.2 and pytest 9.2.0.
The script applies the Record patch to **both** wheels. It checks for
changes between releases. Use a [separate unpatched run](../guides/verify-records.md) to isolate the
effect of the Record patch. The script runs the baseline wheel with all 25 layers checkpointed. It
compares the candidate's full, fixed 14-layer and AUTO runs against that
same baseline.

Run the command from a clean checkout using two trusted wheels. Keep them
in separate directories because each build replaces same-named files in
`dist/`. Replace the paths below and verify both SHA-256 digests before
running the comparison. The script accepts identical inputs.

```sh
base=/path/to/baseline/flashgliner-0.3.0-py3-none-any.whl
trial=/path/to/candidate/flashgliner-0.4.0-py3-none-any.whl
shasum -a 256 "$base" "$trial"
python scripts/compare_wheels.py "$base" "$trial"
```

## Check optional dependencies

After building the wheel, run the Linux resolver check with uv installed. It reads the wheel metadata, checks all 16 subsets of the four extras, and repeats the check for two PyTorch and Transformers version pairs. The first pair matches the A100 checks. The second comes from `uv.lock`.

```bash
python scripts/check_extras.py 2.2.2
```

CI runs the same check for each supported GLiNER2 version. It targets Python 3.12 on Linux x86-64 and requires binary distributions. Resolution verifies the dependency graph. Run the [backend checks](../guides/compatibility.md) on your target GPU to verify kernel selection and numerical behavior.

## Measure your workload

For inference, [compare your predictions](../guides/compare.md) before timing.
Use comparable requests or training batches, warm up first and repeat the original run to assess drift. Keep the same attention backend and precision. Include outstanding device work at the end of the timing interval. Record the active switches, prediction density, median and tail latency, throughput and peak memory.

The CPU comparisons establish behavior on the tested fixtures. They do not establish GPU speedups or reproducibility across different machines.
