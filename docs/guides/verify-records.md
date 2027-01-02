# Compare two Record training updates

Before a long run, check that both fields reached the Record loss, the
patch preserved two consecutive updates, and removal restored the original
functions. This example runs on CPU with a tiny, randomly initialized
DeBERTa-v2 boundary model and a local tokenizer. It needs no model download,
training files, GPU, Trainer or pytest.

## Run the example

Use a fresh Python 3.12 environment. From the [same release](https://github.com/tkhshtsh0917/FlashGLiNER/releases/tag/v0.5.0),
download `flashgliner-0.5.0.tar.gz` and `SHA256SUMS`. For the package
route, also download the wheel. Check each file against its entry in
`SHA256SUMS` before unpacking or installing it. Use the named source
distribution (sdist) for these commands. GitHub's automatic source
archives have different contents and checksums.

Run **one** of the following from the download directory. Installation
needs access to dependencies. The comparison itself can run offline.

### Installed package

Check both downloads first. Continue only if both files report `OK`.

```sh
shasum -a 256 -c SHA256SUMS
```

```sh
python -m pip install "./flashgliner-0.5.0-py3-none-any.whl[train]" "gliner2==2.2.2" torch==2.14.1 transformers==5.20.2
tar -xzf flashgliner-0.5.0.tar.gz
cd flashgliner-0.5.0
python -I examples/verify_record_training.py
```

The wheel installs the library. The [script](https://github.com/tkhshtsh0917/FlashGLiNER/blob/v0.5.0/examples/verify_record_training.py)
ships in the sdist and Git tag. Isolated Python (`-I`) keeps the source
directory off the import path, so the script checks the installed package.

### Standalone file

Use a separate environment without FlashGLiNER installed. Run this before
copying the same `fast_records.py` into a [notebook](training.md#use-a-single-file-in-colab).
The script reads the specified Python source directly, even if cached
bytecode exists. Use a trusted copy.

For this route, run `shasum -a 256 flashgliner-0.5.0.tar.gz` and compare
the digest with the archive entry in `SHA256SUMS`. Continue only if they
match. You can skip the wheel download.

```sh
python -m pip install "gliner2[local,train]==2.2.2" torch==2.14.1 transformers==5.20.2
tar -xzf flashgliner-0.5.0.tar.gz
cd flashgliner-0.5.0
python -I examples/verify_record_training.py --standalone flashgliner/fast_records.py
```

## Read the result

A successful package run prints these lines and exits with status zero.

```text
GLiNER2 2.2.2, CPU, Boundary, per_query, package
Matched 2 updates in each run (upstream twice, patched, restored).
Each run covered all 3 groups with 3 anchor and 3 list positives.
```

| Outcome | What to do |
| --- | --- |
| Matched | Repeat the comparison with your model and known positives before timing. |
| Inconclusive baseline | Check the upstream environment, determinism and positives first. The script stops before testing the patch. |
| Incomplete Record path or incorrect column | Inspect which rows, groups and fields survived preprocessing and candidate selection. A finite loss can hide a skipped group. |
| Patched run differs | Stop at the first reported section. Check the same initial weights, inputs and dependencies before investigating the patch. |
| Removal failed or after removal differs | Discard the process and check for another patch owner or a changed function. |
| Unsupported configuration, timeout or worker error | Treat the comparison as incomplete. Check the installation, file path and model setup in a fresh environment. |

All unsuccessful runs exit with a nonzero status. The checks also run
under `python -I -O`. Do not time this script. It creates processes,
observes calls and hashes state on purpose.

## What the check covers

Two fresh processes each run unmodified GLiNER2. A third applies one copy
of the patch, runs the comparison, reverts it and checks the original
bindings. It then reseeds and builds a fresh model and optimizer in that
same process. Each run trains on one row and then two rows, retaining the
first update's weights and AdamW state for the second.

Each row contains one natural shop Record. The script checks the anchor
(`name`) and list (`products`) against known word spans and positive
columns. The anchor must agree with the schema and the target. Each
positive column must exist in the row passed to the loss. The group
must report two fields contributing to the loss for each example.
A natural Record can have zero object loss. Field counts or nonzero
gradients alone cannot establish that the right positives were used.

The script checks that `forward_group` and `_span_index` actually change
to the expected replacements.
On GLiNER2 2.2.0 and 2.2.2 it also checks `_list_field_bce`. GLiNER2
2.1.0 keeps its own list loss. A temporary Python profiler observes these
calls during the forward pass. Run without a debugger or other profiler.

Within one environment the script compares fingerprints of initial state,
input tensors, Record targets, ordered candidate indices, masks and valid
logits, losses, gradients (including missing gradients), updated model
and optimizer state, and Python, NumPy and CPU PyTorch random states.
It also checks that both a Record projection and the encoder embeddings
receive gradients and change at each step. These checks cover a manual
CPU loop. They give no speed estimate or guarantee about a dataset,
GPU precision, Trainer recovery or an entire training run.

## Adapt a copy

1. Change `make_model` to build the same CPU boundary model from your own
   local files each time. Keep its tokenizer and candidate pool. A shared
   pool or span model cannot exercise this patch.
2. Replace `examples` with a fixed one-row batch followed by two rows.
   Keep the same field names, natural anchor and single positive list
   value. Disable any sampling that could remove them.
3. Set `GOLD` to the expected half-open word spans, including any prefix
   words in the model's indexing. This example assumes the same layout
   in every row. For different layouts, supply per-row expectations and
   update `check_groups` before interpreting a match.

If a positive falls outside the pool, keep the original input and report
that the path was untested. Do not change the pool or labels to force a
match. For other schemas or devices, use the [training checklist](training.md#check-your-training-recipe)
and verify your own loss paths separately.
