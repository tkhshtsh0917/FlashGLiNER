# Install

FlashGLiNER requires Python 3.11 or newer. The examples use Python 3.12. The base package requests `gliner2[local]` and works without extra CUDA extensions.

For inference or Record training, follow the general instructions below.
For adaptive activation checkpointing, start with the
[trial requirements](#checkpointing-trials) before choosing dependencies.

## Choose your environment

**Existing environment or Colab.** If GLiNER2 **2.1.0, 2.2.0 or 2.2.2** is already installed, you can omit the example pin `"gliner2==2.2.2"`. Preview your chosen install command with `--dry-run`. For example, to add the training and FA2 dependencies, start with the following check.

```bash
python -m pip install --dry-run "flashgliner[train,fa2] @ https://github.com/tkhshtsh0917/FlashGLiNER/releases/download/v0.5.0/flashgliner-0.5.0-py3-none-any.whl"
```

Review proposed changes to GLiNER2, PyTorch and Transformers. If the resolver would replace a version you need, try a separate environment. Remove `--dry-run` only once you are happy with the proposed changes.

**New environment.** Create and activate a virtual environment.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Install the [PyTorch build for your device](https://pytorch.org/get-started/locally/) in this environment **before** installing FlashGLiNER. Record training requires `torch.nonzero_static`. Check the operation in the [environment check](#verify-the-environment) below.

## From GitHub Releases

Install the [v0.5.0 release](https://github.com/tkhshtsh0917/FlashGLiNER/releases/tag/v0.5.0) wheel directly. Choose one command.

```bash
# Inference
python -m pip install "https://github.com/tkhshtsh0917/FlashGLiNER/releases/download/v0.5.0/flashgliner-0.5.0-py3-none-any.whl" "gliner2==2.2.2"

# Inference and training
python -m pip install "flashgliner[train] @ https://github.com/tkhshtsh0917/FlashGLiNER/releases/download/v0.5.0/flashgliner-0.5.0-py3-none-any.whl" "gliner2==2.2.2"
```

For an [optional attention backend](#optional-attention-backends), replace `train` inside the brackets with an extra name or a combination such as `train,fa2`.

For local downloads, save `SHA256SUMS` from the same release. If you have
both the wheel and `flashgliner-0.5.0.tar.gz`, run this command in the
download directory before installing or unpacking either file.

```sh
shasum -a 256 -c SHA256SUMS
```

Continue only if both files report `OK`. If you downloaded just one file,
compare its digest with the entry for that filename in `SHA256SUMS`.
Use `shasum -a 256 flashgliner-0.5.0-py3-none-any.whl` for the wheel or
`shasum -a 256 flashgliner-0.5.0.tar.gz` for the source distribution.

## From the source directory

Unpack the [v0.5.0 source archive](https://github.com/tkhshtsh0917/FlashGLiNER/archive/refs/tags/v0.5.0.zip) and open the directory containing `pyproject.toml`. Choose one command for your workload. For optional attention backends, use the corresponding command in the next section.

```bash
# Inference
python -m pip install . "gliner2==2.2.2"

# Inference and the upstream Trainer
python -m pip install ".[train]" "gliner2==2.2.2"
```

## Optional attention backends

Run these commands from the source directory. Quote the brackets in shells such as zsh. These examples use GLiNER2 2.2.2, the version we tested on an A100.

| Goal | Command | Runtime requirement |
| --- | --- | --- |
| ModernBERT with FlashAttention 2 | `python -m pip install ".[fa2]" "gliner2==2.2.2"` | A compatible GPU and a matching precompiled Hub kernel |
| ModernBERT training with FlashAttention 2 | `python -m pip install ".[train,fa2]" "gliner2==2.2.2"` | Same as above, plus your training setup |
| DeBERTa with FlashDeBERTa | `python -m pip install ".[flashdeberta]" "gliner2==2.2.2"` | Linux with compatible CUDA and Triton |
| DeBERTa with DisentangledFlash | `python -m pip install ".[disentangled-flash]" "gliner2==2.2.2"` | PyTorch on CPU or a compatible GPU for Triton |

You can combine `train` with any of these extras. Each extra installs dependencies. [Select the attention implementation when loading the model](guides/compatibility.md). All three supported GLiNER2 versions accept the DeBERTa `attention_backend` option. We verified the optional DeBERTa kernels on GLiNER2 2.2.2.

On macOS, start with the base package or `.[train]`. The `flashdeberta` extra depends on Triton, which has no macOS wheel in the tested versions. Avoid `--all-extras` there. Installing `fa2` on CPU does not enable CUDA.

The `fa2` extra requests `transformers[kernels]` and Hugging Face `kernels`. It does not build or install `flash-attn`. The first use can download executable code from the Hub. For offline runs, [test the cached kernel in a separate process](guides/compatibility.md#check-offline-execution). We observed an eager fallback on one of the two tested stacks. Some Transformers versions already depend on `kernels`, so its presence alone does not tell you which backend ran.

## Checkpointing trials

Use a fresh Python 3.11 or 3.12 virtual environment for each target. Both
trials require GLiNER2 2.2.2 and the matching PyTorch 2.14.1 build.
The CPU and CUDA environments use different Transformers versions.
If you compare against v0.1.0, keep it in another environment.

Download the wheel and `SHA256SUMS` from [GitHub Releases](#from-github-releases)
and verify the checksum. If another build of FlashGLiNER 0.5.0 is already
installed, pip may skip the release wheel even if you specify its path.
For CPU verification, install the CPU build of
PyTorch 2.14.1 first. Run these commands in the wheel directory.

```sh
python -m pip install "./flashgliner-0.5.0-py3-none-any.whl[train]" "gliner2==2.2.2" "torch==2.14.1" "transformers==5.20.2"
python -m pip check
python -c 'from importlib.metadata import version; print(version("flashgliner"))'
```

Expect `0.5.0`. To check this wheel, install `pytest==9.2.0` in the same
environment. Use the matching checkout or unpack the 0.5.0 source
distribution **only for its tests**. Installing `.` would replace the wheel.
Choose the [full CPU suite](reference/verification.md#run-the-checks)
or the [checkpointing subset](guides/checkpointing.md#run-the-offline-checks).

For a CUDA trial, use the [CUDA setup below](#development-checkout).
When installing from the wheel directory, replace `.[train,fa2]` in the
preview command with `./flashgliner-0.5.0-py3-none-any.whl[train,fa2]`.

## Development checkout

For a source install, use the 0.5.0 checkout or extracted source
distribution. Run the commands from the directory containing `pyproject.toml`.

**CPU verification.** Install the CPU build of PyTorch 2.14.1 for your
platform first. Hide CUDA devices before starting Python, including when
running a notebook kernel. The shell settings below apply to the current
terminal session.

```sh
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
unset PYTEST_ADDOPTS PYTEST_PLUGINS
python -m pip install ".[train]" "gliner2==2.2.2" "torch==2.14.1" "transformers==5.20.2" "pytest==9.2.0"
python -m pip check
python -I -m pytest -q -W error tests/checkpointing
```

**CUDA trial.** Use a separate shell and environment with one visible
A100 SXM4. Install the CUDA 13.0 build of PyTorch 2.14.1 first. Preview
the resolution, then remove `--dry-run` if the existing CUDA build is retained.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cu130 "torch==2.14.1+cu130"
python -m pip install --dry-run ".[train,fa2]" "gliner2==2.2.2" "torch==2.14.1+cu130" "transformers==5.22.1" "kernels==0.17.3"
```

Run `python -m pip check` after installation. In a directory **outside**
the checkout, verify which copy Python imports.

```python
from importlib.metadata import version
from flashgliner.checkpointing import trainer

print(version("flashgliner"), trainer.__file__)
for package in ("gliner2", "torch", "transformers"):
    print(package, version(package))
```

Compare the versions with the target above. A successful import does
not check trial compatibility. The default project lock also serves
other workloads and can select newer versions.
Keep the wheel checksum with each measurement. A version alone cannot
distinguish two local builds of the same revision. The CUDA trial requires
[separate configuration and execution checks](guides/checkpointing.md#prepare-a-cuda-trial).

## Verify the environment

Run `python -m pip check` after installation. Run this example from outside the source directory to check the installed copy. Importing FlashGLiNER alone does not check the GLiNER2 version.

```python
from importlib.metadata import version

import flashgliner
import gliner2
import torch

print(flashgliner.__file__, version("flashgliner"))
print(gliner2.__version__, torch.__version__)
if gliner2.__version__ not in ("2.1.0", "2.2.0", "2.2.2"):
    raise RuntimeError(f"Unsupported GLiNER2 version {gliner2.__version__}")
print("Record training operation available", hasattr(torch, "nonzero_static"))
```

GLiNER2 2.2.1 contains unverified training changes. Check your model's own version requirements before choosing a release. The [CPU verification matrix](reference/verification.md) uses PyTorch 2.14.1 and Transformers 5.20.2.

If the last line reports `False`, `fast_records.apply()` will refuse installation. Inference can still run. If PyTorch exposes the operation but the device lacks an implementation, the patch can fall back to `torch.nonzero` and lose that speed benefit.

## Switching from a notebook copy

If a previous cell imported a standalone `fast_records.py`, restart the Python runtime before switching to this package. Remove the old import and installation cell. A previous version may still own the same GLiNER2 functions in memory.

Check [model and backend compatibility](guides/compatibility.md) before choosing a checkpoint. Choose [inference](guides/inference.md) or [training](guides/training.md) next.
