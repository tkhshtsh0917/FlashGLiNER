"""Compare two trusted pure Python wheels in separate offline CPU processes."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fingerprint(value):
    # The test has already reduced tensors to (shape, dtype, raw bytes).
    return hashlib.sha256(repr(value).encode()).hexdigest()


def probe(wheel, output, candidate):
    sys.path[:0] = [str(wheel), str(ROOT / "tests")]
    from checkpointing.test_resume import _run

    import flashgliner
    from flashgliner import fast_records

    if not Path(flashgliner.__file__).is_relative_to(wheel):
        raise RuntimeError("Wheel import failed")
    arms = ["full", "full"]
    if candidate:
        arms += ["fixed", "auto", "full"]
    runs = []
    fast_records.apply()
    try:
        for arm in arms:
            with tempfile.TemporaryDirectory() as tmp:
                initial, steps = _run(Path(tmp), arm)
            runs.append((arm, [fingerprint(initial), *map(fingerprint, steps)]))
    finally:
        fast_records.revert()
    output.write_text(json.dumps(runs))


def compare(reference, candidate):
    expected = None
    with tempfile.TemporaryDirectory() as tmp:
        for index, path in enumerate((reference, candidate)):
            wheel = Path(path).resolve(strict=True)
            output = Path(tmp) / "hashes.json"
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    __file__,
                    "--probe",
                    wheel,
                    output,
                    str(index),
                ],
                cwd=tmp,
                check=True,
                env={
                    **os.environ,
                    "HF_HUB_OFFLINE": "1",
                    "CUDA_VISIBLE_DEVICES": "",
                    "OMP_NUM_THREADS": "1",
                    "TOKENIZERS_PARALLELISM": "false",
                },
            )
            for arm, hashes in json.loads(output.read_text()):
                if expected is None:
                    expected = hashes
                for step, (a, b) in enumerate(zip(expected, hashes, strict=True)):
                    if a != b:
                        raise SystemExit(f"{wheel.name} {arm} diverged at step {step}")
                print(wheel.name, arm, len(hashes) - 1, "updates matched")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--probe"]:
        probe(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]))
    elif len(sys.argv) == 3:
        compare(*sys.argv[1:])
    else:
        raise SystemExit("Pass the original wheel and then the candidate wheel")
