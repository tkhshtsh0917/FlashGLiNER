"""Run the tests shipped in the sdist against an installed wheel, outside the checkout."""

import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from build_dist import ROOT, STEM, TESTS, check_sdist, check_wheel


def main():
    (version,) = sys.argv[1:]
    sdist = ROOT / "dist" / f"{STEM}.tar.gz"
    wheel = ROOT / "dist" / f"{STEM}-py3-none-any.whl"
    check_sdist(sdist)
    check_wheel(wheel)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "tests/checkpointing").mkdir(parents=True)
        with tarfile.open(sdist) as archive:
            for name in TESTS:
                (work / name).write_bytes(archive.extractfile(f"{STEM}/{name}").read())
        env = {
            **os.environ,
            "HF_HUB_OFFLINE": "1",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "OMP_NUM_THREADS": "2",
        }
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-c",
                """
import sys, sysconfig, pathlib, importlib.metadata, zipfile
import gliner2, flashgliner
expected = pathlib.Path(sysconfig.get_path("purelib")) / "flashgliner"
actual = pathlib.Path(flashgliner.__file__).resolve().parent
if actual != expected.resolve() or gliner2.__version__ != sys.argv[1]:
    raise SystemExit(f"Unexpected import {actual}, GLiNER2 {gliner2.__version__}")
if importlib.metadata.version("flashgliner") != sys.argv[2]:
    raise SystemExit("Unexpected FlashGLiNER version")
with zipfile.ZipFile(sys.argv[3]) as dist:
    for name in dist.namelist():
        if name.startswith("flashgliner/") and (actual.parent / name).read_bytes() != dist.read(name):
            raise SystemExit(f"Installed code differs from wheel: {name}")
print(actual, gliner2.__version__)
""",
                version,
                STEM.split("-", 1)[1],
                str(wheel),
            ],
            cwd=work,
            env=env,
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-m",
                "pytest",
                "-q",
                "-W",
                "error",
                "--junitxml=results.xml",
                "tests",
            ],
            cwd=work,
            env=env,
            check=True,
        )
        report = (work / "results.xml").read_text()
        if version == "2.2.2" and "test_resume" not in report:
            raise SystemExit("Checkpointing verification did not run")
        if "<skipped" in report:
            raise SystemExit("Unexpected skipped tests")


if __name__ == "__main__":
    main()
