"""Run the tests shipped in the sdist against an installed wheel, outside the checkout."""

import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from xml.etree import ElementTree

from build_dist import EXAMPLES, ROOT, STEM, TESTS, check_sdist, check_wheel


def check_results(work, version):
    collected = int((work / "collected.txt").read_text())
    report = ElementTree.parse(work / "results.xml")
    cases = report.findall(".//testcase")
    if not collected or len(cases) != collected:
        raise SystemExit(f"Ran {len(cases)} of {collected} collected tests")
    if any(
        report.find(f".//{tag}") is not None for tag in ("skipped", "error", "failure")
    ):
        raise SystemExit("Unexpected skipped or failed tests")
    expected = {
        Path(name).with_suffix("").as_posix().replace("/", ".")
        for name in TESTS
        if Path(name).name.startswith("test_")
        and (version == "2.2.2" or "/checkpointing/" not in name)
    }
    actual = {case.attrib["classname"] for case in cases}
    if actual != expected:
        raise SystemExit(f"Unexpected test modules: {actual ^ expected}")
    print(f"Verified {collected} tests in {len(actual)} modules for GLiNER2 {version}")


def main():
    (version,) = sys.argv[1:]
    sdist = ROOT / "dist" / f"{STEM}.tar.gz"
    wheel = ROOT / "dist" / f"{STEM}-py3-none-any.whl"
    check_sdist(sdist)
    check_wheel(wheel)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        with tarfile.open(sdist) as archive:
            for name in TESTS | EXAMPLES:
                (work / name).parent.mkdir(parents=True, exist_ok=True)
                (work / name).write_bytes(archive.extractfile(f"{STEM}/{name}").read())
        env = {
            **{k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")},
            "HF_HUB_OFFLINE": "1",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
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
        # Count the suite before selection. A successful subset is insufficient.
        (work / "pytest.ini").write_text("[pytest]\n")
        (work / "conftest.py").write_text(
            "from pathlib import Path\n"
            "def pytest_deselected(items):\n"
            "    raise RuntimeError('Wheel checks require all tests')\n"
            "def pytest_collection_finish(session):\n"
            "    Path('collected.txt').write_text(str(len(session.items)))\n"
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
                "--confcutdir=.",
                "--junitxml=results.xml",
                "tests",
            ],
            cwd=work,
            env=env,
            check=True,
        )
        check_results(work, version)


if __name__ == "__main__":
    main()
