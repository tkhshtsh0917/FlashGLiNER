"""Run the tests shipped in the sdist against an installed wheel, outside the checkout."""

import argparse
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from xml.etree import ElementTree

from build_dist import EXAMPLES, ROOT, STEM, TESTS, check_sdist, check_wheel

CORE = sorted(name for name in TESTS if name.startswith("tests/test_"))


def check_results(work, version, *, core_only):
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
        and (name in CORE or (version == "2.2.2" and not core_only))
    }
    actual = {case.attrib["classname"] for case in cases}
    if actual != expected:
        raise SystemExit(f"Unexpected test modules: {actual ^ expected}")
    core_modules = {
        Path(name).with_suffix("").as_posix().replace("/", ".") for name in CORE
    }
    ids = sorted(
        (case.attrib["classname"], case.attrib["name"])
        for case in cases
        if case.attrib["classname"] in core_modules
    )
    if not ids or len(ids) != len(set(ids)):
        raise SystemExit("Missing or duplicate core test IDs")
    print(f"Verified {collected} tests in {len(actual)} modules for GLiNER2 {version}")
    return "".join(f"{module}::{name}\n" for module, name in ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="Installed GLiNER2 version")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--write-core-ids", type=Path, help="Run the full suite and save core test IDs"
    )
    selection.add_argument(
        "--check-core-ids",
        type=Path,
        help="Run only the core on the locked stack and compare IDs with the full run",
    )
    args = parser.parse_args()
    version = args.version
    core_only = args.check_core_ids is not None
    if (core_only or args.write_core_ids) and version != "2.2.2":
        parser.error("The cross-stack check requires GLiNER2 2.2.2")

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
if sys.argv[4]:
    import tomllib
    lock = tomllib.loads(pathlib.Path(sys.argv[4]).read_text())
    pins = {pkg["name"]: pkg["version"] for pkg in lock["package"]}
    for name in ("gliner2", "torch", "transformers", "kernels", "pytest"):
        installed = importlib.metadata.version(name).split("+")[0]
        if installed != pins[name]:
            raise SystemExit(f"Expected {name}=={pins[name]}, installed {installed}")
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
                str(ROOT / "uv.lock") if core_only else "",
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
                *(CORE if core_only else ["tests"]),
            ],
            cwd=work,
            env=env,
            check=True,
        )
        ids = check_results(work, version, core_only=core_only)
        if args.write_core_ids:
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    "-O",
                    "examples/verify_record_training.py",
                ],
                cwd=work,
                env=env,
                check=True,
            )
            args.write_core_ids.write_text(ids)
        if core_only:
            if ids != args.check_core_ids.read_text():
                raise SystemExit("Core test IDs differ from the full run")
            print("Core test IDs match the full run")


if __name__ == "__main__":
    main()
