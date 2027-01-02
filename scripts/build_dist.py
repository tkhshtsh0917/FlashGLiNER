"""Build the sdist and its wheel from a clean allowlist, then verify both."""

import gzip
import hashlib
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from pathlib import Path

EPOCH = 1580601600
ROOT = Path(__file__).resolve().parents[1]
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
STEM = f"flashgliner-{VERSION}"
MODULES = {
    f"flashgliner/{name}.py"
    for name in (
        "__init__",
        "harness",
        "diagnostics",
        "fast_records",
        "fast_decode",
        "fast_relations",
        "record_cache",
        "checkpointing/__init__",
        "checkpointing/_auxiliary",
        "checkpointing/_inputs",
        "checkpointing/policy",
        "checkpointing/trainer",
    )
}
TESTS = {
    f"tests/{name}.py"
    for name in (
        "conftest",
        "test_public_api",
        "test_inference_safety",
        "test_record_ownership",
        "test_extraction",
        "test_deberta",
        "test_training",
        "test_record_training",
        "checkpointing/__init__",
        "checkpointing/conftest",
        "checkpointing/test_auxiliary",
        "checkpointing/test_inputs",
        "checkpointing/test_supervision",
        "checkpointing/test_loop",
        "checkpointing/test_policy",
        "checkpointing/test_resume",
        "checkpointing/test_safety",
        "checkpointing/test_training",
    )
}
EXAMPLES = {"examples/verify_inference.py", "examples/verify_record_training.py"}
LICENSES = {"LICENSE", "LICENSE-gliner2"}
SOURCE = (
    MODULES
    | EXAMPLES
    | TESTS
    | LICENSES
    | {"pyproject.toml", "README.md", "MANIFEST.in", "CHANGELOG.md"}
)


def check_members(found, expected):
    if len(found) != len(expected) or set(found) != expected:
        raise ValueError(
            f"Duplicate or unexpected archive members: {set(found) ^ expected}"
        )


def check_content(name, content):
    if content != (ROOT / name).read_bytes():
        raise ValueError(f"Content differs from the source tree: {name}")


def normalize_sdist(source, destination):
    """Discard local account names, file times and extended tar metadata."""
    with (
        tarfile.open(source, "r:gz") as original,
        destination.open("wb") as raw,
        gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as stream,
        tarfile.open(fileobj=stream, mode="w", format=tarfile.USTAR_FORMAT) as archive,
    ):
        for member in original:
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"Unsupported tar entry: {member.name}")
            entry = tarfile.TarInfo(member.name)
            entry.type = member.type
            entry.mode = 0o755 if member.isdir() else 0o644
            entry.mtime = EPOCH
            entry.size = member.size
            archive.addfile(
                entry, original.extractfile(member) if member.isfile() else None
            )


def check_sdist(path):
    with path.open("rb") as stream:
        if stream.read(8) != bytes.fromhex("1f 8b 08 00 00 00 00 00"):
            raise ValueError("Unexpected gzip header")
    prefix = f"{STEM}/"
    generated = {"PKG-INFO", "setup.cfg", "flashgliner.egg-info/SOURCES.txt"}
    dirs = {
        STEM,
        prefix + "examples",
        prefix + "flashgliner",
        prefix + "tests",
        prefix + "tests/checkpointing",
        prefix + "flashgliner/checkpointing",
        prefix + "flashgliner.egg-info",
    }
    with tarfile.open(path) as archive:
        files = []
        for member in archive:
            if (
                member.uid
                or member.gid
                or member.uname
                or member.gname
                or member.pax_headers
                or member.mtime != EPOCH
                or member.linkname
            ):
                raise ValueError(f"Unexpected tar metadata: {member.name}")
            if member.isdir() and member.name in dirs:
                continue
            if not member.isfile() or not member.name.startswith(prefix):
                raise ValueError(f"Invalid source member: {member.name}")
            files.append(member.name.removeprefix(prefix))
        check_members(files, SOURCE | generated)
        for name in SOURCE:
            check_content(name, archive.extractfile(prefix + name).read())


def check_wheel(path):
    info = f"{STEM}.dist-info/"
    expected = MODULES | {
        info + name for name in ("METADATA", "RECORD", "WHEEL", "top_level.txt")
    }
    with zipfile.ZipFile(path) as archive:
        if archive.comment or any(
            entry.extra or entry.comment for entry in archive.infolist()
        ):
            raise ValueError("Unexpected zip metadata")
        check_members(
            archive.namelist(), expected | {info + "licenses/" + n for n in LICENSES}
        )
        for entry in archive.infolist():
            if stat.S_ISLNK(entry.external_attr >> 16):
                raise ValueError(f"Wheel contains a symbolic link: {entry.filename}")
        for name in MODULES:
            check_content(name, archive.read(name))
        for name in LICENSES:
            check_content(name, archive.read(info + "licenses/" + name))


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tree, output = Path(tmp) / "source", Path(tmp) / "output"
        for name in sorted(SOURCE):
            src = ROOT / name
            if not src.is_file() or src.resolve() != src:
                raise ValueError(f"Expected a regular source file: {name}")
            (tree / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, tree / name)

        def build(*options):
            subprocess.run(
                ["uv", "build", "--python", sys.executable, *options],
                cwd=tree,
                check=True,
                env={**os.environ, "SOURCE_DATE_EPOCH": str(EPOCH)},
            )

        raw = Path(tmp) / "raw"
        output.mkdir()
        build("--sdist", "--out-dir", str(raw))
        sdist = output / f"{STEM}.tar.gz"
        normalize_sdist(raw / sdist.name, sdist)
        check_sdist(sdist)
        build("--wheel", "--out-dir", str(output), str(sdist))
        wheel = output / f"{STEM}-py3-none-any.whl"
        check_wheel(wheel)
        dist = ROOT / "dist"
        dist.mkdir(exist_ok=True)
        hashes = []
        for path in (sdist, wheel):
            shutil.copyfile(path, dist / path.name)
            hashes.append(
                f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}"
            )
        (dist / "SHA256SUMS").write_text("\n".join(hashes) + "\n")
        print("\n".join(hashes))


if __name__ == "__main__":
    main()
