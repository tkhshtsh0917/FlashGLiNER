"""Resolve every extra combination from the wheel for Linux without installing CUDA."""

import subprocess
import sys
import tomllib
import zipfile
from email.parser import BytesParser
from itertools import combinations

from build_dist import ROOT, STEM

EXTRAS = ("train", "fa2", "flashdeberta", "disentangled-flash")


def resolve(wheel, version, torch, transformers, extras):
    suffix = f"[{','.join(extras)}]" if extras else ""
    requirements = (
        f"flashgliner{suffix} @ {wheel.as_uri()}\n"
        f"gliner2=={version}\ntorch=={torch}\ntransformers=={transformers}\n"
    )
    result = subprocess.run(
        [
            "uv",
            "pip",
            "compile",
            "--quiet",
            "--no-build",
            "--no-annotate",
            "--no-header",
            "--python-version",
            "3.12",
            "--python-platform",
            "x86_64-manylinux_2_39",
            "-",
        ],
        input=requirements,
        capture_output=True,
        text=True,
    )
    label = f"GLiNER2 {version}, torch {torch}, transformers {transformers}, {suffix or 'base'}"
    if result.returncode:
        raise SystemExit(f"{label}\n{result.stderr}")
    packages = dict(
        line.split("==", 1) for line in result.stdout.splitlines() if "==" in line
    )
    required = {"gliner2", "torch", "transformers", "peft"}
    forbidden = {"flash-attn"}
    for name in ("flashdeberta", "disentangled-flash"):
        (required if name in extras else forbidden).add(name)
    if "train" in extras:
        required.update(("sentencepiece", "protobuf"))
    if "fa2" in extras:
        required.add("kernels")
    elif transformers == "5.22.1":
        # Later Transformers versions install kernels even without the extra.
        forbidden.add("kernels")
    if missing := required - packages.keys():
        raise SystemExit(f"{label} missing {sorted(missing)}")
    if unexpected := forbidden & packages.keys():
        raise SystemExit(f"{label} unexpectedly pulled in {sorted(unexpected)}")
    return packages


def main(version):
    wheel = ROOT / "dist" / f"{STEM}-py3-none-any.whl"
    with zipfile.ZipFile(wheel) as archive:
        metadata = BytesParser().parsebytes(archive.read(f"{STEM}.dist-info/METADATA"))
    if set(metadata.get_all("Provides-Extra", [])) != set(EXTRAS):
        raise SystemExit("Wheel extras changed. Update the resolution checks.")
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    pins = {pkg["name"]: pkg["version"] for pkg in lock["package"]}
    for torch, transformers in (
        ("2.14.1", "5.22.1"),
        (pins["torch"], pins["transformers"]),
    ):
        count = 0
        kernels = set()
        for size in range(len(EXTRAS) + 1):
            for extras in combinations(EXTRAS, size):
                packages = resolve(wheel, version, torch, transformers, extras)
                if "fa2" in extras:
                    kernels.add(packages["kernels"])
                count += 1
        print(
            f"GLiNER2 {version}, torch {torch}, transformers {transformers}, "
            f"kernels {sorted(kernels)}: {count} combinations resolved"
        )


if __name__ == "__main__":
    main(sys.argv[1])
