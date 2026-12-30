#!/usr/bin/env python3
"""Build the lightweight shareable release archive (kept well under 2 GB).

The archive contains the source tree plus the essential models so the app
works straight away for image/video swaps and Live mode.  Heavy optional
enhancers (gfpgan-1024.onnx, GPEN-BFR-512.onnx) are left out on purpose —
Deep-Live-Cam downloads them on demand when they are selected.

Usage:
    python tools/build_release.py
"""

from __future__ import annotations

import os
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
MAX_BYTES = 2 * 1024 ** 3  # 2 GB hard ceiling

INCLUDE_MODELS = (
    "inswapper_128_fp16.onnx",
    "GPEN-BFR-256.onnx",
    "u2netp.onnx",
    "buffalo_l/buffalo_l/1k3d68.onnx",
    "buffalo_l/buffalo_l/2d106det.onnx",
    "buffalo_l/buffalo_l/det_10g.onnx",
    "buffalo_l/buffalo_l/genderage.onnx",
    "buffalo_l/buffalo_l/w600k_r50.onnx",
)

EXCLUDE_DIRS = {
    ".git", ".idea", ".vscode", ".claude", ".tmp", "venv", ".venv", "env",
    "tf_env", "dist", "media", "models", "__pycache__", "workflow", "gfpgan",
    "faceswap", "temp",
}
EXCLUDE_FILES = {"switch_states.json", "output.png", "install.bat"}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".log", ".onnx", ".mp4", ".mkv", ".part", ".zip"}


def read_version() -> str:
    text = (ROOT / "modules" / "metadata.py").read_text(encoding="utf-8")
    match = re.search(r"version\s*=\s*['\"]([^'\"]+)['\"]", text)
    return match.group(1) if match else "0.0.0"


def source_files():
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDE_DIRS)
        for name in sorted(filenames):
            path = Path(dirpath) / name
            rel = path.relative_to(ROOT)
            if name in EXCLUDE_FILES or path.suffix.lower() in EXCLUDE_SUFFIXES:
                continue
            yield path, rel.as_posix()


def main() -> int:
    version = read_version()
    DIST.mkdir(exist_ok=True)
    zip_path = DIST / f"DeepLiveCam-Lite-{version}.zip"

    entries: list[tuple[Path, str, int]] = []  # (source, arcname, compress_type)
    for path, rel in source_files():
        entries.append((path, rel, zipfile.ZIP_DEFLATED))

    missing: list[str] = []
    for rel in INCLUDE_MODELS:
        path = ROOT / "models" / Path(*rel.split("/"))
        if path.is_file():
            # ONNX files are already dense: store them to keep the build fast.
            entries.append((path, f"models/{rel}", zipfile.ZIP_STORED))
        else:
            missing.append(rel)

    instructions = ROOT / "models" / "instructions.txt"
    if instructions.is_file():
        entries.append((instructions, "models/instructions.txt", zipfile.ZIP_DEFLATED))

    print(f"Building {zip_path.name} ...")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
        for src, arcname, ctype in entries:
            zf.write(src, arcname, compress_type=ctype)

    total = zip_path.stat().st_size
    print(f"  files: {len(entries)}")
    print(f"  size : {total / 1024 ** 2:.1f} MB ({total / 1024 ** 3:.2f} GB)")
    if missing:
        print("  note : models not found locally, skipped: " + ", ".join(missing))
    if total > MAX_BYTES:
        print("ERROR: archive exceeds the 2 GB limit!", file=sys.stderr)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
