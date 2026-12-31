#!/usr/bin/env python3
"""Build the standalone Windows .exe (PyInstaller onefile) for DeepLiveCam-Lite.

The result is a single self-contained executable: Python, PySide6, OpenCV,
onnxruntime (CPU), insightface, bundled ffmpeg/ffprobe, the UI assets and the
small u2netp model.  Large models (inswapper + buffalo_l + enhancers) are NOT
bundled: on first launch the .exe downloads them into a ``models`` folder next
to itself, exactly like the source distribution.

Usage (from a build virtualenv that has requirements + PyInstaller):
    python tools/build_exe.py

Environment:
    FFMPEG_DIR  optional folder containing ffmpeg.exe / ffprobe.exe; otherwise
                they are looked up on PATH and in %%LOCALAPPDATA%%\\ffmpeg.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def find_ffmpeg_dir() -> Path | None:
    candidates: list[Path] = []
    env = os.environ.get("FFMPEG_DIR")
    if env:
        candidates.append(Path(env))
    for exe in ("ffmpeg", "ffprobe"):
        found = shutil.which(exe)
        if found:
            candidates.append(Path(found).parent)
    local = os.environ.get("LOCALAPPDATA", "")
    base = Path(local) / "ffmpeg" if local else None
    if base is not None and base.is_dir():
        for cand in base.rglob("ffmpeg.exe"):
            candidates.append(cand.parent)
    for cand in candidates:
        if (cand / "ffmpeg.exe").is_file() and (cand / "ffprobe.exe").is_file():
            return cand
    return None


def main() -> int:
    ff_dir = find_ffmpeg_dir()
    if ff_dir is None:
        print("ERROR: ffmpeg.exe / ffprobe.exe not found. "
              "Set FFMPEG_DIR or put ffmpeg into PATH.")
        return 1
    u2net = ROOT / "models" / "u2netp.onnx"
    if not u2net.is_file():
        print(f"ERROR: {u2net} is missing (needed for background effects).")
        return 1

    dist_dir = ROOT / "dist"
    work_dir = ROOT / "build_exe"
    dist_dir.mkdir(exist_ok=True)
    work_dir.mkdir(exist_ok=True)

    args = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean", "--onefile", "--console",
        "--name", "DeepLiveCam-Lite",
        "--distpath", str(dist_dir),
        "--workpath", str(work_dir),
        "--specpath", str(work_dir),
        "--paths", str(ROOT),
        "--add-data", f"{ROOT / 'assets'};assets",
        "--add-data", f"{ROOT / 'locales'};locales",
        "--add-data", f"{u2net};models",
        "--add-data", f"{ff_dir / 'ffmpeg.exe'};ffmpeg",
        "--add-data", f"{ff_dir / 'ffprobe.exe'};ffmpeg",
        "--collect-all", "insightface",
        "--collect-submodules", "modules",
        "--exclude-module", "torch",
        "--exclude-module", "tensorflow",
        "--exclude-module", "keras",
        "--exclude-module", "jax",
        "--exclude-module", "jaxlib",
        "--exclude-module", "opennsfw2",
        "--exclude-module", "matplotlib",
        "--exclude-module", "tkinter",
        "--exclude-module", "_tkinter",
        "--exclude-module", "pytest",
        "--exclude-module", "IPython",
        str(ROOT / "run.py"),
    ]
    print(f"ffmpeg dir: {ff_dir}")
    print("Running PyInstaller (onefile) ...")
    code = subprocess.call(args, cwd=str(ROOT))
    if code != 0:
        print("PyInstaller failed with exit code", code)
        return code

    exe = dist_dir / "DeepLiveCam-Lite.exe"
    if not exe.is_file():
        print("ERROR: DeepLiveCam-Lite.exe was not produced")
        return 1
    size = exe.stat().st_size
    print(f"OK: {exe}  ({size / 1024 ** 2:.1f} MB)")
    if size > 2 * 1024 ** 3:
        print("ERROR: exe exceeds the 2 GB GitHub release asset limit")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
