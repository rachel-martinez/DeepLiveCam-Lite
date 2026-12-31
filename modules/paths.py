"""Shared path constants for the Deep-Live-Cam project.

In a frozen (PyInstaller) build ``ROOT_DIR`` is the folder of the .exe so
models, switch_states.json and other downloaded files persist next to it,
while ``BUNDLE_DIR`` points at the extraction folder that holds bundled
resources (locales, backgrounds, the small u2netp model, ffmpeg).
"""

import os
import sys

FROZEN = bool(getattr(sys, "frozen", False))

if FROZEN:
    ROOT_DIR = os.path.dirname(os.path.abspath(sys.executable))
    BUNDLE_DIR = getattr(sys, "_MEIPASS", ROOT_DIR)
else:
    ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    BUNDLE_DIR = ROOT_DIR

MODELS_DIR = os.path.join(ROOT_DIR, "models")
BUNDLED_MODELS_DIR = os.path.join(BUNDLE_DIR, "models")


def bundled_path(*parts: str) -> str:
    """Path to a bundled resource (project root when not frozen)."""
    return os.path.join(BUNDLE_DIR, *parts)


def find_model(name: str) -> str:
    """Prefer a model next to the exe / project, fall back to the bundled copy."""
    local = os.path.join(MODELS_DIR, *name.split("/"))
    if os.path.isfile(local):
        return local
    return os.path.join(BUNDLED_MODELS_DIR, *name.split("/"))
