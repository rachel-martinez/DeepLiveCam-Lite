"""Lightweight webcam effects applied to processed BGR frames.

All functions are safe to call from the live preview worker. The expensive
background segmentation model is loaded lazily and only when enabled.
"""

from __future__ import annotations

import os

import cv2
import numpy as np

_DEFAULTS = {
    "enabled": True,
    "filter": "none",
    "blur_bg": False,
    "blur_strength": 18,
    "blur_all": False,
    "blur_all_strength": 12,
    "brightness": 0,
    "contrast": 0,
    "saturation": 0,
    "vignette": False,
    "grain": 0,
    "pixelate": False,
    "cartoon": False,
}
DEFAULTS = dict(_DEFAULTS)
FILTER_NAMES = ("none", "bw", "sepia", "cool", "warm", "neon", "invert")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODEL_PATH = os.path.join(_ROOT, "models", "u2netp.onnx")

_session = None
_session_failed = False
_vignette_cache: dict[tuple[int, int], np.ndarray] = {}

_SEPIA = np.array([
    [0.189, 0.769, 0.393],
    [0.168, 0.686, 0.349],
    [0.131, 0.534, 0.272],
], np.float32)
_COOL = np.array([
    [1.12, 1.00, 1.00],
    [1.00, 1.06, 1.00],
    [1.00, 1.00, 0.86],
], np.float32)
_WARM = np.array([
    [0.90, 1.00, 1.00],
    [1.00, 1.02, 1.00],
    [1.00, 1.00, 1.14],
], np.float32)
_NEON = np.array([
    [1.05, 0.95, 1.18],
    [0.95, 1.20, 1.10],
    [1.22, 1.08, 1.05],
], np.float32)

_FILTER_MATRICES = {"sepia": _SEPIA, "cool": _COOL, "warm": _WARM, "neon": _NEON}


def model_available() -> bool:
    return os.path.isfile(_MODEL_PATH) and not _session_failed


def _get_session():
    global _session, _session_failed
    if _session is not None or _session_failed:
        return _session
    try:
        import onnxruntime as ort

        providers = ["CPUExecutionProvider"]
        try:
            from modules import globals as g

            if "CUDAExecutionProvider" in (g.execution_providers or []):
                providers.insert(0, "CUDAExecutionProvider")
        except Exception:
            pass
        _session = ort.InferenceSession(_MODEL_PATH, providers=providers)
    except Exception as exc:  # model missing/corrupt – effects still work
        print(f"[webcam_effects] background blur unavailable: {exc}")
        _session_failed = True
    return _session


def _segment(frame: np.ndarray) -> np.ndarray | None:
    sess = _get_session()
    if sess is None:
        return None
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (320, 320), interpolation=cv2.INTER_AREA)
    blob = small[:, :, ::-1].astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))[None, ...]
    out = sess.run(None, {sess.get_inputs()[0].name: blob})[0][0, 0]
    mask = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
    lo, hi = float(mask.min()), float(mask.max())
    if hi - lo > 1e-5:
        mask = (mask - lo) / (hi - lo)
    else:
        mask = np.ones_like(mask)
    mask = cv2.GaussianBlur(mask, (0, 0), 3)
    return np.clip(mask, 0.0, 1.0)


def _blur_background(frame: np.ndarray, strength: int) -> np.ndarray:
    mask = _segment(frame)
    if mask is None:
        return frame
    ksize = max(3, (int(strength) | 1))
    background = cv2.GaussianBlur(frame, (ksize, ksize), 0)
    m = mask[..., None]
    return (
        frame.astype(np.float32) * m + background.astype(np.float32) * (1.0 - m)
    ).astype(np.uint8)


def _blur_all(frame: np.ndarray, strength: int) -> np.ndarray:
    ksize = max(3, (int(strength) | 1))
    return cv2.GaussianBlur(frame, (ksize, ksize), 0)


def _apply_filter(frame: np.ndarray, name: str) -> np.ndarray:
    if name == "none":
        return frame
    if name == "bw":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if name == "invert":
        return cv2.bitwise_not(frame)
    matrix = _FILTER_MATRICES.get(name)
    if matrix is None:
        return frame
    return np.clip(frame.astype(np.float32) @ matrix.T, 0, 255).astype(np.uint8)


def _adjust(frame: np.ndarray, brightness: int, contrast: int, saturation: int) -> np.ndarray:
    if brightness or contrast:
        alpha = max(0.1, 1.0 + float(contrast) / 100.0)
        frame = cv2.convertScaleAbs(frame, alpha=alpha, beta=float(brightness))
    if saturation:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.0 + float(saturation) / 100.0), 0, 255)
        frame = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return frame


def _pixelate(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (max(1, w // 10), max(1, h // 10)), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def _cartoon(frame: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 7)
    edges = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 9, 3
    )
    color = cv2.bilateralFilter(frame, 7, 60, 60)
    return cv2.bitwise_and(color, color, mask=edges)


def _vignette(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    key = (w, h)
    mask = _vignette_cache.get(key)
    if mask is None:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        yy /= max(1, h - 1)
        xx /= max(1, w - 1)
        dist = np.sqrt((xx - 0.5) ** 2 + (yy - 0.5) ** 2) / 0.7071
        mask = np.clip(1.0 - 0.55 * dist**2, 0.35, 1.0).astype(np.float32)
        _vignette_cache.clear()
        _vignette_cache[key] = mask
    return (frame.astype(np.float32) * mask[..., None]).astype(np.uint8)


def _grain(frame: np.ndarray, amount: int) -> np.ndarray:
    noise = np.random.normal(0, float(amount), frame.shape).astype(np.float32)
    return np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def apply(frame: np.ndarray, settings: dict | None = None) -> np.ndarray:
    """Return a frame with the selected effects. Input is never modified."""
    cfg = dict(DEFAULTS)
    if settings:
        cfg.update(settings)
    if not cfg.get("enabled", True):
        return frame

    active = (
        cfg.get("blur_bg")
        or cfg.get("blur_all")
        or cfg.get("filter", "none") != "none"
        or cfg.get("brightness")
        or cfg.get("contrast")
        or cfg.get("saturation")
        or cfg.get("vignette")
        or cfg.get("grain")
        or cfg.get("pixelate")
        or cfg.get("cartoon")
    )
    if not active:
        return frame

    out = frame
    # Face swap results should stay sharp: only the background is blurred.
    if cfg.get("blur_bg"):
        out = _blur_background(out, int(cfg.get("blur_strength", 18)))
    out = _apply_filter(out, cfg.get("filter", "none"))
    out = _adjust(
        out,
        int(cfg.get("brightness", 0)),
        int(cfg.get("contrast", 0)),
        int(cfg.get("saturation", 0)),
    )
    if cfg.get("pixelate"):
        out = _pixelate(out)
    if cfg.get("cartoon"):
        out = _cartoon(out)
    if cfg.get("blur_all"):
        out = _blur_all(out, int(cfg.get("blur_all_strength", 12)))
    if cfg.get("vignette"):
        out = _vignette(out)
    if cfg.get("grain"):
        out = _grain(out, int(cfg.get("grain", 0)))
    return out
