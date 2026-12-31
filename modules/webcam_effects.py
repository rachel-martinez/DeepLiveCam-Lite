"""Webcam effects applied to processed BGR frames.

Includes colour filters, adjustments, background blur (u2netp), a built-in
chroma key (green / blue / custom colour) with spill suppression, and
background replacement with a chosen picture, a solid colour or a blur.

All functions are safe to call from the live preview worker. The expensive
segmentation model is loaded lazily and only when enabled; keyed backgrounds
are resized once per frame size and cached.
"""

from __future__ import annotations

import math
import os
import time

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
    # Chroma key
    "chroma_key": False,
    "chroma_color": "green",       # green | blue | custom
    "chroma_custom": "#00ff00",    # RGB hex for chroma_color == "custom"
    "chroma_similarity": 45,       # 0-100: how much of the key colour is removed
    "chroma_smoothness": 15,       # 0-100: edge feathering
    "chroma_spill": 55,            # 0-100: colour spill suppression
    # Background replacement
    "replace_bg": "none",          # none | blur | image | color
    "bg_image": "",                # picture path for replace_bg == "image"
    "bg_fit": "cover",             # cover | stretch
    "bg_color": "#1b2a4a",         # colour for replace_bg == "color"
    # Fun face masks (drawn on the detected face in Live mode)
    "mask": "none",                # none | dog | cat | crown | glasses | mustache | clown | heart_eyes | halo
    # Experimental
    "laser_eyes": False,
    "laser_intensity": 100,        # 20-200: beam brightness / thickness
    "laser_color": "#ff2020",
    "laser_aim_mode": "camera",    # camera (converge into the aim point) | fan (sideways)
    "laser_aim_x": 0,              # -100..100: aim point offset from the frame centre
    "laser_aim_y": 0,
    # Experimental: thunderstorm
    "thunderstorm": False,
    "storm_interval": 5,           # seconds between lightning strikes
    "storm_intensity": 100,        # 30-150: flash brightness
}
DEFAULTS = dict(_DEFAULTS)
FILTER_NAMES = ("none", "bw", "sepia", "cool", "warm", "neon", "invert")

try:
    from modules.paths import find_model as _find_model
    _MODEL_PATH = _find_model("u2netp.onnx")
except Exception:  # pragma: no cover - fallback for odd import setups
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


# ─── chroma key ──────────────────────────────────────────────────────────


def hex_to_bgr(value: str, default: tuple[int, int, int] = (0, 255, 0)) -> tuple[int, int, int]:
    """'#rrggbb' (RGB hex) → BGR tuple. Falls back to ``default``."""
    try:
        text = str(value).strip().lstrip("#")
        if len(text) == 6:
            return (int(text[4:6], 16), int(text[2:4], 16), int(text[0:2], 16))
    except (TypeError, ValueError):
        pass
    return default


def _key_bgr(cfg: dict) -> tuple[int, int, int]:
    colour = cfg.get("chroma_color", "green")
    if colour == "blue":
        return (255, 0, 0)
    if colour == "custom":
        return hex_to_bgr(cfg.get("chroma_custom", "#00ff00"))
    return (0, 255, 0)


def _key_rule(cfg: dict) -> str:
    """Which channel must dominate for the key colour: green | blue | red."""
    b, g, r = _key_bgr(cfg)
    if g >= r and g >= b:
        return "green"
    if b >= r and b >= g:
        return "blue"
    return "red"


def _chroma_alpha(frame: np.ndarray, cfg: dict) -> np.ndarray:
    """Foreground alpha for chroma keying: 1 = person, 0 = key colour.

    Uses the lighting-invariant *channel excess* (key channel minus the
    strongest other channel, normalised by the brightest channel) instead of
    a plain HSV hue window.  Shadows on the green screen stay keyed out (the
    ratio does not change with brightness) while green reflections on hair or
    clothes are kept — the old hue window punched holes in exactly those
    areas.  A small morphological open/close cleans specks and pinholes, and
    the feathered matte is choked slightly so no green fringe survives.
    All per-pixel work stays on single-channel ``cv2`` ops, so it fits a
    live 30 fps pipeline.
    """
    rule = _key_rule(cfg)
    b, g, r = cv2.split(frame)
    if rule == "blue":
        dominant, other = b, cv2.max(r, g)
    elif rule == "red":
        dominant, other = r, cv2.max(g, b)
    else:
        dominant, other = g, cv2.max(r, b)
    excess = cv2.subtract(dominant, other)  # uint8, saturates at 0
    brightest = cv2.max(cv2.max(b, g), r).astype(np.float32)
    np.maximum(brightest, 1.0, out=brightest)
    excess_norm = cv2.divide(excess.astype(np.float32), brightest, scale=255.0)

    sim = float(cfg.get("chroma_similarity", 45))
    smooth = float(cfg.get("chroma_smoothness", 15))
    lo = max(20.0, 185.0 - sim * 1.45)   # sim 45 -> ~120, sim 100 -> ~40
    hi = lo + 12.0 + smooth * 1.2        # soft ramp width
    soft = (1.0 - np.clip((excess_norm - lo) / max(hi - lo, 1.0), 0.0, 1.0)).astype(np.float32)

    # Border-connected flood fill: only key-coloured areas connected to the
    # frame border are treated as real background.  Key-coloured patches
    # enclosed inside the person (hair sheen, clothes, skin in coloured light,
    # similar hues) are forced fully opaque — the matte can no longer eat the
    # face or the clothes.
    h, w = soft.shape[:2]
    candidate = (excess_norm >= lo).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, 8)
    outer = np.zeros((h, w), np.uint8)
    for label in range(1, num):
        x, y, bw, bh, _area = stats[label]
        if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
            outer[labels == label] = 1
    alpha = np.where(outer > 0, soft, 1.0).astype(np.float32)

    m = cv2.compare(alpha, 0.5, cv2.CMP_GT)  # 0/255 mask
    k3 = np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k3)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k3)
    alpha = m.astype(np.float32) * (1.0 / 255.0)
    if smooth > 0:
        k = int(max(3, (int(1 + smooth * 0.12) | 1)))
        alpha = cv2.GaussianBlur(alpha, (k, k), 0)
        # Choke the matte a little so the key colour fringe is cut away.
        alpha = np.clip((alpha - 0.12) / 0.88, 0.0, 1.0).astype(np.float32)
    return alpha


def _suppress_spill(frame: np.ndarray, cfg: dict) -> np.ndarray:
    """Remove the key colour's cast from the subject (green/blue/red spill)."""
    strength = int(cfg.get("chroma_spill", 55))
    if strength <= 0:
        return frame
    amount = strength / 100.0
    rule = _key_rule(cfg)
    b, g, r = cv2.split(frame)
    if rule == "blue":
        excess = cv2.subtract(b, cv2.max(r, g))
        b = cv2.subtract(b, cv2.multiply(excess, amount))
    elif rule == "red":
        excess = cv2.subtract(r, cv2.max(g, b))
        r = cv2.subtract(r, cv2.multiply(excess, amount))
    else:
        excess = cv2.subtract(g, cv2.max(r, b))
        g = cv2.subtract(g, cv2.multiply(excess, amount))
    return cv2.merge((b, g, r))


# ─── background replacement ─────────────────────────────────────────────

_bg_cache: dict = {"key": None, "img": None, "sized": {}}


def _load_bg_image(path: str) -> np.ndarray | None:
    if not path or not os.path.isfile(path):
        return None
    try:
        stamp = os.path.getmtime(path)
    except OSError:
        return None
    key = (path, stamp)
    if _bg_cache["key"] != key:
        img = None
        try:
            from modules import imread_unicode
            img = imread_unicode(path)
        except Exception:
            img = cv2.imread(path, cv2.IMREAD_COLOR)
        _bg_cache.update(key=key, img=img, sized={})
    return _bg_cache["img"]


def fit_image(img: np.ndarray, w: int, h: int, fit: str = "cover") -> np.ndarray:
    """Resize a background image to (w, h): stretch it or cover-crop it."""
    if fit == "stretch":
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    ih, iw = img.shape[:2]
    scale = max(w / float(iw), h / float(ih))
    nw, nh = max(w, int(round(iw * scale))), max(h, int(round(ih * scale)))
    resized = cv2.resize(
        img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    )
    x0 = (nw - w) // 2
    y0 = (nh - h) // 2
    return np.ascontiguousarray(resized[y0:y0 + h, x0:x0 + w])


def _get_background(w: int, h: int, cfg: dict) -> np.ndarray | None:
    mode = cfg.get("replace_bg", "none")
    if mode == "image":
        img = _load_bg_image(cfg.get("bg_image", ""))
        if img is None:
            return None
        fit = cfg.get("bg_fit", "cover")
        key = (id(img), w, h, fit)
        sized = _bg_cache["sized"]
        if key not in sized:
            if len(sized) > 6:
                sized.clear()
            sized[key] = fit_image(img, w, h, fit)
        return sized[key]
    if mode == "color":
        colour = hex_to_bgr(cfg.get("bg_color", "#1b2a4a"), (74, 42, 27))
        return np.full((h, w, 3), colour, np.uint8)
    return None


def _composite(frame: np.ndarray, alpha: np.ndarray, cfg: dict) -> np.ndarray:
    """Put ``frame`` (alpha=1) over the selected background (alpha=0)."""
    mode = cfg.get("replace_bg", "none")
    h, w = frame.shape[:2]
    bg = None
    if mode == "blur":
        k = max(3, int(cfg.get("blur_strength", 18)) | 1)
        bg = cv2.GaussianBlur(frame, (k, k), 0)
    elif mode in ("image", "color"):
        bg = _get_background(w, h, cfg)
    if bg is None:
        # No background picked yet: show the keyed-out area as neutral dark.
        bg = np.full((h, w, 3), 24, np.uint8)
    alpha = np.ascontiguousarray(alpha, dtype=np.float32)
    return cv2.blendLinear(frame, bg, alpha, 1.0 - alpha)


def _laser_eyes(frame: np.ndarray, eyes, cfg: dict, t: float | None = None) -> np.ndarray:
    """Experimental: glowing laser beams shot from the eyes.

    ``laser_aim_mode`` selects where the beams go: ``"camera"`` (default)
    makes both beams converge into the aim point — the centre of the frame,
    i.e. straight into the camera — while ``"fan"`` shoots them sideways.
    ``laser_aim_x`` / ``laser_aim_y`` (-100..100) move the aim point across
    the frame, so the gaze can be steered.  Beams flicker slightly and are
    built in three additive layers: wide soft glow, tight bright beam and a
    white-hot core.  Returns a new frame; the input is not modified.
    """
    try:
        pts = [(float(x), float(y)) for x, y in (eyes or [])[:8]]
    except (TypeError, ValueError):
        return frame
    if len(pts) < 2:
        return frame
    power = int(cfg.get("laser_intensity", 100))
    if power <= 0:
        return frame

    h, w = frame.shape[:2]
    unit = (w + h) / 2.0
    bgr = hex_to_bgr(cfg.get("laser_color", "#ff2020"), (36, 32, 255))
    if t is None:
        t = time.time()
    mode = str(cfg.get("laser_aim_mode", "camera"))
    aim_x = float(cfg.get("laser_aim_x", 0) or 0)
    aim_y = float(cfg.get("laser_aim_y", 0) or 0)
    aim = (
        int(round(min(max(w * (0.5 + aim_x / 200.0), 0.0), float(w - 1)))),
        int(round(min(max(h * (0.5 + aim_y / 200.0), 0.0), float(h - 1)))),
    )

    beams = []
    for i in range(0, len(pts) - 1, 2):
        a, b = pts[i], pts[i + 1]
        mid_x = (a[0] + b[0]) / 2.0
        mid_y = (a[1] + b[1]) / 2.0
        eye_dist = max(10.0, math.hypot(a[0] - b[0], a[1] - b[1]))
        for ex, ey in (a, b):
            if mode == "fan":
                dx, dy = ex - mid_x, ey - mid_y
                n = math.hypot(dx, dy) or 1.0
                dx, dy = dx / n, dy / n + 0.16  # fan out, slightly downwards
                n2 = math.hypot(dx, dy) or 1.0
                end = (
                    int(round(ex + dx / n2 * unit * 1.5)),
                    int(round(ey + dy / n2 * unit * 1.5)),
                )
            else:
                end = aim
            beams.append((int(round(ex)), int(round(ey)), end, eye_dist))
    if not beams:
        return frame

    eye_dist = beams[0][3]
    flicker = 0.84 + 0.16 * math.sin(t * 43.0)
    k = min(1.25, (power / 100.0) * flicker)

    def _col(scale: float):
        return tuple(int(min(255, c * scale)) for c in bgr)

    # 1) wide soft glow around the beams, the eyes and the aim impact
    glow = np.zeros_like(frame)
    for ex, ey, end, ed in beams:
        cv2.line(glow, (ex, ey), end, _col(0.55 * k), max(3, int(ed * 0.7)), cv2.LINE_AA)
        cv2.circle(glow, (ex, ey), max(3, int(ed * 0.45)), _col(0.65 * k), -1, cv2.LINE_AA)
    if mode != "fan":
        cv2.circle(glow, aim, max(4, int(eye_dist * 0.9)), _col(0.75 * k), -1, cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (0, 0), max(2.0, eye_dist * 0.14))
    out = cv2.add(frame, glow)

    # 2) tight bright beam
    mid = np.zeros_like(frame)
    for ex, ey, end, ed in beams:
        cv2.line(mid, (ex, ey), end, _col(0.95 * k), max(2, int(ed * 0.16)), cv2.LINE_AA)
    if mode != "fan":
        cv2.circle(mid, aim, max(2, int(eye_dist * 0.34)), _col(1.0 * k), -1, cv2.LINE_AA)
    mid = cv2.GaussianBlur(mid, (0, 0), 1.6)
    out = cv2.add(out, mid)

    # 3) white-hot core
    core = np.zeros_like(frame)
    for ex, ey, end, ed in beams:
        cv2.line(core, (ex, ey), end, (255, 255, 255), max(1, int(ed * 0.055)), cv2.LINE_AA)
    if mode != "fan":
        cv2.circle(core, aim, max(1, int(eye_dist * 0.12)), (255, 255, 255), -1, cv2.LINE_AA)
    out = cv2.add(out, core)
    return out


# ─── fun face masks ──────────────────────────────────────────────────────

MASK_NAMES = (
    "none", "dog", "cat", "crown", "glasses", "mustache", "clown",
    "heart_eyes", "halo",
)


def _face_geometry(face: dict):
    """Extract drawing anchors (eyes, nose, mouth, bbox) from a face dict."""
    if not isinstance(face, dict):
        return None
    kps = face.get("kps") or []
    if len(kps) < 5:
        return None
    try:
        le = (float(kps[0][0]), float(kps[0][1]))
        re = (float(kps[1][0]), float(kps[1][1]))
        nose = (float(kps[2][0]), float(kps[2][1]))
        ml = (float(kps[3][0]), float(kps[3][1]))
        mr = (float(kps[4][0]), float(kps[4][1]))
    except (TypeError, ValueError, IndexError):
        return None
    bbox = face.get("bbox")
    if bbox is not None and len(bbox) >= 4:
        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    else:
        xs = [le[0], re[0], nose[0], ml[0], mr[0]]
        ys = [le[1], re[1], nose[1], ml[1], mr[1]]
        dx = (max(xs) - min(xs)) or 20.0
        dy = (max(ys) - min(ys)) or 20.0
        x1, x2 = min(xs) - dx * 0.30, max(xs) + dx * 0.30
        y1, y2 = min(ys) - dy * 0.55, max(ys) + dy * 0.55
    w, h = max(8.0, x2 - x1), max(8.0, y2 - y1)
    return {
        "le": le, "re": re, "nose": nose,
        "mouth": ((ml[0] + mr[0]) / 2.0, (ml[1] + mr[1]) / 2.0),
        "x1": x1, "y1": y1, "x2": x2, "y2": y2, "w": w, "h": h,
        "cx": (x1 + x2) / 2.0, "cy": (y1 + y2) / 2.0,
        "eye_d": max(8.0, math.hypot(re[0] - le[0], re[1] - le[1])),
    }


def _draw_one_mask(name: str, g: dict, t: float, ell, poly, line, circle) -> None:
    x1, y1, x2, y2 = g["x1"], g["y1"], g["x2"], g["y2"]
    w, h = g["w"], g["h"]
    cx = g["cx"]
    le, re, nose, mouth = g["le"], g["re"], g["nose"], g["mouth"]
    ed = g["eye_d"]

    if name == "dog":
        ear, ear_dark = (46, 74, 136), (26, 46, 94)
        nose_c, tongue, tongue_dark = (26, 26, 32), (126, 122, 246), (88, 78, 214)
        ew, eh = int(0.20 * w), int(0.52 * h)
        ell(x1 + 0.08 * w, y1 - 0.02 * h, ew, eh, -24, ear)
        ell(x1 + 0.11 * w, y1 + 0.02 * h, ew * 0.55, eh * 0.60, -24, ear_dark)
        ell(x2 - 0.08 * w, y1 - 0.02 * h, ew, eh, 24, ear)
        ell(x2 - 0.11 * w, y1 + 0.02 * h, ew * 0.55, eh * 0.60, 24, ear_dark)
        ell(nose[0], nose[1], 0.16 * w, 0.105 * h, 0, nose_c)
        ell(nose[0] - 0.04 * w, nose[1] - 0.025 * h, 0.045 * w, 0.025 * h, 0, (120, 120, 130))
        sway = math.sin(t * 5.0) * 0.03 * w
        tx, ty = mouth[0] + sway, mouth[1] + 0.15 * h
        ell(tx, ty, 0.12 * w, 0.19 * h, 0, tongue)
        line((tx, ty - 0.10 * h), (tx, ty + 0.08 * h), tongue_dark, 2)
    elif name == "cat":
        ear, inner = (46, 46, 58), (150, 140, 250)
        whisk, nose_c = (235, 235, 235), (120, 110, 250)
        for side in (-1, 1):
            bx = cx + side * 0.32 * w
            tip = (bx + side * 0.14 * w, y1 - 0.36 * h)
            poly([(bx - 0.21 * w, y1 + 0.01 * h), tip, (bx + 0.21 * w, y1 + 0.01 * h)], ear)
            poly([(bx - 0.11 * w, y1 - 0.01 * h),
                  (tip[0], y1 - 0.26 * h),
                  (bx + 0.11 * w, y1 - 0.01 * h)], inner)
        ell(nose[0], nose[1] + 0.01 * h, 0.10 * w, 0.065 * h, 0, nose_c)
        for side in (-1, 1):
            for k in (-1, 0, 1):
                line((nose[0] + side * 0.10 * w, nose[1] + 0.06 * h + k * 0.02 * h),
                     (nose[0] + side * 0.55 * w, nose[1] + k * 0.085 * h), whisk, 2)
    elif name == "crown":
        gold, dark = (36, 198, 250), (12, 128, 190)
        base_y, peak, half = y1 - 0.04 * h, y1 - 0.40 * h, 0.44 * w
        pts = [
            (cx - half, base_y), (cx - half, peak + 0.10 * h),
            (cx - 0.25 * w, base_y - 0.07 * h), (cx - 0.125 * w, peak),
            (cx, base_y - 0.07 * h), (cx + 0.125 * w, peak),
            (cx + 0.25 * w, base_y - 0.07 * h), (cx + half, peak + 0.10 * h),
            (cx + half, base_y),
        ]
        poly(pts, gold)
        for i in range(len(pts) - 1):
            line(pts[i], pts[i + 1], dark, 2)
        circle(cx - 0.125 * w, peak + 0.035 * h, 0.035 * w, (60, 60, 235))
        circle(cx + 0.125 * w, peak + 0.035 * h, 0.035 * w, (235, 150, 50))
        circle(cx, base_y - 0.02 * h, 0.03 * w, (230, 230, 230))
    elif name == "glasses":
        gc, shine = (18, 18, 24), (235, 235, 240)
        ey = (le[1] + re[1]) / 2.0
        top, hh = ey - 0.30 * ed, 0.62 * ed
        lx1, lx2 = le[0] - 0.62 * ed, le[0] + 0.40 * ed
        rx1, rx2 = re[0] - 0.40 * ed, re[0] + 0.62 * ed
        poly([(lx1, top), (lx2, top), (lx2, top + hh), (lx1, top + hh)], gc)
        poly([(rx1, top), (rx2, top), (rx2, top + hh), (rx1, top + hh)], gc)
        poly([(lx2, top), (rx1, top), (rx1, top + 0.16 * ed), (lx2, top + 0.16 * ed)], gc)
        for lx in (lx1, rx1):
            lw = 1.02 * ed
            line((lx + 0.16 * lw, top + 0.44 * hh), (lx + 0.34 * lw, top + 0.14 * hh), shine, 2)
            line((lx + 0.34 * lw, top + 0.44 * hh), (lx + 0.46 * lw, top + 0.24 * hh), shine, 2)
    elif name == "mustache":
        dark, band = (24, 24, 30), (60, 60, 74)
        ell(cx, y1 - 0.14 * h, 0.66 * w, 0.085 * h, 0, dark)      # hat brim
        ell(cx, y1 - 0.34 * h, 0.40 * w, 0.24 * h, 0, dark)       # hat crown
        ell(cx, y1 - 0.20 * h, 0.375 * w, 0.045 * h, 0, band)     # hat band
        ell(nose[0] - 0.17 * w, nose[1] + 0.13 * h, 0.22 * w, 0.075 * h, 16, dark)
        ell(nose[0] + 0.17 * w, nose[1] + 0.13 * h, 0.22 * w, 0.075 * h, -16, dark)
        ell(cx, nose[1] + 0.10 * h, 0.10 * w, 0.055 * h, 0, dark)
    elif name == "clown":
        red, cheek, white = (40, 40, 235), (120, 120, 242), (245, 245, 245)
        hair_cols = [(40, 40, 235), (30, 130, 250), (40, 210, 245),
                     (70, 200, 70), (245, 150, 50), (200, 80, 180)]
        for i in range(9):
            ang = math.radians(190 + i * (160.0 / 8.0))
            hx = cx + math.cos(ang) * 0.58 * w
            hy = (y1 + 0.04 * h) + math.sin(ang) * 0.44 * h
            circle(hx, hy, 0.105 * w, hair_cols[i % len(hair_cols)])
        ell(cx - 0.33 * w, mouth[1] - 0.05 * h, 0.11 * w, 0.075 * h, 0, cheek)
        ell(cx + 0.33 * w, mouth[1] - 0.05 * h, 0.11 * w, 0.075 * h, 0, cheek)
        circle(nose[0], nose[1], 0.17 * w, red)
        ell(nose[0] - 0.055 * w, nose[1] - 0.06 * w, 0.045 * w, 0.035 * h, 0, white)
    elif name == "heart_eyes":
        red, shine = (68, 48, 235), (245, 245, 245)
        s = 0.31 * ed * (1.0 + 0.08 * math.sin(t * 6.0))
        for ex, ey in (le, re):
            pts = []
            for k in range(24):
                a = 2.0 * math.pi * k / 24.0
                hx = 16.0 * math.sin(a) ** 3
                hy = -(13.0 * math.cos(a) - 5.0 * math.cos(2 * a)
                       - 2.0 * math.cos(3 * a) - math.cos(4 * a))
                pts.append((ex + hx * s / 16.0, ey + hy * s / 16.0))
            poly(pts, red)
            circle(ex - 0.30 * s, ey - 0.30 * s, max(1.0, 0.10 * s), shine)
    elif name == "halo":
        gold, light = (60, 208, 250), (200, 240, 255)
        hy = y1 - 0.34 * h
        ell(cx, hy, 0.46 * w, 0.105 * h, 0, gold, max(3, int(0.045 * w)))
        ell(cx, hy, 0.43 * w, 0.085 * h, 0, light, max(1, int(0.016 * w)))


def _draw_mask(frame: np.ndarray, faces, cfg: dict, t: float | None = None) -> np.ndarray:
    """Draw the selected fun mask on every detected face (max 4)."""
    name = str(cfg.get("mask", "none"))
    if name not in MASK_NAMES or name == "none" or not faces:
        return frame
    h, w = frame.shape[:2]
    ov = np.zeros_like(frame)
    mk = np.zeros((h, w), np.uint8)

    def ell(cx, cy, ax, ay, ang=0, col=(255, 255, 255), th=-1):
        c = (int(round(cx)), int(round(cy)))
        a = (max(1, int(round(ax))), max(1, int(round(ay))))
        cv2.ellipse(ov, c, a, ang, 0, 360, col, th, cv2.LINE_AA)
        cv2.ellipse(mk, c, a, ang, 0, 360, 255, th, cv2.LINE_AA)

    def poly(pts, col):
        arr = np.array([(int(round(px)), int(round(py))) for px, py in pts], np.int32)
        cv2.fillPoly(ov, [arr], col, cv2.LINE_AA)
        cv2.fillPoly(mk, [arr], 255, cv2.LINE_AA)

    def line(p1, p2, col, th=2):
        a = (int(round(p1[0])), int(round(p1[1])))
        b = (int(round(p2[0])), int(round(p2[1])))
        cv2.line(ov, a, b, col, th, cv2.LINE_AA)
        cv2.line(mk, a, b, 255, th, cv2.LINE_AA)

    def circle(cx, cy, r, col):
        ell(cx, cy, r, r, 0, col)

    t_val = 0.0 if t is None else float(t)
    for face in faces[:4]:
        geo = _face_geometry(face)
        if geo is not None:
            _draw_one_mask(name, geo, t_val, ell, poly, line, circle)

    alpha = mk.astype(np.float32) * (1.0 / 255.0)
    # Overlay (ov) is opaque where drawn; the original frame stays elsewhere.
    return cv2.blendLinear(frame, ov, 1.0 - alpha, alpha)


_storm_state: dict = {"next": 0.0, "start": -10.0, "poly": None, "branches": [], "seed": 0}


def _make_bolt(rng: np.random.Generator, w: int, h: int):
    """Random branching lightning: main jagged polyline + side branches."""
    top_x = rng.uniform(0.12, 0.88) * w
    end_x = top_x + rng.uniform(-0.28, 0.28) * w
    end_y = rng.uniform(0.60, 0.94) * h
    steps = 14
    pts = []
    for i in range(steps + 1):
        f = i / steps
        px = top_x * (1 - f) + end_x * f + rng.uniform(-0.055, 0.055) * w
        py = end_y * f
        pts.append((px, py))
    poly = np.array(pts, np.int32).reshape(-1, 1, 2)
    branches = []
    for _ in range(int(rng.integers(2, 5))):
        idx = int(rng.integers(2, steps - 2))
        bx, by = pts[idx]
        dir_x = -1.0 if rng.random() < 0.5 else 1.0
        blen = rng.uniform(0.10, 0.26) * w
        drop = rng.uniform(0.18, 0.42) * h
        segs = int(rng.integers(3, 6))
        bpts = [(bx, by)]
        for k in range(1, segs + 1):
            f = k / segs
            bpts.append((
                bx + dir_x * blen * f + rng.uniform(-0.025, 0.025) * w,
                by + drop * f + rng.uniform(-0.02, 0.02) * h,
            ))
        branches.append(np.array(bpts, np.int32).reshape(-1, 1, 2))
    return poly, branches


def _lightning(frame: np.ndarray, cfg: dict, t: float) -> np.ndarray:
    """Experimental: realistic random lightning (thunderstorm) in Live mode.

    Every ``storm_interval`` seconds (with random ±40% jitter) a new jagged
    bolt with side branches is generated.  The strike is a triple flicker
    (bright main strike, after-flash, faint echo) that lifts the whole frame
    with a cool blue-white flash and draws the bolt in glow/beam/core layers.
    Between strikes the frame is returned untouched.
    """
    interval = float(cfg.get("storm_interval", 5) or 5)
    intensity = int(cfg.get("storm_intensity", 100))
    if intensity <= 0:
        return frame
    state = _storm_state
    if t >= state["next"] or state["poly"] is None:
        state["seed"] = (state["seed"] + 1) & 0x7FFFFFFF
        rng = np.random.default_rng(state["seed"])
        state["poly"], state["branches"] = _make_bolt(rng, frame.shape[1], frame.shape[0])
        state["start"] = t
        state["next"] = t + max(1.0, interval * rng.uniform(0.55, 1.6))
    age = t - state["start"]
    if age < 0 or age > 0.55:
        return frame
    env = (
        1.00 * math.exp(-((age - 0.03) / 0.035) ** 2)
        + 0.65 * math.exp(-((age - 0.16) / 0.045) ** 2)
        + 0.35 * math.exp(-((age - 0.31) / 0.06) ** 2)
    )
    if env < 0.02:
        return frame
    k = env * (intensity / 100.0)
    kc = min(1.0, k)

    # Ambient flash: cool blue-white lift over the whole frame.
    out = np.clip(
        frame.astype(np.float32) * (1.0 + 0.45 * k)
        + np.array([int(80 * k), int(64 * k), int(44 * k)], np.float32),  # BGR
        0, 255,
    ).astype(np.uint8)

    glow = np.zeros_like(frame)
    mid = np.zeros_like(frame)
    core = np.zeros_like(frame)
    shapes = [state["poly"], *state["branches"]]
    for i, shape in enumerate(shapes):
        main = i == 0
        cv2.polylines(glow, [shape], False,
                      (int(235 * kc), int(170 * kc), int(105 * kc)),
                      10 if main else 6, cv2.LINE_AA)
        cv2.polylines(mid, [shape], False,
                      (int(255 * kc), int(232 * kc), int(196 * kc)),
                      4 if main else 2, cv2.LINE_AA)
        cv2.polylines(core, [shape], False, (255, 255, 255), 2 if main else 1, cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (0, 0), 9.0)
    mid = cv2.GaussianBlur(mid, (0, 0), 2.0)
    out = cv2.add(out, glow)
    out = cv2.add(out, mid)
    out = cv2.add(out, core)
    return out


def apply(
    frame: np.ndarray,
    settings: dict | None = None,
    eyes=None,
    time_s: float | None = None,
    faces=None,
) -> np.ndarray:
    """Return a frame with the selected effects. Input is never modified."""
    cfg = dict(DEFAULTS)
    if settings:
        cfg.update(settings)
    if not cfg.get("enabled", True):
        return frame

    chroma = bool(cfg.get("chroma_key"))
    replace_mode = cfg.get("replace_bg", "none")
    replace = replace_mode != "none"
    active = (
        chroma
        or replace
        or cfg.get("laser_eyes")
        or cfg.get("thunderstorm")
        or cfg.get("mask", "none") != "none"
        or cfg.get("blur_bg")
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
    bg_done = False
    if chroma:
        alpha = _chroma_alpha(out, cfg)
        out = _suppress_spill(out, cfg)
        out = _composite(out, alpha, cfg)
        bg_done = True
    elif replace:
        # No green screen: cut the background out with the segmentation model.
        mask = _segment(out)
        if mask is not None:
            out = _composite(out, mask, cfg)
            bg_done = True
    if not bg_done and cfg.get("blur_bg"):
        # Face swap results should stay sharp: only the background is blurred.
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
    if cfg.get("mask", "none") != "none" and faces:
        out = _draw_mask(out, faces, cfg, time.time() if time_s is None else time_s)
    if cfg.get("laser_eyes") and eyes:
        out = _laser_eyes(out, eyes, cfg, time_s)
    if cfg.get("thunderstorm"):
        out = _lightning(out, cfg, time.time() if time_s is None else time_s)
    return out
