"""PySide6 UI for Deep-Live-Cam.

Public API kept stable for the rest of the codebase:
    init(start, destroy, lang) -> _Window
        Returned object has .mainloop() that core.py calls.
    update_status(text)
        Thread-safe; routed through Qt signal when called off-UI.
    check_and_ignore_nsfw(target, destroy=None) -> bool
"""

from __future__ import annotations

import os
import platform
import queue
import sys
import tempfile
import threading
import time
import webbrowser
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
import requests
from PIL import Image, ImageOps
from PySide6.QtCore import (
    QObject,
    QThread,
    QTimer,
    Qt,
    Signal,
)
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

import modules.globals
import modules.metadata
from modules.capturer import get_video_frame, get_video_frame_total
from modules.face_analyser import (
    add_blank_map,
    detect_many_faces_fast,
    detect_one_face_fast,
    ensure_landmarks,
    get_one_face,
    get_unique_faces_from_target_image,
    get_unique_faces_from_target_video,
    has_valid_map,
    reset_face_analyser,
    simplify_maps,
)
from modules.gettext import LanguageManager
from modules.gpu_processing import gpu_cvt_color, gpu_flip, gpu_resize
from modules import glass, themes, virtual_camera, webcam_effects
from modules.paths import ROOT_DIR as _APP_ROOT_DIR
from modules.processors.frame.core import get_frame_processors_modules
from modules.utilities import (
    has_image_extension,
    is_image,
    is_video,
)
from modules import imread_unicode
from modules.video_capture import VideoCapturer

if platform.system() == "Windows":
    from pygrabber.dshow_graph import FilterGraph

import json


# ─── constants ────────────────────────────────────────────────────────────

ROOT_HEIGHT = 820
ROOT_WIDTH = 640

PREVIEW_MAX_HEIGHT = 700
PREVIEW_MAX_WIDTH = 1200
PREVIEW_DEFAULT_WIDTH = 640
PREVIEW_DEFAULT_HEIGHT = 360

POPUP_WIDTH = 750
POPUP_HEIGHT = 810
POPUP_SCROLL_WIDTH = 720
POPUP_SCROLL_HEIGHT = 700

POPUP_LIVE_WIDTH = 900
POPUP_LIVE_HEIGHT = 820
POPUP_LIVE_SCROLL_WIDTH = 870
POPUP_LIVE_SCROLL_HEIGHT = 700

MAPPER_PREVIEW_SIZE = 100
SOURCE_TARGET_PREVIEW_SIZE = 200


# ─── modern dark stylesheet ───────────────────────────────────────────────

QSS = """
QMainWindow, QDialog { background-color: #1e1e1e; color: #e6e6e6; }
QWidget { color: #e6e6e6; font-family: "Segoe UI", "SF Pro Display", "Helvetica Neue", Arial, sans-serif; font-size: 11pt; }

QGroupBox {
    background-color: #262626;
    border: 1px solid #333333;
    border-radius: 10px;
    margin-top: 14px;
    padding-top: 18px;
    font-weight: 600;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0 8px;
    color: #9ec5ff;
}

QPushButton {
    background-color: #2d6cdf;
    color: white;
    border: none;
    border-radius: 8px;
    padding: 8px 16px;
    font-weight: 600;
}
QPushButton:hover  { background-color: #3a7af0; }
QPushButton:pressed{ background-color: #1d57c2; }
QPushButton:disabled { background-color: #444; color: #888; }
QPushButton#secondary {
    background-color: #3a3a3a;
}
QPushButton#secondary:hover { background-color: #4a4a4a; }
QPushButton#danger { background-color: #c2412d; }
QPushButton#danger:hover  { background-color: #d8523c; }

QComboBox {
    background-color: #2a2a2a;
    border: 1px solid #404040;
    border-radius: 6px;
    padding: 6px 10px;
    min-height: 24px;
}
QComboBox:hover { border-color: #2d6cdf; }
QComboBox QAbstractItemView {
    background-color: #2a2a2a;
    selection-background-color: #2d6cdf;
    border: 1px solid #404040;
}

QCheckBox {
    spacing: 8px;
    padding: 4px 0;
}
QCheckBox::indicator {
    width: 36px; height: 18px;
    border-radius: 9px;
    background-color: #3a3a3a;
}
QCheckBox::indicator:checked {
    background-color: #2d6cdf;
}

QSlider::groove:horizontal {
    height: 6px;
    background: #3a3a3a;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #ffffff;
    width: 16px; height: 16px;
    margin: -5px 0;
    border-radius: 8px;
    border: 1px solid #cccccc;
}
QSlider::sub-page:horizontal {
    background: #2d6cdf;
    border-radius: 3px;
}

QLabel#imageDrop {
    background-color: #2a2a2a;
    border: 2px dashed #444;
    border-radius: 8px;
}
QLabel#statusLabel {
    color: #b9b9b9;
    font-size: 10pt;
    font-style: italic;
}
QLabel#linkLabel {
    color: #6ea8ff;
    text-decoration: underline;
}

QScrollArea { border: none; background: transparent; }

QFrame#card {
    background-color: #262626;
    border-radius: 10px;
}
"""


# ─── module-level state ───────────────────────────────────────────────────

_APP: Optional[QApplication] = None
_MAIN: Optional["MainWindow"] = None
_PREVIEW: Optional["PreviewWindow"] = None
_WEBCAM_PREVIEW: Optional["WebcamPreviewWindow"] = None
_VIRTUAL_CAMERA = virtual_camera.VirtualCamera()
# How long to wait quietly for a live-preview worker to notice the stop flag
# before saying so. Shutdown then keeps waiting: it has to finish.
WORKER_SHUTDOWN_GRACE_MS = 30000
# How long the face may go undetected before the live preview drops the last
# async swap result. A short detector miss keeps it, so the swap resumes at
# once instead of showing the real face for a whole inference.
ASYNC_SWAP_FACE_LOSS_GRACE_S = 0.5
_MAPPER: Optional["MapperDialog"] = None
_LIVE_MAPPER: Optional["LiveMapperDialog"] = None
_LANG: Optional[LanguageManager] = None
_BRIDGE: Optional["_UIBridge"] = None


def _(text: str) -> str:
    """Translate via LanguageManager; falls back to identity."""
    if _LANG is None:
        return text
    return _LANG._(text)


# Preserve original cwd state for file dialogs.
_RECENT_SOURCE_DIR: Optional[str] = None
_RECENT_TARGET_DIR: Optional[str] = None
_RECENT_OUTPUT_DIR: Optional[str] = None

# QFileDialog filter strings, built from the canonical extension sets in
# globals so every dialog stays in sync (no hand-copied lists to drift).
_IMAGE_FILE_FILTER = "Images (" + " ".join(
    f"*{ext}" for ext in modules.globals.IMAGE_EXTENSIONS
) + ")"
_MEDIA_FILE_FILTER = "Media (" + " ".join(
    f"*{ext}" for ext in (*modules.globals.IMAGE_EXTENSIONS, *modules.globals.VIDEO_EXTENSIONS)
) + ")"
_VIDEO_FILE_FILTER = "Videos (" + " ".join(
    f"*{ext}" for ext in modules.globals.VIDEO_EXTENSIONS
) + ")"


# ─── image utilities ─────────────────────────────────────────────────────


def fit_image_to_size(image, width: int, height: int):
    """BGR ndarray → BGR ndarray scaled to fit within (width, height)."""
    if width is None and height is None or width <= 0 or height <= 0:
        return image
    h, w = image.shape[:2]
    ratio_w = width / w
    ratio_h = height / h
    ratio = min(ratio_w, ratio_h)
    new_size = (max(1, int(w * ratio)), max(1, int(h * ratio)))
    return gpu_resize(image, dsize=new_size)


def _bgr_to_qpixmap(bgr: np.ndarray) -> QPixmap:
    """Zero-copy BGR ndarray → QPixmap."""
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def _pil_to_qpixmap(image: Image.Image) -> QPixmap:
    """PIL.Image → QPixmap."""
    image = image.convert("RGBA")
    data = image.tobytes("raw", "RGBA")
    qimg = QImage(data, image.width, image.height, QImage.Format.Format_RGBA8888)
    return QPixmap.fromImage(qimg.copy())


def render_image_preview(image_path: str, size: Tuple[int, int]) -> QPixmap:
    image = Image.open(image_path)
    if size:
        image = ImageOps.fit(image, size, Image.LANCZOS)
    return _pil_to_qpixmap(image)


def render_video_preview(
    video_path: str, size: Tuple[int, int], frame_number: int = 0
) -> Optional[QPixmap]:
    capture = cv2.VideoCapture(video_path)
    try:
        if frame_number:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        has_frame, frame = capture.read()
        if not has_frame:
            return None
        image = Image.fromarray(gpu_cvt_color(frame, cv2.COLOR_BGR2RGB))
        if size:
            image = ImageOps.fit(image, size, Image.LANCZOS)
        return _pil_to_qpixmap(image)
    finally:
        capture.release()


# ─── persistence ─────────────────────────────────────────────────────────


def save_switch_states():
    state = {
        "keep_fps": modules.globals.keep_fps,
        "keep_audio": modules.globals.keep_audio,
        "keep_frames": modules.globals.keep_frames,
        "many_faces": modules.globals.many_faces,
        "map_faces": modules.globals.map_faces,
        "poisson_blend": modules.globals.poisson_blend,
        "color_correction": modules.globals.color_correction,
        "nsfw_filter": modules.globals.nsfw_filter,
        "live_mirror": modules.globals.live_mirror,
        "live_resizable": modules.globals.live_resizable,
        "fp_ui": modules.globals.fp_ui,
        "show_fps": modules.globals.show_fps,
        "live_async_swap": modules.globals.live_async_swap,
        "mouth_mask": modules.globals.mouth_mask,
        "show_mouth_mask_box": modules.globals.show_mouth_mask_box,
        "mouth_mask_size": modules.globals.mouth_mask_size,
        "capture_resolution": list(modules.globals.capture_resolution),
        "det_size": modules.globals.det_size,
        "theme": modules.globals.theme,
        "ui_mode": modules.globals.ui_mode,
        "app_background": getattr(modules.globals, "app_background", ""),
        "live_detect_interval": getattr(modules.globals, "live_detect_interval", 0),
        "video_encoder": modules.globals.video_encoder or "libx264",
        "video_quality": int(modules.globals.video_quality if modules.globals.video_quality is not None else 18),
        "execution_threads": modules.globals.execution_threads,
        "max_memory": modules.globals.max_memory,
        "virtual_camera": modules.globals.virtual_camera,
        "fx_settings": dict(modules.globals.fx_settings),
    }
    try:
        with open(os.path.join(_APP_ROOT_DIR, "switch_states.json"), "w") as f:
            json.dump(state, f)
    except OSError:
        pass


def load_switch_states():
    try:
        with open(os.path.join(_APP_ROOT_DIR, "switch_states.json"), "r") as f:
            state = json.load(f)
        modules.globals.keep_fps = state.get("keep_fps", True)
        modules.globals.keep_audio = state.get("keep_audio", True)
        modules.globals.keep_frames = state.get("keep_frames", False)
        modules.globals.many_faces = state.get("many_faces", False)
        modules.globals.map_faces = state.get("map_faces", False)
        modules.globals.poisson_blend = state.get("poisson_blend", False)
        modules.globals.color_correction = state.get("color_correction", False)
        modules.globals.nsfw_filter = state.get("nsfw_filter", False)
        modules.globals.live_mirror = state.get("live_mirror", False)
        modules.globals.live_resizable = state.get("live_resizable", False)
        modules.globals.fp_ui = state.get("fp_ui", {"face_enhancer": False})
        modules.globals.show_fps = state.get("show_fps", False)
        modules.globals.live_async_swap = state.get("live_async_swap", False)
        # Mouth mask always starts disabled (slider at 0) on launch,
        # regardless of the persisted value — enable it explicitly each session.
        modules.globals.mouth_mask_size = 0.0
        modules.globals.mouth_mask = False
        modules.globals.show_mouth_mask_box = False
        # Validate persisted camera settings before trusting them — a hand-
        # edited/corrupt file shouldn't push a bad size into cv2/insightface.
        res = state.get("capture_resolution")
        if isinstance(res, (list, tuple)) and len(res) == 2:
            try:
                w, h = int(res[0]), int(res[1])
                if w > 0 and h > 0:
                    modules.globals.capture_resolution = (w, h)
            except (TypeError, ValueError):
                pass
        if state.get("det_size") in (160, 320, 640):
            modules.globals.det_size = int(state["det_size"])
        theme = state.get("theme")
        if theme in themes.THEME_NAMES:
            modules.globals.theme = theme
        if state.get("ui_mode") in ("full", "simple"):
            modules.globals.ui_mode = state["ui_mode"]
        if isinstance(state.get("app_background"), str):
            modules.globals.app_background = state["app_background"]
        iv = state.get("live_detect_interval")
        if isinstance(iv, int) and 0 <= iv <= 10:
            modules.globals.live_detect_interval = iv
        if state.get("video_encoder") in ("libx264", "libx265", "libvpx-vp9"):
            modules.globals.video_encoder = state["video_encoder"]
        q = state.get("video_quality")
        if isinstance(q, int) and 0 <= q <= 51:
            modules.globals.video_quality = q
        th = state.get("execution_threads")
        if isinstance(th, int) and 1 <= th <= 64:
            modules.globals.execution_threads = th
        mm = state.get("max_memory")
        if isinstance(mm, int) and 1 <= mm <= 128:
            modules.globals.max_memory = mm
        modules.globals.virtual_camera = bool(state.get("virtual_camera", False))
        fx = state.get("fx_settings")
        if isinstance(fx, dict):
            for key, default in webcam_effects.DEFAULTS.items():
                value = fx.get(key, default)
                if key == "filter":
                    if value in webcam_effects.FILTER_NAMES:
                        modules.globals.fx_settings[key] = value
                elif isinstance(value, type(default)) and not isinstance(value, bool):
                    modules.globals.fx_settings[key] = value
                elif isinstance(value, bool) and isinstance(default, bool):
                    modules.globals.fx_settings[key] = value
    except FileNotFoundError:
        pass
    except (OSError, json.JSONDecodeError):
        pass


# ─── thread-safe status bridge ───────────────────────────────────────────


class _UIBridge(QObject):
    """Single QObject that owns cross-thread signals."""

    statusChanged = Signal(str)


def _emit_status(text: str) -> None:
    if _BRIDGE is None:
        print(text)
        return
    _BRIDGE.statusChanged.emit(text)


# ─── public API ──────────────────────────────────────────────────────────


def update_status(text: str) -> None:
    """Thread-safe status update — uses signal if called off-UI thread."""
    _emit_status(_(text))
    if _APP is not None and QThread.currentThread() is _APP.thread():
        # On UI thread — flush events so the user sees the update during
        # long synchronous start() runs.
        _APP.processEvents()


def check_and_ignore_nsfw(target, destroy: Optional[Callable] = None) -> bool:
    from numpy import ndarray
    try:
        from modules.predicter import predict_frame, predict_image, predict_video
    except Exception as exc:  # optional heavy deps absent (e.g. in the EXE build)
        update_status(f"NSFW filter is unavailable in this build: {exc}")
        return False

    check_nsfw = None
    if isinstance(target, str):
        check_nsfw = predict_image if has_image_extension(target) else predict_video
    elif isinstance(target, ndarray):
        check_nsfw = predict_frame

    if check_nsfw and check_nsfw(target):
        if destroy:
            destroy(to_quit=False)
        update_status("Processing ignored!")
        return True
    return False


# ─── built-in virtual camera helpers ─────────────────────────────────────


def _vcam_start() -> bool:
    """Start the single shared virtual camera, if the setting is enabled."""
    if not modules.globals.virtual_camera:
        return False
    if _VIRTUAL_CAMERA.active:
        return True
    w, h = modules.globals.capture_resolution
    ok = _VIRTUAL_CAMERA.start(w, h, 30)
    if ok:
        print(
            f"[virtual-camera] active: {_VIRTUAL_CAMERA.device} "
            f"({_VIRTUAL_CAMERA.backend})",
            flush=True,
        )
    else:
        print(f"[virtual-camera] unavailable: {_VIRTUAL_CAMERA.error}", flush=True)
    return ok


def _vcam_placeholder_frame() -> np.ndarray:
    w, h = modules.globals.capture_resolution
    frame = np.full((h, w, 3), (24, 30, 44), np.uint8)
    cv2.putText(frame, "Deep Live Cam", (20, h // 2 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230, 240, 255), 2)
    cv2.putText(frame, "Press LIVE to start", (20, h // 2 + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (140, 200, 255), 2)
    return frame


# ─── camera enumeration (unchanged from tk version) ──────────────────────


def get_available_cameras() -> Tuple[List[int], List[str]]:
    if platform.system() == "Windows":
        try:
            graph = FilterGraph()
            devices = graph.get_input_devices()
            if devices:
                return list(range(len(devices))), devices
            return [], ["No cameras found"]
        except Exception as exc:
            print(f"Error detecting cameras: {exc}")
            return [], ["No cameras found"]

    if platform.system() == "Darwin":
        return [0, 1], ["Camera 0", "Camera 1"]

    # Linux probe
    indices: List[int] = []
    names: List[str] = []
    for i in range(10):
        cap = cv2.VideoCapture(f"/dev/video{i}")
        if cap.isOpened():
            indices.append(i)
            names.append(f"Camera {i}")
            cap.release()
    return (indices, names) if names else ([], ["No cameras found"])


# ─── shared flows (used by both the full and the simple interface) ───────


def _pick_output_and_start(parent: QWidget, start_cb: Callable[[], None]) -> None:
    global _RECENT_OUTPUT_DIR
    if is_image(modules.globals.target_path):
        path, _f = QFileDialog.getSaveFileName(
            parent, _("save image output file"),
            os.path.join(_RECENT_OUTPUT_DIR or "", "output.png"),
            _IMAGE_FILE_FILTER,
        )
    elif is_video(modules.globals.target_path):
        path, _f = QFileDialog.getSaveFileName(
            parent, _("save video output file"),
            os.path.join(_RECENT_OUTPUT_DIR or "", "output.mp4"),
            _VIDEO_FILE_FILTER,
        )
    else:
        return
    if path:
        modules.globals.output_path = path
        _RECENT_OUTPUT_DIR = os.path.dirname(path)
        start_cb()


def _start_live(camera_index: int) -> None:
    if _LIVE_MAPPER is not None and _LIVE_MAPPER.isVisible():
        update_status("Source x Target Mapper is already open.")
        _LIVE_MAPPER.raise_()
        return
    if not modules.globals.map_faces:
        if modules.globals.source_path is None:
            update_status("Please select a source image first")
            return
        from modules.face_analyser import get_face_analyser
        from modules.processors.frame.face_swapper import get_face_swapper
        get_face_analyser()
        get_face_swapper()
        _open_webcam_preview(camera_index)
    else:
        modules.globals.source_target_map = []
        _open_live_mapper_dialog(camera_index, modules.globals.source_target_map)


# ─── main window ─────────────────────────────────────────────────────────


def _make_image_drop(text: str, size: Tuple[int, int]) -> QLabel:
    label = QLabel(text)
    label.setObjectName("imageDrop")
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    label.setFixedSize(size[0], size[1])
    label.setText(text)
    return label


class _Switch(QWidget):
    """Compact toggle switch with label + optional tooltip."""

    toggled = Signal(bool)

    def __init__(self, text: str, initial: bool, tooltip: str = ""):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._checkbox = QCheckBox(text)
        self._checkbox.setChecked(initial)
        self._checkbox.toggled.connect(self.toggled.emit)
        if tooltip:
            self._checkbox.setToolTip(tooltip)
        layout.addWidget(self._checkbox)
        layout.addStretch(1)

    def isChecked(self) -> bool:
        return self._checkbox.isChecked()

    def setChecked(self, value: bool) -> None:
        self._checkbox.setChecked(value)


class MainWindow(QMainWindow):
    def __init__(
        self,
        start_cb: Callable,
        destroy_cb: Callable,
        on_switch_mode: Optional[Callable[[str], None]] = None,
    ):
        super().__init__()
        self._start_cb = start_cb
        self._destroy_cb = destroy_cb
        self._on_switch_mode = on_switch_mode
        self._allow_close = False
        self._polished = False

        self.setWindowTitle(
            f"{modules.metadata.name} {modules.metadata.version} {modules.metadata.edition}"
        )
        self.setMinimumSize(ROOT_WIDTH, ROOT_HEIGHT)
        self.resize(ROOT_WIDTH, ROOT_HEIGHT)

        # Animated backdrop that feeds the blurred pixels to every GlassCard.
        root = glass.GlassBackdrop()
        self._root = root
        layout = QVBoxLayout(root)
        layout.setContentsMargins(10, 14, 10, 14)
        layout.setSpacing(10)
        scroll = QScrollArea()
        scroll.setObjectName("glassScroll")
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(root)
        self.setCentralWidget(scroll)

        # Source/Target row
        layout.addLayout(self._build_image_row())

        # Options grid
        layout.addWidget(self._build_options_card())

        # Sliders card
        layout.addWidget(self._build_sliders_card())

        # Action buttons
        layout.addLayout(self._build_action_row())

        # Camera selection
        layout.addWidget(self._build_camera_card())

        # Design selector and webcam effects
        layout.addWidget(self._build_design_card())
        layout.addWidget(self._build_effects_card())

        # Status & footer
        self._status_label = QLabel("")
        self._status_label.setObjectName("statusLabel")
        self._status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status_label.setWordWrap(True)
        layout.addWidget(self._status_label)

        footer = QLabel("Deep Live Cam")
        footer.setObjectName("linkLabel")
        footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        footer.setCursor(Qt.CursorShape.PointingHandCursor)
        footer.mousePressEvent = lambda _e: webbrowser.open("https://deeplivecam.net")
        layout.addWidget(footer)

        # Keep the virtual camera alive from app start: Discord sees a camera
        # immediately, and Live frames replace the placeholder automatically.
        self._vcam_timer = QTimer(self)
        self._vcam_timer.timeout.connect(self._tick_vcam)
        self._vcam_timer.start(33)
        if modules.globals.virtual_camera:
            _vcam_start()

    def showEvent(self, event):
        super().showEvent(event)
        if not self._polished:
            self._polished = True
            glass.polish_window(self)

    def _refresh_glass(self) -> None:
        """Re-render the backdrop and drop cached card shadows after a theme switch."""
        self._root.refresh()
        for card in self.findChildren(glass.GlassCard):
            card._shadow_pm = None
            card._shadow_size = (0, 0)
            card.update()

    def _tick_vcam(self) -> None:
        if not modules.globals.virtual_camera:
            return
        if not _VIRTUAL_CAMERA.active:
            _vcam_start()
            return
        if _WEBCAM_PREVIEW is not None and _WEBCAM_PREVIEW.isVisible():
            return  # Live preview owns the camera frames
        _VIRTUAL_CAMERA.send(_vcam_placeholder_frame())

    # ── design selector ──────────────────────────────────────────────────

    def _build_design_card(self) -> glass.GlassCard:
        card = glass.GlassCard(_("Design"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        grid.addWidget(QLabel(_("Theme:")), 0, 0)
        self.cb_theme = QComboBox()
        self.cb_theme.addItems(themes.THEME_NAMES)
        self.cb_theme.setCurrentText(themes.normalize(modules.globals.theme))
        self.cb_theme.currentTextChanged.connect(self._on_theme_change)
        self.cb_theme.setToolTip(
            _("Switch the whole application appearance instantly. "
              "Liquid Glass is the translucent frosted-glass style.")
        )
        grid.addWidget(self.cb_theme, 0, 1)

        grid.addWidget(QLabel(_("Interface:")), 1, 0)
        self.cb_ui_mode = QComboBox()
        self.cb_ui_mode.addItem(_("Full"), "full")
        self.cb_ui_mode.addItem(_("Simple"), "simple")
        self.cb_ui_mode.setCurrentIndex(1 if modules.globals.ui_mode == "simple" else 0)
        self.cb_ui_mode.currentIndexChanged.connect(
            lambda idx: self._on_ui_mode_change(self.cb_ui_mode.itemData(idx))
        )
        self.cb_ui_mode.setToolTip(
            _("Switch between the full interface and a minimal one-screen layout.")
        )
        grid.addWidget(self.cb_ui_mode, 1, 1)
        grid.setColumnStretch(1, 1)
        card.setLayout(grid)
        return card

    # ── webcam effects ───────────────────────────────────────────────────

    def _build_effects_card(self) -> glass.GlassCard:
        card = glass.GlassCard(_("Webcam Effects"))
        grid = QGridLayout()
        card.setLayout(grid)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        fx = modules.globals.fx_settings

        def toggle(field: str, label: str, tip: str) -> _Switch:
            sw = _Switch(_(label), bool(fx[field]), _(tip))
            sw.toggled.connect(
                lambda v, f=field: (
                    fx.__setitem__(f, bool(v)),
                    save_switch_states(),
                )
            )
            return sw

        def slider(min_v: int, max_v: int, field: str) -> QSlider:
            s = QSlider(Qt.Orientation.Horizontal)
            s.setRange(min_v, max_v)
            s.setValue(int(fx[field]))
            s.valueChanged.connect(lambda v, f=field: fx.__setitem__(f, int(v)))
            s.sliderReleased.connect(save_switch_states)
            return s

        self.sw_fx_enabled = toggle(
            "enabled", "Enable effects",
            "Master switch for all webcam effects (live preview and virtual camera)",
        )
        grid.addWidget(self.sw_fx_enabled, 0, 0, 1, 2)

        grid.addWidget(QLabel(_("Filter:")), 0, 2)
        self._filter_options = [
            ("none", _("None")),
            ("bw", _("Black & white")),
            ("sepia", _("Sepia")),
            ("cool", _("Cool")),
            ("warm", _("Warm")),
            ("neon", _("Neon")),
            ("invert", _("Invert")),
        ]
        self.cb_filter = QComboBox()
        self.cb_filter.addItems([label for _value, label in self._filter_options])
        current = fx.get("filter", "none")
        self.cb_filter.setCurrentIndex(
            next((i for i, (v, _l) in enumerate(self._filter_options) if v == current), 0)
        )
        self.cb_filter.currentIndexChanged.connect(self._on_filter_change)
        self.cb_filter.setToolTip(_("Color filter applied to every live frame"))
        grid.addWidget(self.cb_filter, 0, 3)

        self.sw_blur_bg = toggle(
            "blur_bg", "Blur background",
            "Keep the person sharp and blur only the background (u2netp model)",
        )
        grid.addWidget(self.sw_blur_bg, 1, 0, 1, 2)
        grid.addWidget(QLabel(_("Blur:")), 1, 2)
        self.s_blur = slider(3, 51, "blur_strength")
        self.s_blur.setToolTip(_("Background blur radius"))
        grid.addWidget(self.s_blur, 1, 3)

        grid.addWidget(QLabel(_("Brightness:")), 2, 0)
        self.s_brightness = slider(-100, 100, "brightness")
        grid.addWidget(self.s_brightness, 2, 1)
        grid.addWidget(QLabel(_("Contrast:")), 2, 2)
        self.s_contrast = slider(-100, 100, "contrast")
        grid.addWidget(self.s_contrast, 2, 3)

        grid.addWidget(QLabel(_("Saturation:")), 3, 0)
        self.s_saturation = slider(-100, 100, "saturation")
        grid.addWidget(self.s_saturation, 3, 1)
        self.sw_vignette = toggle(
            "vignette", "Vignette", "Darken the corners for a cinematic look",
        )
        grid.addWidget(self.sw_vignette, 3, 2, 1, 2)

        grid.addWidget(QLabel(_("Grain:")), 4, 0)
        self.s_grain = slider(0, 30, "grain")
        grid.addWidget(self.s_grain, 4, 1)
        self.sw_pixelate = toggle(
            "pixelate", "Pixelate", "Pixel-art / mosaic look",
        )
        grid.addWidget(self.sw_pixelate, 4, 2, 1, 2)

        self.sw_cartoon = toggle(
            "cartoon", "Cartoon", "Cartoon-style edges and smoothed colors",
        )
        grid.addWidget(self.sw_cartoon, 5, 0, 1, 2)
        self.sw_blur_all = toggle(
            "blur_all", "Blur all", "Blur the entire frame, not just the background",
        )
        grid.addWidget(self.sw_blur_all, 5, 2, 1, 2)

        grid.addWidget(QLabel(_("Blur all:")), 6, 0)
        self.s_blur_all = slider(3, 51, "blur_all_strength")
        self.s_blur_all.setToolTip(_("Whole-frame blur radius"))
        grid.addWidget(self.s_blur_all, 6, 1)
        note = QLabel(_("Effects apply in Live mode and to the virtual camera"))
        note.setObjectName("statusLabel")
        grid.addWidget(note, 6, 2, 1, 2)

        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        return card

    def _on_theme_change(self, name: str) -> None:
        modules.globals.theme = themes.normalize(name)
        if _APP is not None:
            themes.apply_theme(_APP, modules.globals.theme)
        self._refresh_glass()
        save_switch_states()
        update_status(_("Theme:") + f" {modules.globals.theme}")

    def _on_ui_mode_change(self, mode: str) -> None:
        modules.globals.ui_mode = "simple" if mode == "simple" else "full"
        if self._on_switch_mode is not None:
            self._on_switch_mode(modules.globals.ui_mode)

    def _on_filter_change(self, idx: int) -> None:
        if 0 <= idx < len(self._filter_options):
            modules.globals.fx_settings["filter"] = self._filter_options[idx][0]
            save_switch_states()

    def _on_virtual_camera_toggle(self, value: bool) -> None:
        modules.globals.virtual_camera = bool(value)
        if value:
            _vcam_start()
        else:
            _VIRTUAL_CAMERA.close()
        save_switch_states()

    # ── image row ────────────────────────────────────────────────────────

    def _build_image_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(16)

        # Source column
        src_col = QVBoxLayout()
        self.source_label = _make_image_drop(_("Source face"), (200, 200))
        src_col.addWidget(self.source_label, alignment=Qt.AlignmentFlag.AlignCenter)
        src_row = QHBoxLayout()
        self.btn_select_source = QPushButton(_("Select a face"))
        self.btn_select_source.setToolTip(
            _("Choose the source face image to swap onto the target")
        )
        self.btn_select_source.clicked.connect(self._on_select_source)
        self.btn_random_face = QPushButton("🔄")
        self.btn_random_face.setObjectName("secondary")
        self.btn_random_face.setFixedWidth(40)
        self.btn_random_face.setToolTip(
            _("Get a random face from thispersondoesnotexist.com")
        )
        self.btn_random_face.clicked.connect(self._on_random_face)
        src_row.addWidget(self.btn_select_source)
        src_row.addWidget(self.btn_random_face)
        src_col.addLayout(src_row)

        # Swap button column
        swap_col = QVBoxLayout()
        swap_col.addStretch(1)
        self.btn_swap = QPushButton("↔")
        self.btn_swap.setObjectName("secondary")
        self.btn_swap.setFixedSize(44, 44)
        self.btn_swap.setToolTip(_("Swap source and target images"))
        self.btn_swap.clicked.connect(self._on_swap_paths)
        swap_col.addWidget(self.btn_swap, alignment=Qt.AlignmentFlag.AlignCenter)
        swap_col.addStretch(1)

        # Target column
        tgt_col = QVBoxLayout()
        self.target_label = _make_image_drop(_("Target"), (200, 200))
        tgt_col.addWidget(self.target_label, alignment=Qt.AlignmentFlag.AlignCenter)
        self.btn_select_target = QPushButton(_("Select a target"))
        self.btn_select_target.setToolTip(
            _("Choose the target image or video to apply face swap to")
        )
        self.btn_select_target.clicked.connect(self._on_select_target)
        tgt_col.addWidget(self.btn_select_target)

        row.addLayout(src_col)
        row.addLayout(swap_col)
        row.addLayout(tgt_col)
        return row

    # ── options card ─────────────────────────────────────────────────────

    def _build_options_card(self) -> glass.GlassCard:
        card = glass.GlassCard(_("Options"))
        grid = QGridLayout()
        card.setLayout(grid)
        grid.setHorizontalSpacing(20)
        grid.setVerticalSpacing(6)

        def make(field, label, tip):
            sw = _Switch(_(label), getattr(modules.globals, field), _(tip))
            sw.toggled.connect(
                lambda v, f=field: (
                    setattr(modules.globals, f, v),
                    save_switch_states(),
                )
            )
            return sw

        self.sw_keep_fps = make("keep_fps", "Keep fps",
                                "Output video keeps the original frame rate")
        self.sw_keep_audio = make("keep_audio", "Keep audio",
                                  "Copy audio track from the source video to output")
        self.sw_keep_frames = make("keep_frames", "Keep frames",
                                   "Keep extracted frames on disk after processing")
        self.sw_many_faces = make("many_faces", "Many faces",
                                  "Swap every detected face, not just the primary one")
        self.sw_poisson = make("poisson_blend", "Poisson Blend",
                               "Blend face edges smoothly using Poisson blending")
        self.sw_color_fix = make("color_correction", "Fix Blueish Cam",
                                 "Fix blue/green color cast from some webcams")
        self.sw_show_fps = make("show_fps", "Show FPS",
                                "Display frames-per-second counter on the live preview")

        # Map faces is special — closes mapper when toggled off.
        self.sw_map_faces = _Switch(_("Map faces"), modules.globals.map_faces,
                                    _("Manually assign which source face maps to which target face"))
        self.sw_map_faces.toggled.connect(self._on_map_faces_toggled)

        # Layout: 2 columns of switches
        items = [
            self.sw_keep_fps, self.sw_keep_audio,
            self.sw_keep_frames, self.sw_many_faces,
            self.sw_map_faces, self.sw_show_fps,
            self.sw_poisson, self.sw_color_fix,
        ]
        for i, w in enumerate(items):
            grid.addWidget(w, i // 2, i % 2)

        # Face enhancer dropdown
        enhancer_label = QLabel(_("Face Enhancer:"))
        grid.addWidget(enhancer_label, len(items) // 2, 0)

        self.cb_enhancer = QComboBox()
        self.cb_enhancer.addItems(["None", "GFPGAN", "GPEN-512", "GPEN-256"])
        initial = "None"
        if modules.globals.fp_ui.get("face_enhancer", False):
            initial = "GFPGAN"
        elif modules.globals.fp_ui.get("face_enhancer_gpen512", False):
            initial = "GPEN-512"
        elif modules.globals.fp_ui.get("face_enhancer_gpen256", False):
            initial = "GPEN-256"
        self.cb_enhancer.setCurrentText(initial)
        self.cb_enhancer.currentTextChanged.connect(self._on_enhancer_change)
        self.cb_enhancer.setToolTip(_("Select a face enhancement model (None = no enhancement)"))
        grid.addWidget(self.cb_enhancer, len(items) // 2, 1)

        return card

    # ── sliders card ─────────────────────────────────────────────────────

    def _build_sliders_card(self) -> glass.GlassCard:
        card = glass.GlassCard(_("Refinement"))
        grid = QGridLayout()
        card.setLayout(grid)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(10)

        def slider(min_v, max_v, default, denom, on_change):
            s = QSlider(Qt.Orientation.Horizontal)
            s.setRange(int(min_v * denom), int(max_v * denom))
            s.setValue(int(default * denom))
            s.valueChanged.connect(lambda iv: on_change(iv / denom))
            return s

        # Transparency
        grid.addWidget(QLabel(_("Transparency")), 0, 0)
        self.s_transparency = slider(0.0, 1.0, 1.0, 100, self._on_transparency_change)
        self.s_transparency.setToolTip(
            _("Blend between original and swapped face (0% = original, 100% = fully swapped)")
        )
        grid.addWidget(self.s_transparency, 0, 1)

        # Sharpness
        grid.addWidget(QLabel(_("Sharpness")), 1, 0)
        self.s_sharpness = slider(0.0, 5.0, 0.0, 10, self._on_sharpness_change)
        self.s_sharpness.setToolTip(_("Sharpen the enhanced face output"))
        grid.addWidget(self.s_sharpness, 1, 1)

        # Mouth mask — always starts at 0 (disabled) on launch
        grid.addWidget(QLabel(_("Mouth Mask")), 2, 0)
        self.s_mouth = slider(0.0, 100.0, 0.0, 1,
                              self._on_mouth_mask_change)
        self.s_mouth.sliderPressed.connect(self._on_mouth_mask_pressed)
        self.s_mouth.sliderReleased.connect(self._on_mouth_mask_released)
        self.s_mouth.setToolTip(
            _("0 = use swapped mouth, 100 = expose original mouth to chin area")
        )
        grid.addWidget(self.s_mouth, 2, 1)
        return card

    # ── action row ───────────────────────────────────────────────────────

    def _build_action_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self.btn_start = QPushButton(_("Start"))
        self.btn_start.setObjectName("accent")
        self.btn_start.setMinimumHeight(44)
        self.btn_start.setToolTip(_("Begin processing the target image/video with selected face"))
        self.btn_start.clicked.connect(self._on_start)

        self.btn_destroy = QPushButton(_("Destroy"))
        self.btn_destroy.setObjectName("danger")
        self.btn_destroy.setToolTip(_("Stop processing and close the application"))
        self.btn_destroy.clicked.connect(lambda: self._destroy_cb())

        self.btn_preview = QPushButton(_("Preview"))
        self.btn_preview.setObjectName("secondary")
        self.btn_preview.setToolTip(_("Show/hide a preview of the processed output"))
        self.btn_preview.clicked.connect(self._on_toggle_preview)

        row.addWidget(self.btn_start)
        row.addWidget(self.btn_destroy)
        row.addWidget(self.btn_preview)
        return row

    # ── camera card ──────────────────────────────────────────────────────

    def _build_camera_card(self) -> glass.GlassCard:
        card = glass.GlassCard(_("Camera"))
        grid = QGridLayout()
        card.setLayout(grid)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(6)

        # Row 0: camera selector + Live button
        grid.addWidget(QLabel(_("Select Camera:")), 0, 0)
        self._camera_indices, self._camera_names = get_available_cameras()

        self.cb_camera = QComboBox()
        if not self._camera_names or self._camera_names[0] == "No cameras found":
            self.cb_camera.addItem("No cameras found")
            self.cb_camera.setEnabled(False)
            cam_ok = False
        else:
            self.cb_camera.addItems(self._camera_names)
            cam_ok = True
        self.cb_camera.setToolTip(_("Select which camera to use for live mode"))
        grid.addWidget(self.cb_camera, 0, 1)

        self.btn_live = QPushButton(_("Live"))
        self.btn_live.setObjectName("accent")
        self.btn_live.setMinimumHeight(36)
        self.btn_live.setEnabled(cam_ok)
        self.btn_live.setToolTip(_("Start real-time face swap using webcam"))
        self.btn_live.clicked.connect(self._on_live)
        grid.addWidget(self.btn_live, 0, 2)

        # Row 1: capture resolution
        grid.addWidget(QLabel(_("Resolution:")), 1, 0)
        self.cb_resolution = QComboBox()
        # 640x480 is native on virtually every webcam and the safest 30fps
        # mode on USB 2.0. Higher tiers are 16:9 and useful when the camera
        # supports them natively (DSLR + capture card, USB 3.0 webcams).
        self._resolution_options = [
            ("640 x 480", (640, 480)),
            ("960 x 540 (qHD)", (960, 540)),
            ("1280 x 720 (HD)", (1280, 720)),
            ("1920 x 1080 (FHD)", (1920, 1080)),
        ]
        for label, _wh in self._resolution_options:
            self.cb_resolution.addItem(label)
        cur = tuple(modules.globals.capture_resolution)
        idx = next((i for i, (_, wh) in enumerate(self._resolution_options) if wh == cur), 0)
        self.cb_resolution.setCurrentIndex(idx)
        self.cb_resolution.currentIndexChanged.connect(self._on_resolution_change)
        self.cb_resolution.setToolTip(_(
            "Requested webcam resolution. Camera may negotiate to its "
            "nearest supported size — actual size printed in console as "
            "'[VideoCapturer] WxH @ FPS'. Applies on next Live start.\n\n"
            "640x480 is native on virtually every webcam and the safest "
            "30fps choice. qHD often works too. HD/FHD typically drop to "
            "~10fps on USB 2.0 webcams due to isochronous bandwidth limits."
        ))
        grid.addWidget(self.cb_resolution, 1, 1, 1, 2)

        # Row 2: face detection size
        grid.addWidget(QLabel(_("Det size:")), 2, 0)
        self.cb_det_size = QComboBox()
        self._det_size_options = [160, 320, 640]
        for v in self._det_size_options:
            self.cb_det_size.addItem(f"{v} x {v}")
        cur_det = int(getattr(modules.globals, 'det_size', modules.globals.DEFAULT_DET_SIZE))
        # Normalize to a valid option first so .index() can never raise: fall back
        # to the default size, then to the last (highest) option if even that is
        # somehow missing.
        if cur_det not in self._det_size_options:
            cur_det = (modules.globals.DEFAULT_DET_SIZE
                       if modules.globals.DEFAULT_DET_SIZE in self._det_size_options
                       else self._det_size_options[-1])
        idx = self._det_size_options.index(cur_det)
        self.cb_det_size.setCurrentIndex(idx)
        self.cb_det_size.currentIndexChanged.connect(self._on_det_size_change)
        self.cb_det_size.setToolTip(_(
            "Face detection input resolution. Lower = faster, less accurate at "
            "distance. Changes take effect on next face analyser init."
        ))
        grid.addWidget(self.cb_det_size, 2, 1, 1, 2)

        # Row 3: async swap
        self.sw_async_swap = _Switch(
            _("Async swap"), modules.globals.live_async_swap,
            _("Run the swap model in the background so the live preview stays "
              "responsive when the model is slow (CPU, Apple Silicon, older "
              "GPUs). The face follows the head's position on every frame, but "
              "expressions update only as fast as the model runs — on a slow "
              "CPU the face can lag a second or more behind the preview. "
              "Single-face mode only: not used with Many faces or Map faces."),
        )
        self.sw_async_swap.toggled.connect(
            lambda v: (
                setattr(modules.globals, "live_async_swap", v),
                save_switch_states(),
            )
        )
        grid.addWidget(self.sw_async_swap, 3, 0, 1, 3)

        # Row 4: built-in virtual camera (Unity Capture, no OBS)
        self.sw_virtual_camera = _Switch(
            _("Virtual camera"), modules.globals.virtual_camera,
            _("Send the processed Live picture to 'Unity Video Capture' so "
              "Discord/Telegram can use it without OBS. Run "
              "INSTALL_VIRTUAL_CAMERA.bat once as administrator first."),
        )
        self.sw_virtual_camera.toggled.connect(self._on_virtual_camera_toggle)
        grid.addWidget(self.sw_virtual_camera, 4, 0, 1, 3)

        grid.setColumnStretch(1, 1)
        return card

    def _on_resolution_change(self, idx: int) -> None:
        if 0 <= idx < len(self._resolution_options):
            _label, wh = self._resolution_options[idx]
            modules.globals.capture_resolution = wh
            save_switch_states()
            # Pre-translate the static template; append the dynamic size after
            # so the message still participates in localization (update_status
            # only translates whole-string keys).
            update_status(
                _("Capture resolution set (applies on next Live start):")
                + f" {wh[0]}x{wh[1]}"
            )

    def _on_det_size_change(self, idx: int) -> None:
        if 0 <= idx < len(self._det_size_options):
            v = self._det_size_options[idx]
            modules.globals.det_size = v
            reset_face_analyser()
            save_switch_states()
            update_status(
                _("Face detection size set (analyser re-inits on next call):")
                + f" {v}x{v}"
            )

    # ── slot handlers ────────────────────────────────────────────────────

    def set_status(self, text: str) -> None:
        self._status_label.setText(text)

    def _on_select_source(self) -> None:
        global _RECENT_SOURCE_DIR
        if _PREVIEW is not None:
            _PREVIEW.hide()
        path, _filter = QFileDialog.getOpenFileName(
            self, _("select an source image"),
            _RECENT_SOURCE_DIR or "",
            _IMAGE_FILE_FILTER,
        )
        if path and is_image(path):
            modules.globals.source_path = path
            _RECENT_SOURCE_DIR = os.path.dirname(path)
            self.source_label.setPixmap(render_image_preview(path, (200, 200)))
            self.source_label.setText("")
        elif not path:
            return
        else:
            modules.globals.source_path = None
            self.source_label.clear()
            self.source_label.setText(_("Source face"))

    def _on_select_target(self) -> None:
        global _RECENT_TARGET_DIR
        if _PREVIEW is not None:
            _PREVIEW.hide()
        path, _filter = QFileDialog.getOpenFileName(
            self, _("select an target image or video"),
            _RECENT_TARGET_DIR or "",
            _MEDIA_FILE_FILTER,
        )
        if not path:
            return
        if is_image(path):
            modules.globals.target_path = path
            _RECENT_TARGET_DIR = os.path.dirname(path)
            self.target_label.setPixmap(render_image_preview(path, (200, 200)))
            self.target_label.setText("")
        elif is_video(path):
            modules.globals.target_path = path
            _RECENT_TARGET_DIR = os.path.dirname(path)
            pm = render_video_preview(path, (200, 200))
            if pm:
                self.target_label.setPixmap(pm)
                self.target_label.setText("")
        else:
            modules.globals.target_path = None
            self.target_label.clear()
            self.target_label.setText(_("Target"))

    def _on_random_face(self) -> None:
        if _PREVIEW is not None:
            _PREVIEW.hide()
        try:
            response = requests.get(
                "https://thispersondoesnotexist.com/random-person.jpeg",
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=10,
            )
            response.raise_for_status()
            content_type = response.headers.get("content-type", "")
            if not content_type.startswith("image/"):
                raise ValueError(f"expected an image, got {content_type!r}")
            temp_path = os.path.join(tempfile.gettempdir(), "deep_live_cam_random_face.jpg")
            staging_path = f"{temp_path}.part"
            # Download into a staging file and validate there. Writing straight
            # to temp_path would destroy the image currently in use whenever a
            # later fetch comes back bad, and content-type alone does not prove
            # the bytes decode.
            try:
                with open(staging_path, "wb") as f:
                    f.write(response.content)
                pixmap = render_image_preview(staging_path, (200, 200))
                if imread_unicode(staging_path) is None:
                    raise ValueError("downloaded image could not be decoded")
                os.replace(staging_path, temp_path)
            except Exception:
                try:
                    os.remove(staging_path)
                except OSError:
                    pass
                raise
            modules.globals.source_path = temp_path
            self.source_label.setPixmap(pixmap)
            self.source_label.setText("")
        except Exception as exc:
            print(f"Failed to fetch random face: {exc}")

    def _on_swap_paths(self) -> None:
        global _RECENT_SOURCE_DIR, _RECENT_TARGET_DIR
        sp = modules.globals.source_path
        tp = modules.globals.target_path
        if not (sp and tp and is_image(sp) and is_image(tp)):
            return
        modules.globals.source_path, modules.globals.target_path = tp, sp
        _RECENT_SOURCE_DIR = os.path.dirname(tp)
        _RECENT_TARGET_DIR = os.path.dirname(sp)
        if _PREVIEW is not None:
            _PREVIEW.hide()
        self.source_label.setPixmap(render_image_preview(tp, (200, 200)))
        self.target_label.setPixmap(render_image_preview(sp, (200, 200)))
        self.source_label.setText("")
        self.target_label.setText("")

    def _on_map_faces_toggled(self, value: bool) -> None:
        modules.globals.map_faces = value
        save_switch_states()
        if not value:
            close_mapper_window()

    def _on_enhancer_change(self, choice: str) -> None:
        key_map = {
            "None": None,
            "GFPGAN": "face_enhancer",
            "GPEN-512": "face_enhancer_gpen512",
            "GPEN-256": "face_enhancer_gpen256",
        }
        for key in ("face_enhancer", "face_enhancer_gpen256", "face_enhancer_gpen512"):
            _update_tumbler(key, False)
        selected = key_map.get(choice)
        if selected:
            _update_tumbler(selected, True)
        save_switch_states()

    def _on_transparency_change(self, value: float) -> None:
        modules.globals.opacity = value
        pct = int(value * 100)
        if pct == 0:
            modules.globals.fp_ui["face_enhancer"] = False
            update_status("Transparency set to 0% - Face swapping disabled.")
        elif pct == 100:
            modules.globals.face_swapper_enabled = True
            update_status("Transparency set to 100%.")
        else:
            modules.globals.face_swapper_enabled = True
            update_status(f"Transparency set to {pct}%")

    def _on_sharpness_change(self, value: float) -> None:
        modules.globals.sharpness = value
        update_status(f"Sharpness set to {value:.1f}")

    def _on_mouth_mask_change(self, value: float) -> None:
        modules.globals.mouth_mask_size = value
        modules.globals.mouth_mask = value > 0
        if value <= 0:
            modules.globals.show_mouth_mask_box = False

    def _on_mouth_mask_pressed(self) -> None:
        if modules.globals.mouth_mask_size > 0:
            modules.globals.show_mouth_mask_box = True

    def _on_mouth_mask_released(self) -> None:
        modules.globals.show_mouth_mask_box = False

    def _on_start(self) -> None:
        if _MAPPER is not None and _MAPPER.isVisible():
            update_status("Please complete pop-up or close it.")
            return
        if modules.globals.map_faces:
            modules.globals.source_target_map = []
            if is_image(modules.globals.target_path):
                update_status("Getting unique faces")
                get_unique_faces_from_target_image()
            elif is_video(modules.globals.target_path):
                update_status("Getting unique faces")
                get_unique_faces_from_target_video()
            if modules.globals.source_target_map:
                _open_mapper_dialog(self._start_cb, modules.globals.source_target_map)
            else:
                update_status("No faces found in target")
        else:
            self._select_output_and_start()

    def _select_output_and_start(self) -> None:
        _pick_output_and_start(self, self._start_cb)

    def _on_toggle_preview(self) -> None:
        if _PREVIEW is None:
            return
        if _PREVIEW.isVisible():
            _PREVIEW.hide()
        elif modules.globals.source_path and modules.globals.target_path:
            _PREVIEW.init_for_target()
            _PREVIEW.refresh_frame(0)
            _PREVIEW.show()

    def _on_live(self) -> None:
        idx = self.cb_camera.currentIndex()
        if idx < 0 or idx >= len(self._camera_indices):
            update_status("No camera available")
            return
        _start_live(self._camera_indices[idx])

    def closeEvent(self, event):
        # Treat OS-level close as Destroy click (unless we're swapping windows)
        if not self._allow_close:
            self._destroy_cb()
        event.accept()


def _update_tumbler(var: str, value: bool) -> None:
    modules.globals.fp_ui[var] = value
    save_switch_states()
    # If we're currently in a live preview, refresh frame processors so
    # toggling enhancers takes effect immediately.
    if _WEBCAM_PREVIEW is not None and _WEBCAM_PREVIEW.isVisible():
        get_frame_processors_modules(modules.globals.frame_processors)


# ─── preview window (still-image / video scrub) ──────────────────────────


class PreviewWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(_("Preview"))
        self.resize(PREVIEW_DEFAULT_WIDTH, PREVIEW_DEFAULT_HEIGHT)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._image_label = QLabel()
        self._image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self._image_label, 1)

        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setRange(0, 0)
        self._slider.valueChanged.connect(self.refresh_frame)
        layout.addWidget(self._slider)

    def init_for_target(self) -> None:
        if is_image(modules.globals.target_path):
            self._slider.hide()
        elif is_video(modules.globals.target_path):
            total = get_video_frame_total(modules.globals.target_path)
            self._slider.setRange(0, max(0, total - 1))
            self._slider.setValue(0)
            self._slider.show()

    def refresh_frame(self, frame_number: int = 0) -> None:
        if not (modules.globals.source_path and modules.globals.target_path):
            return
        update_status("Processing...")
        temp_frame = get_video_frame(modules.globals.target_path, frame_number)
        if modules.globals.nsfw_filter and check_and_ignore_nsfw(temp_frame):
            return
        source_frame = imread_unicode(modules.globals.source_path)
        if source_frame is None:
            update_status(
                f"Could not read source image: {modules.globals.source_path}"
            )
            return
        from modules.processors.frame.core import get_frame_processors_modules as _gfpm
        for fp in _gfpm(modules.globals.frame_processors):
            temp_frame = fp.process_frame(get_one_face(source_frame), temp_frame)
        # Fit to current widget size while preserving aspect ratio.
        h, w = temp_frame.shape[:2]
        bound_w = min(PREVIEW_MAX_WIDTH, max(self.width(), PREVIEW_DEFAULT_WIDTH))
        bound_h = min(PREVIEW_MAX_HEIGHT, max(self.height(), PREVIEW_DEFAULT_HEIGHT))
        ratio = min(bound_w / w, bound_h / h)
        new_size = (max(1, int(w * ratio)), max(1, int(h * ratio)))
        temp_frame = cv2.resize(temp_frame, new_size, interpolation=cv2.INTER_LANCZOS4)
        self._image_label.setPixmap(_bgr_to_qpixmap(temp_frame))
        update_status("Processing succeed!")


# ─── webcam preview window ───────────────────────────────────────────────


class _CaptureWorker(QThread):
    """Reads frames from the camera into a bounded queue. Drops on overflow."""

    def __init__(self, cap, capture_queue: queue.Queue, stop_event: threading.Event):
        super().__init__()
        self._cap = cap
        self._queue = capture_queue
        self._stop = stop_event

    def run(self) -> None:
        while not self._stop.is_set():
            ret, frame = self._cap.read()
            if not ret:
                self._stop.set()
                break
            try:
                self._queue.put_nowait(frame)
            except queue.Full:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._queue.put_nowait(frame)
                except queue.Full:
                    pass


class _ProcessingWorker(QThread):
    """Pulls raw frames, runs detect/swap/enhance, pushes processed frames."""

    def __init__(self, capture_queue, processed_queue, stop_event, camera_fps: float):
        super().__init__()
        self._cq = capture_queue
        self._pq = processed_queue
        self._stop = stop_event
        self._fps = camera_fps

    def run(self) -> None:
        frame_processors = get_frame_processors_modules(modules.globals.frame_processors)
        async_swapper = None
        face_lost_at = None
        source_image = None
        last_source_path = None
        reported_source_error = None
        prev_time = time.time()
        fps_update_interval = 0.5
        frame_count = 0
        fps = 0.0
        det_count = 0
        cached_target_face = None
        cached_many_faces = None
        # Live speed control: 0 = auto (~12 detections/s), N = every N-th frame.
        configured_det = int(getattr(modules.globals, "live_detect_interval", 0) or 0)
        if configured_det > 0:
            det_interval = configured_det
        else:
            det_interval = max(1, round(self._fps * 0.08))

        while not self._stop.is_set():
            try:
                frame = self._cq.get(timeout=0.05)
            except queue.Empty:
                continue

            temp_frame = frame
            if modules.globals.live_mirror:
                temp_frame = gpu_flip(temp_frame, 1)

            cached_faces = None
            if not modules.globals.map_faces:
                source_path = modules.globals.source_path
                if not source_path:
                    # Clearing the selection also invalidates cached and
                    # in-flight swaps before processing another frame.
                    source_image = None
                    last_source_path = None
                    reported_source_error = None
                    if async_swapper is not None:
                        async_swapper.clear()
                elif source_path != last_source_path:
                    source_frame = imread_unicode(source_path)
                    if source_frame is None:
                        # Clear the cached path along with the image. It keeps
                        # a source that is only transiently unreadable (still
                        # being written, on a volume that just went away) from
                        # being given up on, and it keeps a bad pick from
                        # sticking: with the path cached, A -> unreadable B -> A
                        # never reloaded A, so swapping stayed off. Retrying
                        # every frame is cheap; the message is reported once per
                        # path so it cannot flood the status line.
                        source_image = None
                        last_source_path = None
                        if reported_source_error != source_path:
                            reported_source_error = source_path
                            update_status(
                                f"Could not read source image: {source_path}"
                            )
                    else:
                        last_source_path = source_path
                        reported_source_error = None
                        source_image = get_one_face(source_frame)

                det_count += 1
                if det_count % det_interval == 0:
                    if modules.globals.many_faces:
                        cached_target_face = None
                        cached_many_faces = detect_many_faces_fast(temp_frame)
                    else:
                        cached_target_face = detect_one_face_fast(temp_frame)
                        cached_many_faces = None

                cached_faces = None
                if cached_many_faces:
                    cached_faces = cached_many_faces
                elif cached_target_face is not None:
                    cached_faces = [cached_target_face]

                # Fast detection skips the 2d106 landmark model, but the mouth
                # mask needs it. Attach landmarks on demand (computed once per
                # detection cycle — the helper no-ops if already present).
                if modules.globals.mouth_mask and cached_faces:
                    ensure_landmarks(temp_frame, cached_faces)

                for fp in frame_processors:
                    if fp.NAME == "DLC.FACE-ENHANCER":
                        if modules.globals.fp_ui["face_enhancer"]:
                            temp_frame = fp.process_frame(
                                None, temp_frame, detected_faces=cached_faces
                            )
                    elif fp.NAME == "DLC.FACE-ENHANCER-GPEN256":
                        if modules.globals.fp_ui.get("face_enhancer_gpen256", False):
                            temp_frame = fp.process_frame(
                                None, temp_frame, detected_faces=cached_faces
                            )
                    elif fp.NAME == "DLC.FACE-ENHANCER-GPEN512":
                        if modules.globals.fp_ui.get("face_enhancer_gpen512", False):
                            temp_frame = fp.process_frame(
                                None, temp_frame, detected_faces=cached_faces
                            )
                    elif fp.NAME == "DLC.FACE-SWAPPER":
                        swapped_bboxes = []
                        if modules.globals.many_faces and cached_many_faces:
                            result = temp_frame.copy()
                            for t_face in cached_many_faces:
                                result = fp.swap_face(source_image, t_face, result)
                                if hasattr(t_face, "bbox") and t_face.bbox is not None:
                                    swapped_bboxes.append(t_face.bbox.astype(int))
                            temp_frame = result
                        elif cached_target_face is not None:
                            if modules.globals.live_async_swap:
                                if async_swapper is None:
                                    async_swapper = fp.AsyncLiveSwapper()
                                temp_frame = async_swapper.swap(
                                    source_image, cached_target_face, temp_frame
                                )
                            else:
                                temp_frame = fp.swap_face(
                                    source_image, cached_target_face, temp_frame
                                )
                            if (
                                hasattr(cached_target_face, "bbox")
                                and cached_target_face.bbox is not None
                            ):
                                swapped_bboxes.append(cached_target_face.bbox.astype(int))
                        temp_frame = fp.apply_post_processing(temp_frame, swapped_bboxes)
                    else:
                        temp_frame = fp.process_frame(source_image, temp_frame)

                # Once the face has been gone for a while, or async swap is
                # switched off, the last async result is stale.
                if cached_target_face is not None:
                    face_lost_at = None
                elif face_lost_at is None:
                    face_lost_at = time.monotonic()
                if async_swapper is not None and (
                    not modules.globals.live_async_swap
                    or (
                        face_lost_at is not None
                        and time.monotonic() - face_lost_at > ASYNC_SWAP_FACE_LOSS_GRACE_S
                    )
                ):
                    async_swapper.clear()
            else:
                modules.globals.target_path = None
                # Single-face state goes stale while map-faces runs: resume
                # from a fresh detection and a fresh async result.
                cached_target_face = None
                cached_many_faces = None
                if async_swapper is not None:
                    async_swapper.clear()
                for fp in frame_processors:
                    if fp.NAME == "DLC.FACE-ENHANCER":
                        if modules.globals.fp_ui["face_enhancer"]:
                            temp_frame = fp.process_frame_v2(temp_frame)
                    elif fp.NAME in ("DLC.FACE-ENHANCER-GPEN256", "DLC.FACE-ENHANCER-GPEN512"):
                        fp_key = fp.NAME.split(".")[-1].lower().replace("-", "_")
                        if modules.globals.fp_ui.get(fp_key, False):
                            temp_frame = fp.process_frame_v2(temp_frame)
                    else:
                        temp_frame = fp.process_frame_v2(temp_frame)

            current_time = time.time()
            frame_count += 1
            if current_time - prev_time >= fps_update_interval:
                fps = frame_count / (current_time - prev_time)
                frame_count = 0
                prev_time = current_time

            # Webcam effects run after face swap/enhancement so the face stays
            # sharp when background blur is enabled.
            fx_cfg = modules.globals.fx_settings
            eyes = None
            face_payload = None
            want_laser = bool(fx_cfg.get("laser_eyes"))
            want_mask = str(fx_cfg.get("mask", "none")) != "none"
            if (want_laser or want_mask) and cached_faces:
                pts = []
                infos = []
                for face in cached_faces[:6]:
                    kps = getattr(face, "kps", None)
                    if kps is None or len(kps) < 2:
                        continue
                    pts.append((float(kps[0][0]), float(kps[0][1])))
                    pts.append((float(kps[1][0]), float(kps[1][1])))
                    if len(kps) >= 5:
                        bbox = getattr(face, "bbox", None)
                        infos.append({
                            "kps": [(float(p[0]), float(p[1])) for p in kps[:5]],
                            "bbox": [float(v) for v in bbox[:4]] if bbox is not None else None,
                        })
                eyes = pts or None
                face_payload = infos or None
            temp_frame = webcam_effects.apply(
                temp_frame, modules.globals.fx_settings, eyes=eyes, faces=face_payload
            )

            if modules.globals.show_fps:
                cv2.putText(
                    temp_frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2,
                )

            try:
                self._pq.put_nowait(temp_frame)
            except queue.Full:
                try:
                    self._pq.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self._pq.put_nowait(temp_frame)
                except queue.Full:
                    pass

        if async_swapper is not None:
            async_swapper.close()


class WebcamPreviewWindow(QWidget):
    def __init__(self, camera_index: int):
        super().__init__()
        self.setWindowTitle("Live Preview")
        self.resize(PREVIEW_DEFAULT_WIDTH, PREVIEW_DEFAULT_HEIGHT)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._image_label = QLabel()
        self._image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout.addWidget(self._image_label, 1)

        self._cap = VideoCapturer(camera_index)
        req_w, req_h = modules.globals.capture_resolution
        if not self._cap.start(req_w, req_h, 60):
            update_status("Failed to start camera")
            QTimer.singleShot(0, self.close)
            return

        camera_fps = self._cap.actual_fps
        print(
            f"[webcam] Camera running at {self._cap.actual_width}x"
            f"{self._cap.actual_height}@{camera_fps:.0f}fps"
        )

        self._capture_queue: queue.Queue = queue.Queue(maxsize=2)
        self._processed_queue: queue.Queue = queue.Queue(maxsize=2)
        self._stop_event = threading.Event()

        self._capture_worker = _CaptureWorker(
            self._cap, self._capture_queue, self._stop_event
        )
        self._processing_worker = _ProcessingWorker(
            self._capture_queue, self._processed_queue, self._stop_event, camera_fps
        )
        self._capture_worker.start()
        self._processing_worker.start()

        self._vcam = _VIRTUAL_CAMERA
        self._last_vcam_send = 0.0
        if modules.globals.virtual_camera:
            if _vcam_start() or self._vcam.active:
                update_status(
                    f"Virtual camera active: {self._vcam.device} — select it in Discord"
                )
            else:
                update_status(
                    "Virtual camera failed to start: " + self._vcam.error[:160]
                )

        # Poll at ~2x camera fps so we never block but also don't burn CPU.
        poll_ms = max(1, min(16, int(500 / max(camera_fps, 1))))
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(poll_ms)

    def _tick(self) -> None:
        if self._stop_event.is_set():
            self.close()
            return
        try:
            bgr_frame = self._processed_queue.get_nowait()
        except queue.Empty:
            return
        vcam = getattr(self, "_vcam", None)
        if vcam is not None and vcam.active:
            now = time.time()
            if now - self._last_vcam_send >= 1.0 / 30.0:
                vcam.send(bgr_frame)
                self._last_vcam_send = now
        bgr_frame = fit_image_to_size(bgr_frame, self.width(), self.height())
        self._image_label.setPixmap(_bgr_to_qpixmap(bgr_frame))

    def closeEvent(self, event) -> None:
        # __init__ can bail out before these exist (e.g. the camera fails to open),
        # and closeEvent still runs.
        stop_event = getattr(self, "_stop_event", None)
        if stop_event is not None:
            stop_event.set()
        timer = getattr(self, "_timer", None)
        if timer is not None:
            try:
                timer.stop()
            except Exception:
                pass
        # The virtual camera stays open so Discord still sees it after Live
        # closes; the main window then feeds it a placeholder frame.
        # Shutdown has to actually complete. Qt aborts the process when a
        # running QThread is destroyed, and holding a straggler in a module
        # global only moves that abort to interpreter exit. Both loops re-check
        # the stop flag between bounded operations (a camera read, a 50ms queue
        # get, one inference), so waiting terminates; a first-time model load
        # is simply slow, which is what the grace period absorbs quietly.
        for name in ("_capture_worker", "_processing_worker"):
            worker = getattr(self, name, None)
            if worker is None:
                continue
            if not worker.wait(WORKER_SHUTDOWN_GRACE_MS):
                print(
                    f"[webcam] still waiting for {name[1:]} to stop...",
                    flush=True,
                )
                worker.wait()
        # Only now: releasing the capture while the capture thread could still
        # be inside cap.read() is not safe.
        cap = getattr(self, "_cap", None)
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        global _WEBCAM_PREVIEW
        if _WEBCAM_PREVIEW is self:
            _WEBCAM_PREVIEW = None
        event.accept()


def _open_webcam_preview(camera_index: int) -> None:
    global _WEBCAM_PREVIEW
    if _WEBCAM_PREVIEW is not None:
        _WEBCAM_PREVIEW.close()
    _WEBCAM_PREVIEW = WebcamPreviewWindow(camera_index)
    _WEBCAM_PREVIEW.show()


# ─── mapper dialogs (image/video + live) ────────────────────────────────


def _make_thumb(cv2_img: np.ndarray) -> QPixmap:
    rgb = gpu_cvt_color(cv2_img, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb).resize(
        (MAPPER_PREVIEW_SIZE, MAPPER_PREVIEW_SIZE), Image.LANCZOS
    )
    return _pil_to_qpixmap(image)


class MapperDialog(QDialog):
    """Source × Target mapper for image / video processing."""

    def __init__(self, start_cb: Callable, mapping: list):
        super().__init__(_MAIN)
        self._start_cb = start_cb
        self._map = mapping
        self.setWindowTitle(_("Source x Target Mapper"))
        self.resize(POPUP_WIDTH, POPUP_HEIGHT)
        layout = QVBoxLayout(self)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        layout.addWidget(self._scroll, 1)

        self._status = QLabel("")
        self._status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._status)

        btn_submit = QPushButton(_("Submit"))
        btn_submit.clicked.connect(self._on_submit)
        layout.addWidget(btn_submit, alignment=Qt.AlignmentFlag.AlignCenter)

        self._rebuild()

    def set_status(self, text: str) -> None:
        self._status.setText(_(text))

    def _rebuild(self) -> None:
        body = QWidget()
        grid = QGridLayout(body)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        for item in self._map:
            row = item["id"]
            btn = QPushButton(_("Select source image"))
            btn.setFixedWidth(200)
            btn.clicked.connect(lambda _c, n=row: self._select_source(n))
            grid.addWidget(btn, row, 0)

            src_label = QLabel(f"S-{row}")
            src_label.setFixedSize(MAPPER_PREVIEW_SIZE, MAPPER_PREVIEW_SIZE)
            src_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            src_label.setStyleSheet("border: 1px dashed #555;")
            grid.addWidget(src_label, row, 1)
            if "source" in item:
                src_label.setPixmap(_make_thumb(item["source"]["cv2"]))
                src_label.setText("")

            x_label = QLabel("×")
            x_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(x_label, row, 2)

            tgt_label = QLabel(f"T-{row}")
            tgt_label.setFixedSize(MAPPER_PREVIEW_SIZE, MAPPER_PREVIEW_SIZE)
            tgt_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            tgt_label.setStyleSheet("border: 1px solid #555;")
            grid.addWidget(tgt_label, row, 3)
            if "target" in item:
                tgt_label.setPixmap(_make_thumb(item["target"]["cv2"]))
                tgt_label.setText("")

        grid.setRowStretch(grid.rowCount(), 1)
        self._scroll.setWidget(body)

    def _select_source(self, row: int) -> None:
        path, _f = QFileDialog.getOpenFileName(
            self, _("select an source image"),
            _RECENT_SOURCE_DIR or "",
            _IMAGE_FILE_FILTER,
        )
        if not path:
            return
        cv2_img = imread_unicode(path)
        face = get_one_face(cv2_img)
        if face is None:
            self.set_status("Face could not be detected in last upload!")
            return
        x_min, y_min, x_max, y_max = face["bbox"]
        self._map[row]["source"] = {
            "cv2": cv2_img[int(y_min):int(y_max), int(x_min):int(x_max)],
            "face": face,
        }
        self._rebuild()

    def _on_submit(self) -> None:
        if has_valid_map():
            self.accept()
            _MAIN._select_output_and_start()
        else:
            self.set_status("Atleast 1 source with target is required!")


class LiveMapperDialog(QDialog):
    """Source × Target mapper for live webcam mode."""

    def __init__(self, camera_index: int, mapping: list):
        super().__init__(_MAIN)
        self._camera_index = camera_index
        self._map = mapping
        self.setWindowTitle(_("Source x Target Mapper"))
        self.resize(POPUP_LIVE_WIDTH, POPUP_LIVE_HEIGHT)
        layout = QVBoxLayout(self)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        layout.addWidget(self._scroll, 1)

        self._status = QLabel("")
        self._status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self._status)

        btn_row = QHBoxLayout()
        for text, slot in (
            (_("Add"), self._on_add),
            (_("Clear"), self._on_clear),
            (_("Submit"), self._on_submit),
        ):
            b = QPushButton(text)
            b.clicked.connect(slot)
            btn_row.addWidget(b)
        layout.addLayout(btn_row)

        self._rebuild()

    def set_status(self, text: str) -> None:
        self._status.setText(_(text))

    def _rebuild(self) -> None:
        body = QWidget()
        grid = QGridLayout(body)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(10)
        for item in self._map:
            row = item["id"]
            btn_s = QPushButton(_("Select source image"))
            btn_s.setFixedWidth(200)
            btn_s.clicked.connect(lambda _c, n=row: self._select_face(n, "source"))
            grid.addWidget(btn_s, row, 0)

            src_label = QLabel(f"S-{row}")
            src_label.setFixedSize(MAPPER_PREVIEW_SIZE, MAPPER_PREVIEW_SIZE)
            src_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            src_label.setStyleSheet("border: 1px dashed #555;")
            grid.addWidget(src_label, row, 1)
            if "source" in item:
                src_label.setPixmap(_make_thumb(item["source"]["cv2"]))
                src_label.setText("")

            x_label = QLabel("×")
            x_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            grid.addWidget(x_label, row, 2)

            btn_t = QPushButton(_("Select target image"))
            btn_t.setFixedWidth(200)
            btn_t.clicked.connect(lambda _c, n=row: self._select_face(n, "target"))
            grid.addWidget(btn_t, row, 3)

            tgt_label = QLabel(f"T-{row}")
            tgt_label.setFixedSize(MAPPER_PREVIEW_SIZE, MAPPER_PREVIEW_SIZE)
            tgt_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            tgt_label.setStyleSheet("border: 1px dashed #555;")
            grid.addWidget(tgt_label, row, 4)
            if "target" in item:
                tgt_label.setPixmap(_make_thumb(item["target"]["cv2"]))
                tgt_label.setText("")

        grid.setRowStretch(grid.rowCount(), 1)
        self._scroll.setWidget(body)

    def _select_face(self, row: int, kind: str) -> None:
        path, _f = QFileDialog.getOpenFileName(
            self, _("select an source image"),
            _RECENT_SOURCE_DIR or "",
            _IMAGE_FILE_FILTER,
        )
        if not path:
            return
        cv2_img = imread_unicode(path)
        face = get_one_face(cv2_img)
        if face is None:
            self.set_status("Face could not be detected in last upload!")
            return
        x_min, y_min, x_max, y_max = face["bbox"]
        self._map[row][kind] = {
            "cv2": cv2_img[int(y_min):int(y_max), int(x_min):int(x_max)],
            "face": face,
        }
        self._rebuild()

    def _on_add(self) -> None:
        add_blank_map()
        self._rebuild()
        self.set_status("Please provide mapping!")

    def _on_clear(self) -> None:
        for item in self._map:
            item.pop("source", None)
            item.pop("target", None)
        self._rebuild()
        self.set_status("All mappings cleared!")

    def _on_submit(self) -> None:
        if has_valid_map():
            simplify_maps()
            self.set_status("Mappings successfully submitted!")
            self.accept()
            _open_webcam_preview(self._camera_index)
        else:
            self.set_status("At least 1 source with target is required!")


def _open_mapper_dialog(start_cb: Callable, mapping: list) -> None:
    global _MAPPER
    close_mapper_window()
    _MAPPER = MapperDialog(start_cb, mapping)
    _MAPPER.show()


def _open_live_mapper_dialog(camera_index: int, mapping: list) -> None:
    global _LIVE_MAPPER
    close_mapper_window()
    _LIVE_MAPPER = LiveMapperDialog(camera_index, mapping)
    _LIVE_MAPPER.show()


def close_mapper_window() -> None:
    global _MAPPER, _LIVE_MAPPER
    if _MAPPER is not None:
        _MAPPER.close()
        _MAPPER = None
    if _LIVE_MAPPER is not None:
        _LIVE_MAPPER.close()
        _LIVE_MAPPER = None


# ─── entry point ─────────────────────────────────────────────────────────


def _close_live_windows() -> None:
    """Close every window that owns worker threads, so the threads stop."""
    for win in (_WEBCAM_PREVIEW, _LIVE_MAPPER):
        if win is None:
            continue
        try:
            win.close()
        except Exception:
            pass


# ─── simple window (minimal one-screen interface) ────────────────────────

SIMPLE_WIDTH = 560
SIMPLE_HEIGHT = 720
SIMPLE_TILE = 140

_SIMPLE_QSS = """
#simpleRoot {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 #0c1528, stop:0.55 #131a36, stop:1 #221440);
}
#simpleRoot QLabel { color: #eef4ff; background: transparent; }
#simpleRoot QLabel#simpleTitle { font-size: 21pt; font-weight: 800; }
#simpleRoot QLabel#simpleSubtitle { color: #a8bbd8; font-size: 10pt; }
#simpleRoot QLabel#simpleSection { color: #8fd6ff; font-size: 10pt; font-weight: 700; }
#simpleRoot QLabel#simpleTile {
    background: rgba(255, 255, 255, 16);
    border: 2px dashed rgba(255, 255, 255, 72);
    border-radius: 20px;
    color: #b9cbe4;
}
#simpleRoot QLabel#simpleStatus {
    color: #9fe4ff;
    font-size: 10pt;
    padding: 4px 2px;
}
#simpleRoot QPushButton {
    background: rgba(255, 255, 255, 26);
    color: #f2f7ff;
    border: 1px solid rgba(255, 255, 255, 80);
    border-radius: 14px;
    padding: 12px 18px;
    font-weight: 600;
    font-size: 10.5pt;
}
#simpleRoot QPushButton:hover {
    background: rgba(255, 255, 255, 48);
    border-color: #69d7ff;
}
#simpleRoot QPushButton:pressed { background: rgba(110, 170, 255, 90); }
#simpleRoot QPushButton:disabled {
    background: rgba(255, 255, 255, 12);
    color: #7f93b0;
    border-color: transparent;
}
#simpleRoot QPushButton#simplePrimary {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 #38b2ff, stop:1 #9061ff);
    border: 1px solid rgba(255, 255, 255, 130);
    border-radius: 18px;
    font-size: 13.5pt;
    font-weight: 800;
    padding: 16px 20px;
}
#simpleRoot QPushButton#simplePrimary:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 #63caff, stop:1 #a886ff);
}
#simpleRoot QPushButton#simplePrimary:disabled {
    background: rgba(255, 255, 255, 14);
    color: #7f93b0;
    border-color: transparent;
}
#simpleRoot QPushButton#simpleAccent {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 rgba(56, 178, 255, 235), stop:1 rgba(144, 97, 255, 235));
    border: 1px solid rgba(255, 255, 255, 120);
}
#simpleRoot QPushButton#simpleAccent:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
        stop:0 rgba(99, 202, 255, 250), stop:1 rgba(168, 134, 255, 250));
}
#simpleRoot QPushButton#simpleGhost {
    background: transparent;
    border: none;
    color: #9db4d4;
    font-weight: 500;
    font-size: 10pt;
    padding: 6px 8px;
}
#simpleRoot QPushButton#simpleGhost:hover { color: #ffffff; }
#simpleRoot QComboBox {
    background: rgba(255, 255, 255, 24);
    color: #eef4ff;
    border: 1px solid rgba(255, 255, 255, 72);
    border-radius: 12px;
    padding: 10px 14px;
    min-height: 24px;
}
#simpleRoot QComboBox:hover { border-color: #69d7ff; }
#simpleRoot QComboBox QAbstractItemView {
    background: #14223d;
    color: #eef4ff;
    border: 1px solid rgba(255, 255, 255, 60);
    selection-background-color: #3f9dff;
    selection-color: #ffffff;
}
"""


class SimpleWindow(QMainWindow):
    """Minimal one-screen interface: pick a face, pick a target, press Start.

    Everything advanced (options, refinement, enhancers, effects, design)
    keeps its defaults from switch_states.json; the full interface stays one
    click away.
    """

    def __init__(
        self,
        start_cb: Callable,
        destroy_cb: Callable,
        on_switch_mode: Optional[Callable[[str], None]] = None,
    ):
        super().__init__()
        self._start_cb = start_cb
        self._destroy_cb = destroy_cb
        self._on_switch_mode = on_switch_mode
        self._allow_close = False
        self._polished = False

        self.setWindowTitle(f"{modules.metadata.name} — " + _("Simple"))
        self.setMinimumSize(SIMPLE_WIDTH, SIMPLE_HEIGHT)

        root = QWidget()
        root.setObjectName("simpleRoot")
        root.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        root.setStyleSheet(_SIMPLE_QSS)
        self.setCentralWidget(root)

        lay = QVBoxLayout(root)
        lay.setContentsMargins(26, 24, 26, 18)
        lay.setSpacing(14)

        title = QLabel("Deep Live Cam")
        title.setObjectName("simpleTitle")
        lay.addWidget(title)
        subtitle = QLabel(_("Choose a face and a video or photo — then press one button."))
        subtitle.setObjectName("simpleSubtitle")
        subtitle.setWordWrap(True)
        lay.addWidget(subtitle)

        # Source / target tiles
        tiles = QHBoxLayout()
        tiles.setSpacing(16)

        src_col = QVBoxLayout()
        src_col.setSpacing(10)
        self.source_label = QLabel(_("Face"))
        self.source_label.setObjectName("simpleTile")
        self.source_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.source_label.setFixedSize(SIMPLE_TILE, SIMPLE_TILE)
        src_col.addWidget(self.source_label, alignment=Qt.AlignmentFlag.AlignCenter)
        self.btn_select_source = QPushButton(_("Choose face photo"))
        self.btn_select_source.clicked.connect(self._on_select_source)
        src_col.addWidget(self.btn_select_source)

        tgt_col = QVBoxLayout()
        tgt_col.setSpacing(10)
        self.target_label = QLabel(_("Target"))
        self.target_label.setObjectName("simpleTile")
        self.target_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.target_label.setFixedSize(SIMPLE_TILE, SIMPLE_TILE)
        tgt_col.addWidget(self.target_label, alignment=Qt.AlignmentFlag.AlignCenter)
        self.btn_select_target = QPushButton(_("Choose photo or video"))
        self.btn_select_target.clicked.connect(self._on_select_target)
        tgt_col.addWidget(self.btn_select_target)

        tiles.addLayout(src_col, 1)
        tiles.addLayout(tgt_col, 1)
        lay.addLayout(tiles)

        # Main action
        self.btn_start = QPushButton("▶  " + _("Process file"))
        self.btn_start.setObjectName("simplePrimary")
        self.btn_start.setMinimumHeight(58)
        self.btn_start.setToolTip(_(
            "Swap the face on the chosen photo or video and save the result"
        ))
        self.btn_start.clicked.connect(self._on_start)
        lay.addWidget(self.btn_start)

        # Live section
        live_title = QLabel(_("Camera / Live"))
        live_title.setObjectName("simpleSection")
        lay.addWidget(live_title)

        live_row = QHBoxLayout()
        live_row.setSpacing(10)
        self._camera_indices, self._camera_names = get_available_cameras()
        self.cb_camera = QComboBox()
        if not self._camera_names or self._camera_names[0] == "No cameras found":
            self.cb_camera.addItem("No cameras found")
            self.cb_camera.setEnabled(False)
            cam_ok = False
        else:
            self.cb_camera.addItems(self._camera_names)
            cam_ok = True
        live_row.addWidget(self.cb_camera, 1)
        self.btn_live = QPushButton(_("Live"))
        self.btn_live.setObjectName("simpleAccent")
        self.btn_live.setMinimumHeight(46)
        self.btn_live.setEnabled(cam_ok)
        self.btn_live.setToolTip(_("Start real-time face swap using webcam"))
        self.btn_live.clicked.connect(self._on_live)
        live_row.addWidget(self.btn_live)
        lay.addLayout(live_row)

        self._status_label = QLabel("")
        self._status_label.setObjectName("simpleStatus")
        self._status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status_label.setWordWrap(True)
        lay.addWidget(self._status_label)
        lay.addStretch(1)

        footer = QHBoxLayout()
        self.btn_full = QPushButton(_("Full interface"))
        self.btn_full.setObjectName("simpleGhost")
        self.btn_full.setToolTip(
            _("Open the full interface: options, enhancers, effects and themes")
        )
        self.btn_full.clicked.connect(lambda: self._request_switch("full"))
        footer.addWidget(self.btn_full)
        footer.addStretch(1)
        lay.addLayout(footer)

    # -- window plumbing ----------------------------------------------------
    def showEvent(self, event):
        super().showEvent(event)
        if not self._polished:
            self._polished = True
            glass.polish_window(self)

    def closeEvent(self, event):
        if not self._allow_close:
            self._destroy_cb()

    def set_status(self, text: str) -> None:
        self._status_label.setText(text)

    def _request_switch(self, mode: str) -> None:
        if self._on_switch_mode is not None:
            self._on_switch_mode(mode)

    # -- slots --------------------------------------------------------------
    def _on_select_source(self) -> None:
        global _RECENT_SOURCE_DIR
        if _PREVIEW is not None:
            _PREVIEW.hide()
        path, _filter = QFileDialog.getOpenFileName(
            self, _("select an source image"),
            _RECENT_SOURCE_DIR or "",
            _IMAGE_FILE_FILTER,
        )
        if path and is_image(path):
            modules.globals.source_path = path
            _RECENT_SOURCE_DIR = os.path.dirname(path)
            self.source_label.setPixmap(render_image_preview(path, (SIMPLE_TILE, SIMPLE_TILE)))
            self.source_label.setText("")
        elif not path:
            return
        else:
            modules.globals.source_path = None
            self.source_label.clear()
            self.source_label.setText(_("Face"))

    def _on_select_target(self) -> None:
        global _RECENT_TARGET_DIR
        if _PREVIEW is not None:
            _PREVIEW.hide()
        path, _filter = QFileDialog.getOpenFileName(
            self, _("select an target image or video"),
            _RECENT_TARGET_DIR or "",
            _MEDIA_FILE_FILTER,
        )
        if not path:
            return
        if is_image(path):
            modules.globals.target_path = path
            _RECENT_TARGET_DIR = os.path.dirname(path)
            self.target_label.setPixmap(render_image_preview(path, (SIMPLE_TILE, SIMPLE_TILE)))
            self.target_label.setText("")
        elif is_video(path):
            modules.globals.target_path = path
            _RECENT_TARGET_DIR = os.path.dirname(path)
            pm = render_video_preview(path, (SIMPLE_TILE, SIMPLE_TILE))
            if pm:
                self.target_label.setPixmap(pm)
                self.target_label.setText("")
        else:
            modules.globals.target_path = None
            self.target_label.clear()
            self.target_label.setText(_("Target"))

    def _on_start(self) -> None:
        if not modules.globals.source_path:
            update_status(_("Please select a source image first"))
            return
        if not modules.globals.target_path:
            update_status(_("Please select a target image or video first"))
            return
        if modules.globals.map_faces:
            # Face mapping needs the full interface (mapper dialog flow).
            update_status(_("Map faces is on: switching to the full interface."))
            self._request_switch("full")
            return
        self._select_output_and_start()

    def _select_output_and_start(self) -> None:
        _pick_output_and_start(self, self._start_cb)

    def _on_live(self) -> None:
        idx = self.cb_camera.currentIndex()
        if idx < 0 or idx >= len(self._camera_indices):
            update_status("No camera available")
            return
        _start_live(self._camera_indices[idx])


# The landscape tabbed main window and compact simple window live in
# modules/ui_shell.py; re-export them here (this replaces the earlier
# vertical classes defined above, which stay as dead fallbacks).
from modules.ui_shell import MainWindow, SimpleWindow  # noqa: E402,F811


class _Window:
    """Thin wrapper exposing .mainloop() for core.py compatibility.

    Also owns switching between the full and the simple interface: the old
    window is closed without triggering destroy() and the new one is built
    from the same callbacks and status bridge.
    """

    def __init__(
        self,
        app: QApplication,
        start_cb: Callable[[], None],
        destroy_cb: Callable[[], None],
    ):
        self._app = app
        self._start_cb = start_cb
        self._destroy_cb = destroy_cb
        self._main: Optional[QMainWindow] = None

    def _build_window(self, mode: str) -> QMainWindow:
        global _MAIN
        if mode == "simple":
            win = SimpleWindow(self._start_cb, self._destroy_cb, self._request_mode)
        else:
            win = MainWindow(self._start_cb, self._destroy_cb, self._request_mode)
        _MAIN = win
        if _BRIDGE is not None:
            _BRIDGE.statusChanged.connect(win.set_status)
        return win

    def _request_mode(self, mode: str) -> None:
        mode = "simple" if mode == "simple" else "full"
        if self._main is not None and mode == modules.globals.ui_mode:
            return
        modules.globals.ui_mode = mode
        save_switch_states()
        old = self._main
        if old is not None and _BRIDGE is not None:
            try:
                _BRIDGE.statusChanged.disconnect(old.set_status)
            except (RuntimeError, TypeError):
                pass
        self._main = self._build_window(mode)
        self._main.show()
        if old is not None:
            old._allow_close = True
            old.close()
            old.deleteLater()

    def mainloop(self) -> None:
        self._main.show()
        self._app.exec()


def init(
    start: Callable[[], None], destroy: Callable[[], None], lang: str
) -> _Window:
    global _APP, _MAIN, _PREVIEW, _LANG, _BRIDGE

    _LANG = LanguageManager(lang)
    if QApplication.instance() is None:
        _APP = QApplication(sys.argv)
    else:
        _APP = QApplication.instance()
    load_switch_states()
    if modules.globals.ui_mode_cli:
        modules.globals.ui_mode = modules.globals.ui_mode_cli
    themes.apply_theme(_APP, modules.globals.theme)

    _BRIDGE = _UIBridge()
    def _destroy_with_cleanup(*args, **kwargs):
        # core.destroy() ends in a bare quit(), which raises SystemExit and tears
        # the interpreter down without unwinding Qt. Destroying a running QThread
        # is fatal in Qt, so stop the live-preview workers before that happens.
        _close_live_windows()
        _VIRTUAL_CAMERA.close()
        return destroy(*args, **kwargs)

    holder = _Window(_APP, start, _destroy_with_cleanup)
    # Route status updates onto the UI thread regardless of caller.
    holder._main = holder._build_window(modules.globals.ui_mode)
    _PREVIEW = PreviewWindow()

    return holder
