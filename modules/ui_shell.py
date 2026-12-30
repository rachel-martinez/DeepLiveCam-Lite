"""Horizontal Explorer-styled main window and compact simple window.

Both windows live here so ``modules/ui.py`` can keep its public helpers and
re-export these classes at the bottom of the module.  The ui module is
imported lazily (``_ui()``) to avoid a circular import at start-up.
"""

from __future__ import annotations

import os
import tempfile
import webbrowser
from typing import Callable, List, Optional, Tuple

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

import modules.globals
import modules.metadata
from modules import glass, themes, webcam_effects
from modules.utilities import has_image_extension, is_image, is_video

WIN_WIDTH, WIN_HEIGHT = 1024, 660
WIN_MIN_WIDTH, WIN_MIN_HEIGHT = 900, 580
TILE = 150
_BG_FILTER = "Images (*.png *.jpg *.jpeg *.webp *.bmp)"


def _ui():
    """Lazily return the modules.ui module (avoids circular imports)."""
    from modules import ui as ui_mod
    return ui_mod


def _(text: str) -> str:
    return _ui()._(text)


def _mk_slider(lo: int, hi: int, value: int, on_change, tip: str = "") -> QSlider:
    s = QSlider(Qt.Orientation.Horizontal)
    s.setRange(int(lo), int(hi))
    s.setValue(int(value))
    s.valueChanged.connect(on_change)
    if tip:
        s.setToolTip(tip)
    return s


def _mk_check(text: str, value: bool, on_change, tip: str = "") -> QCheckBox:
    cb = QCheckBox(text)
    cb.setChecked(bool(value))
    cb.toggled.connect(on_change)
    if tip:
        cb.setToolTip(tip)
    return cb


def _bg_label(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0].replace("_", " ").title()


class MainWindow(QMainWindow):
    """Landscape window: previews on the left, tabbed settings on the right."""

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
        self._applying_state = False
        self._fx = modules.globals.fx_settings

        self.setWindowTitle(
            f"{modules.metadata.name} {modules.metadata.version} {modules.metadata.edition}"
        )
        self.setMinimumSize(WIN_MIN_WIDTH, WIN_MIN_HEIGHT)
        self.resize(WIN_WIDTH, WIN_HEIGHT)

        root = glass.GlassBackdrop()
        self._root = root
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(10, 8, 10, 10)
        outer.setSpacing(10)
        outer.addWidget(self._build_left_panel(), 0)

        self._tabs = QTabWidget()
        self._tabs.addTab(self._build_tab_main(), _("Main"))
        self._tabs.addTab(self._build_tab_live(), _("Camera && Live"))
        self._tabs.addTab(self._build_tab_effects(), _("Effects && Background"))
        self._tabs.addTab(self._build_tab_design(), _("Design"))
        self._tabs.addTab(self._build_tab_advanced(), _("Advanced"))
        outer.addWidget(self._tabs, 1)

        # Keep the virtual camera alive from app start: Discord sees a camera
        # immediately, and Live frames replace the placeholder automatically.
        self._vcam_timer = QTimer(self)
        self._vcam_timer.timeout.connect(self._tick_vcam)
        self._vcam_timer.start(33)
        if modules.globals.virtual_camera:
            _ui()._vcam_start()

    # ── left panel ───────────────────────────────────────────────────────

    def _build_left_panel(self) -> glass.GlassCard:
        u = _ui()
        card = glass.GlassCard(_("Source && Target"))
        v = QVBoxLayout()
        card.setLayout(v)

        tiles = QHBoxLayout()
        tiles.setSpacing(8)
        self.source_label = u._make_image_drop(_("Source face"), (TILE, TILE))
        self.target_label = u._make_image_drop(_("Target"), (TILE, TILE))
        self.btn_swap = QPushButton("⇄")
        self.btn_swap.setObjectName("secondary")
        self.btn_swap.setFixedSize(32, 32)
        self.btn_swap.setToolTip(_("Swap source and target images"))
        self.btn_swap.clicked.connect(self._on_swap_paths)
        tiles.addWidget(self.source_label)
        tiles.addWidget(self.btn_swap, 0, Qt.AlignmentFlag.AlignCenter)
        tiles.addWidget(self.target_label)
        v.addLayout(tiles)

        row = QHBoxLayout()
        row.setSpacing(6)
        self.btn_select_source = QPushButton(_("Select a face"))
        self.btn_select_source.setToolTip(
            _("Choose the source face image to swap onto the target")
        )
        self.btn_select_source.clicked.connect(self._on_select_source)
        self.btn_select_target = QPushButton(_("Select a target"))
        self.btn_select_target.setToolTip(
            _("Choose the target image or video to apply face swap to")
        )
        self.btn_select_target.clicked.connect(self._on_select_target)
        row.addWidget(self.btn_select_source)
        row.addWidget(self.btn_select_target)
        v.addLayout(row)

        self.btn_start = QPushButton(_("Start"))
        self.btn_start.setObjectName("accent")
        self.btn_start.setMinimumHeight(42)
        self.btn_start.setToolTip(
            _("Begin processing the target image/video with selected face")
        )
        self.btn_start.clicked.connect(self._on_start)
        v.addWidget(self.btn_start)

        row = QHBoxLayout()
        row.setSpacing(6)
        self.btn_preview = QPushButton(_("Preview"))
        self.btn_preview.setObjectName("secondary")
        self.btn_preview.clicked.connect(self._on_preview)
        self.btn_destroy = QPushButton(_("Destroy"))
        self.btn_destroy.setObjectName("danger")
        self.btn_destroy.setToolTip(_("Stop processing and close the application"))
        self.btn_destroy.clicked.connect(lambda: self._destroy_cb())
        row.addWidget(self.btn_preview)
        row.addWidget(self.btn_destroy)
        v.addLayout(row)

        cam_row = QHBoxLayout()
        cam_row.setSpacing(6)
        self._camera_indices, self._camera_names = u.get_available_cameras()
        self.cb_camera = QComboBox()
        if not self._camera_names or self._camera_names[0] == "No cameras found":
            self.cb_camera.addItem("No cameras found")
            self.cb_camera.setEnabled(False)
            cam_ok = False
        else:
            self.cb_camera.addItems(self._camera_names)
            cam_ok = True
        self.cb_camera.setToolTip(_("Select which camera to use for live mode"))
        cam_row.addWidget(QLabel(_("Camera:")))
        cam_row.addWidget(self.cb_camera, 1)
        self.btn_live = QPushButton(_("Live"))
        self.btn_live.setObjectName("accent")
        self.btn_live.setEnabled(cam_ok)
        self.btn_live.setToolTip(_("Start real-time face swap using webcam"))
        self.btn_live.clicked.connect(self._on_live)
        cam_row.addWidget(self.btn_live)
        v.addLayout(cam_row)

        self._status_label = QLabel("")
        self._status_label.setObjectName("statusLabel")
        self._status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status_label.setWordWrap(True)
        self._status_label.setMinimumHeight(30)
        v.addWidget(self._status_label)

        footer = QLabel("Deep Live Cam")
        footer.setObjectName("linkLabel")
        footer.setAlignment(Qt.AlignmentFlag.AlignCenter)
        footer.setCursor(Qt.CursorShape.PointingHandCursor)
        footer.mousePressEvent = lambda _e: webbrowser.open("https://deeplivecam.net")
        v.addWidget(footer)

        card.setFixedWidth(408)
        return card

    # ── tab: main ────────────────────────────────────────────────────────

    def _opt_switch(self, field: str, label: str, tip: str) -> QCheckBox:
        def _apply(v, f=field):
            setattr(modules.globals, f, bool(v))
            _ui().save_switch_states()
        return _mk_check(
            _(label), getattr(modules.globals, field), _apply, _(tip)
        )

    def _build_tab_main(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(6, 8, 6, 6)
        lay.setSpacing(8)

        proc = QGroupBox(_("Processing"))
        grid = QGridLayout(proc)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(3)
        items = [
            self._opt_switch("keep_fps", "Keep fps",
                             "Output video keeps the original frame rate"),
            self._opt_switch("keep_audio", "Keep audio",
                             "Copy audio track from the source video to output"),
            self._opt_switch("keep_frames", "Keep frames",
                             "Keep extracted frames on disk after processing"),
            self._opt_switch("nsfw_filter", "NSFW filter",
                             "Block NSFW target files before processing"),
            self._opt_switch("show_fps", "Show FPS",
                             "Display frames-per-second counter on the live preview"),
            self._opt_switch("many_faces", "Many faces",
                             "Swap every detected face, not just the primary one"),
            self._opt_switch("poisson_blend", "Poisson Blend",
                             "Blend face edges smoothly using Poisson blending"),
            self._opt_switch("color_correction", "Fix Blueish Cam",
                             "Fix blue/green color cast from some webcams"),
        ]
        self.sw_map_faces = _mk_check(
            _("Map faces"), modules.globals.map_faces,
            self._on_map_faces_toggled,
            _("Manually assign which source face maps to which target face"),
        )
        items.append(self.sw_map_faces)
        for i, w in enumerate(items):
            grid.addWidget(w, i // 2, i % 2)

        row = (len(items) + 1) // 2
        grid.addWidget(QLabel(_("Face Enhancer:")), row, 0)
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
        self.cb_enhancer.setToolTip(
            _("Select a face enhancement model (None = no enhancement)")
        )
        grid.addWidget(self.cb_enhancer, row, 1)

        grid.addWidget(QLabel(_("Video encoder:")), row + 1, 0)
        self.cb_encoder = QComboBox()
        self._encoders = ["libx264", "libx265", "libvpx-vp9"]
        self.cb_encoder.addItems(self._encoders)
        enc = modules.globals.video_encoder or "libx264"
        self.cb_encoder.setCurrentText(enc if enc in self._encoders else "libx264")
        self.cb_encoder.currentTextChanged.connect(self._on_encoder_change)
        grid.addWidget(self.cb_encoder, row + 1, 1)
        lay.addWidget(proc)

        refine = QGroupBox(_("Refinement"))
        g2 = QGridLayout(refine)
        g2.setHorizontalSpacing(10)
        g2.setVerticalSpacing(6)
        g2.addWidget(QLabel(_("Transparency")), 0, 0)
        self.s_transparency = _mk_slider(
            0, 100, int(round(getattr(modules.globals, "opacity", 1.0) * 100)),
            self._on_transparency_change,
            _("Blend between original and swapped face (0% = original, 100% = fully swapped)"),
        )
        g2.addWidget(self.s_transparency, 0, 1)
        g2.addWidget(QLabel(_("Sharpness")), 1, 0)
        self.s_sharpness = _mk_slider(
            0, 50, int(round(getattr(modules.globals, "sharpness", 0.0) * 10)),
            self._on_sharpness_change, _("Sharpen the enhanced face output"),
        )
        g2.addWidget(self.s_sharpness, 1, 1)
        g2.addWidget(QLabel(_("Mouth Mask")), 2, 0)
        self.s_mouth = _mk_slider(
            0, 100, 0, self._on_mouth_mask_change,
            _("0 = use swapped mouth, 100 = expose original mouth to chin area"),
        )
        self.s_mouth.sliderPressed.connect(self._on_mouth_mask_pressed)
        self.s_mouth.sliderReleased.connect(self._on_mouth_mask_released)
        g2.addWidget(self.s_mouth, 2, 1)
        g2.addWidget(QLabel(_("Video quality")), 3, 0)
        q = modules.globals.video_quality
        q = int(q) if isinstance(q, int) else 18
        self.s_quality = _mk_slider(
            0, 51, q, self._on_quality_change,
            _("Lower CRF = better quality and bigger file"),
        )
        g2.addWidget(self.s_quality, 3, 1)
        g2.setColumnStretch(1, 1)
        lay.addWidget(refine)
        lay.addStretch(1)
        return page

    # ── tab: camera & live ───────────────────────────────────────────────

    def _build_tab_live(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(6, 8, 6, 6)
        lay.setSpacing(8)

        box = QGroupBox(_("Camera"))
        grid = QGridLayout(box)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)

        grid.addWidget(QLabel(_("Resolution:")), 0, 0)
        self.cb_resolution = QComboBox()
        self._resolution_options = [
            ("640 x 480", (640, 480)),
            ("960 x 540 (qHD)", (960, 540)),
            ("1280 x 720 (HD)", (1280, 720)),
            ("1920 x 1080 (FHD)", (1920, 1080)),
        ]
        for label, _wh in self._resolution_options:
            self.cb_resolution.addItem(label)
        cur = tuple(modules.globals.capture_resolution)
        self.cb_resolution.setCurrentIndex(
            next((i for i, (_, wh) in enumerate(self._resolution_options) if wh == cur), 0)
        )
        self.cb_resolution.currentIndexChanged.connect(self._on_resolution_change)
        self.cb_resolution.setToolTip(_(
            "Requested webcam resolution. Camera may negotiate to its nearest "
            "supported size. Applies on next Live start."
        ))
        grid.addWidget(self.cb_resolution, 0, 1, 1, 3)

        grid.addWidget(QLabel(_("Det size:")), 1, 0)
        self.cb_det_size = QComboBox()
        self._det_size_options = [160, 320, 640]
        for v_ in self._det_size_options:
            self.cb_det_size.addItem(f"{v_} x {v_}")
        cur_det = int(getattr(modules.globals, "det_size", modules.globals.DEFAULT_DET_SIZE))
        if cur_det not in self._det_size_options:
            cur_det = self._det_size_options[-1]
        self.cb_det_size.setCurrentIndex(self._det_size_options.index(cur_det))
        self.cb_det_size.currentIndexChanged.connect(self._on_det_size_change)
        self.cb_det_size.setToolTip(_(
            "Face detection input resolution. Lower = faster, less accurate at distance."
        ))
        grid.addWidget(self.cb_det_size, 1, 1, 1, 3)

        grid.addWidget(QLabel(_("Detect every N-th frame (0 = auto):")), 2, 0)
        self.s_detect = _mk_slider(
            0, 6, int(getattr(modules.globals, "live_detect_interval", 0) or 0),
            self._on_detect_interval_change,
            _("Higher = fewer face detections per second, faster Live. 0 picks about 12 detections/s automatically."),
        )
        grid.addWidget(self.s_detect, 2, 1, 1, 3)

        self.sw_async_swap = self._opt_switch(
            "live_async_swap", "Async swap",
            "Run the swap model in the background so the live preview stays responsive when the model is slow",
        )
        grid.addWidget(self.sw_async_swap, 3, 0, 1, 4)
        self.sw_live_mirror = self._opt_switch(
            "live_mirror", "Mirror camera",
            "The live camera display as you see it in the front-facing camera frame",
        )
        grid.addWidget(self.sw_live_mirror, 4, 0, 1, 4)
        self.sw_live_resizable = self._opt_switch(
            "live_resizable", "Resizable live preview",
            "Allow resizing the live camera window",
        )
        grid.addWidget(self.sw_live_resizable, 5, 0, 1, 4)
        self.sw_virtual_camera = _mk_check(
            _("Virtual camera"), modules.globals.virtual_camera,
            self._on_virtual_camera_toggle,
            _("Send the processed Live picture to 'Unity Video Capture' so Discord/Telegram can use it without OBS. Run INSTALL_VIRTUAL_CAMERA.bat once as administrator first."),
        )
        grid.addWidget(self.sw_virtual_camera, 6, 0, 1, 4)
        grid.setColumnStretch(1, 1)
        lay.addWidget(box)

        hint = QLabel(_(
            "Live speed tips: pick a smaller det size (320 or 160), set detection "
            "every 2-3 frames, keep async swap on for CPU or older GPUs."
        ))
        hint.setObjectName("hintLabel")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        lay.addStretch(1)
        return page

    # ── tab: effects & background ────────────────────────────────────────

    def _set_fx(self, key: str, value) -> None:
        self._fx[key] = value
        _ui().save_switch_states()

    def _fx_toggle(self, field: str, label: str, tip: str = "") -> QCheckBox:
        def _apply(v, f=field):
            self._fx[f] = bool(v)
            _ui().save_switch_states()
        value = bool(self._fx.get(field, webcam_effects.DEFAULTS.get(field, False)))
        return _mk_check(_(label), value, _apply, _(tip))

    def _fx_slider(self, lo: int, hi: int, field: str, tip: str = "") -> QSlider:
        def _apply(v, f=field):
            self._fx[f] = int(v)
        value = int(self._fx.get(field, webcam_effects.DEFAULTS.get(field, 0)))
        s = _mk_slider(lo, hi, value, _apply, _(tip))
        s.sliderReleased.connect(lambda: _ui().save_switch_states())
        return s

    def _on_filter_change(self, idx: int) -> None:
        if 0 <= idx < len(self._filter_options):
            self._set_fx("filter", self._filter_options[idx][0])

    def _build_tab_effects(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(6, 8, 6, 6)
        lay.setSpacing(8)

        box = QGroupBox(_("Webcam Effects"))
        grid = QGridLayout(box)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(5)
        self.sw_fx_enabled = self._fx_toggle(
            "enabled", "Enable effects",
            "Master switch for all webcam effects (live preview and virtual camera)",
        )
        grid.addWidget(self.sw_fx_enabled, 0, 0, 1, 2)
        grid.addWidget(QLabel(_("Filter:")), 0, 2)
        self._filter_options = [
            ("none", _("None")), ("bw", _("Black & white")), ("sepia", _("Sepia")),
            ("cool", _("Cool")), ("warm", _("Warm")), ("neon", _("Neon")),
            ("invert", _("Invert")),
        ]
        self.cb_filter = QComboBox()
        self.cb_filter.addItems([label for _v, label in self._filter_options])
        current = self._fx.get("filter", "none")
        self.cb_filter.setCurrentIndex(
            next((i for i, (v, _l) in enumerate(self._filter_options) if v == current), 0)
        )
        self.cb_filter.currentIndexChanged.connect(self._on_filter_change)
        grid.addWidget(self.cb_filter, 0, 3)

        self.sw_blur_bg = self._fx_toggle(
            "blur_bg", "Blur background",
            "Keep the person sharp and blur only the background (u2netp model)",
        )
        grid.addWidget(self.sw_blur_bg, 1, 0, 1, 2)
        grid.addWidget(QLabel(_("Blur:")), 1, 2)
        self.s_blur = self._fx_slider(3, 51, "blur_strength", _("Background blur radius"))
        grid.addWidget(self.s_blur, 1, 3)

        grid.addWidget(QLabel(_("Brightness:")), 2, 0)
        self.s_brightness = self._fx_slider(-100, 100, "brightness")
        grid.addWidget(self.s_brightness, 2, 1)
        grid.addWidget(QLabel(_("Contrast:")), 2, 2)
        self.s_contrast = self._fx_slider(-100, 100, "contrast")
        grid.addWidget(self.s_contrast, 2, 3)

        grid.addWidget(QLabel(_("Saturation:")), 3, 0)
        self.s_saturation = self._fx_slider(-100, 100, "saturation")
        grid.addWidget(self.s_saturation, 3, 1)
        self.sw_vignette = self._fx_toggle(
            "vignette", "Vignette", _("Darken the corners for a cinematic look"),
        )
        grid.addWidget(self.sw_vignette, 3, 2, 1, 2)

        grid.addWidget(QLabel(_("Grain:")), 4, 0)
        self.s_grain = self._fx_slider(0, 30, "grain")
        grid.addWidget(self.s_grain, 4, 1)
        self.sw_pixelate = self._fx_toggle("pixelate", "Pixelate", _("Pixel-art / mosaic look"))
        grid.addWidget(self.sw_pixelate, 4, 2, 1, 2)

        self.sw_cartoon = self._fx_toggle(
            "cartoon", "Cartoon", _("Cartoon-style edges and smoothed colors"),
        )
        grid.addWidget(self.sw_cartoon, 5, 0, 1, 2)
        self.sw_blur_all = self._fx_toggle(
            "blur_all", "Blur all", _("Blur the entire frame, not just the background"),
        )
        grid.addWidget(self.sw_blur_all, 5, 2, 1, 2)
        grid.addWidget(QLabel(_("Blur all:")), 6, 0)
        self.s_blur_all = self._fx_slider(3, 51, "blur_all_strength", _("Whole-frame blur radius"))
        grid.addWidget(self.s_blur_all, 6, 1)
        note = QLabel(_("Effects apply in Live mode and to the virtual camera"))
        note.setObjectName("statusLabel")
        grid.addWidget(note, 6, 2, 1, 2)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        lay.addWidget(box)

        chroma = QGroupBox(_("Chroma key && background"))
        cg = QGridLayout(chroma)
        cg.setHorizontalSpacing(10)
        cg.setVerticalSpacing(5)
        self.sw_chroma = self._fx_toggle(
            "chroma_key", "Chroma key (green screen)",
            _("Remove a green/blue/custom colour background and put your own picture behind you"),
        )
        cg.addWidget(self.sw_chroma, 0, 0, 1, 4)

        cg.addWidget(QLabel(_("Key colour:")), 1, 0)
        self._chroma_colors = [(_("Green"), "green"), (_("Blue"), "blue"),
                               (_("Custom colour..."), "custom")]
        self.cb_chroma_color = QComboBox()
        for label, val in self._chroma_colors:
            self.cb_chroma_color.addItem(label, val)
        cur_col = self._fx.get("chroma_color", "green")
        self.cb_chroma_color.setCurrentIndex(
            next((i for i, (_l, v) in enumerate(self._chroma_colors) if v == cur_col), 0)
        )
        self.cb_chroma_color.currentIndexChanged.connect(self._on_chroma_color_change)
        cg.addWidget(self.cb_chroma_color, 1, 1)
        self.lbl_chroma_swatch = QLabel()
        self.lbl_chroma_swatch.setFixedSize(20, 20)
        self._paint_swatch(self.lbl_chroma_swatch, self._fx.get("chroma_custom", "#00ff00"))
        cg.addWidget(self.lbl_chroma_swatch, 1, 2)

        for i, (field, label, tip) in enumerate((
            ("chroma_similarity", "Similarity", _("How much of the key colour is removed")),
            ("chroma_smoothness", "Smoothness", _("Feather the edge of the keyed area")),
            ("chroma_spill", "Spill", _("Remove the key colour cast from the subject")),
        )):
            cg.addWidget(QLabel(_(label)), 2 + i, 0)
            cg.addWidget(self._fx_slider(0, 100, field, tip), 2 + i, 1, 1, 3)

        cg.addWidget(QLabel(_("Background:")), 5, 0)
        self._replace_modes = [(_("None"), "none"), (_("Blur"), "blur"),
                               (_("Picture"), "image"), (_("Colour"), "color")]
        self.cb_replace_bg = QComboBox()
        for label, val in self._replace_modes:
            self.cb_replace_bg.addItem(label, val)
        cur_mode = self._fx.get("replace_bg", "none")
        self.cb_replace_bg.setCurrentIndex(
            next((i for i, (_l, v) in enumerate(self._replace_modes) if v == cur_mode), 0)
        )
        self.cb_replace_bg.currentIndexChanged.connect(
            lambda i: self._set_fx("replace_bg", self.cb_replace_bg.itemData(i))
        )
        cg.addWidget(self.cb_replace_bg, 5, 1)
        self.lbl_bg_swatch = QLabel()
        self.lbl_bg_swatch.setFixedSize(20, 20)
        self._paint_swatch(self.lbl_bg_swatch, self._fx.get("bg_color", "#1b2a4a"))
        cg.addWidget(self.lbl_bg_swatch, 5, 2)
        self.btn_bg_color = QPushButton(_("Colour..."))
        self.btn_bg_color.clicked.connect(self._pick_bg_color)
        cg.addWidget(self.btn_bg_color, 5, 3)

        cg.addWidget(QLabel(_("Picture:")), 6, 0)
        self.cb_bg_image = QComboBox()
        self._bg_image_items = self._builtin_bg_items()
        for label, val in self._bg_image_items:
            self.cb_bg_image.addItem(label, val)
        self._select_bg_image(self._fx.get("bg_image", ""))
        self.cb_bg_image.currentIndexChanged.connect(self._on_bg_image_change)
        cg.addWidget(self.cb_bg_image, 6, 1, 1, 3)

        cg.addWidget(QLabel(_("Fit:")), 7, 0)
        self.cb_bg_fit = QComboBox()
        self._bg_fits = [(_("Fill (cover)"), "cover"), (_("Stretch"), "stretch")]
        for label, val in self._bg_fits:
            self.cb_bg_fit.addItem(label, val)
        cur_fit = self._fx.get("bg_fit", "cover")
        self.cb_bg_fit.setCurrentIndex(
            next((i for i, (_l, v) in enumerate(self._bg_fits) if v == cur_fit), 0)
        )
        self.cb_bg_fit.currentIndexChanged.connect(
            lambda i: self._set_fx("bg_fit", self.cb_bg_fit.itemData(i))
        )
        cg.addWidget(self.cb_bg_fit, 7, 1, 1, 3)
        cg.setColumnStretch(1, 1)
        cg.setColumnStretch(3, 1)
        lay.addWidget(chroma)

        masks_box = QGroupBox(_("Masks"))
        mg = QGridLayout(masks_box)
        mg.setHorizontalSpacing(10)
        mg.setVerticalSpacing(5)
        mg.addWidget(QLabel(_("Face mask:")), 0, 0)
        self._mask_options = [
            (_("None"), "none"), (_("Dog"), "dog"), (_("Cat"), "cat"),
            (_("Crown"), "crown"), (_("Pixel sunglasses"), "glasses"),
            (_("Mustache & hat"), "mustache"), (_("Clown"), "clown"),
            (_("Heart eyes"), "heart_eyes"), (_("Halo"), "halo"),
        ]
        self.cb_mask = QComboBox()
        for label, val in self._mask_options:
            self.cb_mask.addItem(label, val)
        cur_mask = self._fx.get("mask", "none")
        self.cb_mask.setCurrentIndex(
            next((i for i, (_l, v) in enumerate(self._mask_options) if v == cur_mask), 0)
        )
        self.cb_mask.currentIndexChanged.connect(
            lambda i: self._set_fx("mask", self.cb_mask.itemData(i))
        )
        mg.addWidget(self.cb_mask, 0, 1, 1, 3)
        mhint = QLabel(_(
            "Fun masks are drawn on the detected face in Live mode "
            "(preview and virtual camera)."
        ))
        mhint.setObjectName("hintLabel")
        mhint.setWordWrap(True)
        mg.addWidget(mhint, 1, 0, 1, 4)
        mg.setColumnStretch(1, 1)
        lay.addWidget(masks_box)

        exp_box = QGroupBox(_("Experimental"))
        eg = QGridLayout(exp_box)
        eg.setHorizontalSpacing(10)
        eg.setVerticalSpacing(5)
        self.sw_laser = self._fx_toggle(
            "laser_eyes", "Laser eyes (experimental)",
            _("Shoot glowing laser beams from the eyes in Live mode"),
        )
        eg.addWidget(self.sw_laser, 0, 0, 1, 4)
        eg.addWidget(QLabel(_("Laser power")), 1, 0)
        self.s_laser_power = self._fx_slider(
            20, 200, "laser_intensity", _("Brightness and thickness of the beams")
        )
        eg.addWidget(self.s_laser_power, 1, 1, 1, 3)
        eg.addWidget(QLabel(_("Laser colour")), 2, 0)
        self.lbl_laser_swatch = QLabel()
        self.lbl_laser_swatch.setFixedSize(20, 20)
        self._paint_swatch(self.lbl_laser_swatch, self._fx.get("laser_color", "#ff2020"))
        eg.addWidget(self.lbl_laser_swatch, 2, 1)
        self.btn_laser_color = QPushButton(_("Colour..."))
        self.btn_laser_color.clicked.connect(self._pick_laser_color)
        eg.addWidget(self.btn_laser_color, 2, 2, 1, 2)

        eg.addWidget(QLabel(_("Laser direction")), 3, 0)
        self._laser_aim_modes = [
            (_("Into the camera (aim point)"), "camera"),
            (_("Fan out sideways"), "fan"),
        ]
        self.cb_laser_aim = QComboBox()
        for label, val in self._laser_aim_modes:
            self.cb_laser_aim.addItem(label, val)
        cur_aim = self._fx.get("laser_aim_mode", "camera")
        self.cb_laser_aim.setCurrentIndex(
            next((i for i, (_l, v) in enumerate(self._laser_aim_modes) if v == cur_aim), 0)
        )
        self.cb_laser_aim.currentIndexChanged.connect(
            lambda i: self._set_fx("laser_aim_mode", self.cb_laser_aim.itemData(i))
        )
        eg.addWidget(self.cb_laser_aim, 3, 1, 1, 3)
        eg.addWidget(QLabel(_("Aim X")), 4, 0)
        self.s_laser_ax = self._fx_slider(
            -100, 100, "laser_aim_x",
            _("Move the aim point left/right: 0 = centre of the frame (the camera)"),
        )
        eg.addWidget(self.s_laser_ax, 4, 1, 1, 3)
        eg.addWidget(QLabel(_("Aim Y")), 5, 0)
        self.s_laser_ay = self._fx_slider(
            -100, 100, "laser_aim_y",
            _("Move the aim point up/down: 0 = centre of the frame (the camera)"),
        )
        eg.addWidget(self.s_laser_ay, 5, 1, 1, 3)

        self.sw_storm = self._fx_toggle(
            "thunderstorm", "Thunderstorm (lightning flashes)",
            _("Realistic random lightning: a glowing bolt and a flickering flash across the whole frame in Live mode"),
        )
        eg.addWidget(self.sw_storm, 6, 0, 1, 4)
        eg.addWidget(QLabel(_("Seconds between strikes")), 7, 0)
        self.s_storm_interval = self._fx_slider(
            2, 20, "storm_interval", _("Average pause between lightning strikes")
        )
        eg.addWidget(self.s_storm_interval, 7, 1, 1, 3)
        eg.addWidget(QLabel(_("Flash brightness")), 8, 0)
        self.s_storm_power = self._fx_slider(
            30, 150, "storm_intensity", _("Brightness of the lightning flash")
        )
        eg.addWidget(self.s_storm_power, 8, 1, 1, 3)

        eg.setColumnStretch(1, 1)
        lay.addWidget(exp_box)
        lay.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        return scroll

    def _paint_swatch(self, label: QLabel, hex_col: str) -> None:
        label.setStyleSheet(
            f"background-color: {hex_col}; border: 1px solid #8a8a8a; border-radius: 3px;"
        )

    def _builtin_bg_items(self) -> List[Tuple[str, str]]:
        items = [(_bg_label(p), p) for p in glass.list_backgrounds()]
        items.append((_("Custom file..."), "__custom__"))
        return items

    def _select_bg_image(self, current_path: str) -> None:
        self._applying_state = True
        idx = 0
        found = False
        for i, (_l, val) in enumerate(self._bg_image_items):
            if current_path and val == current_path:
                idx, found = i, True
                break
        if current_path and not found:
            last = len(self._bg_image_items) - 1
            self.cb_bg_image.setItemText(last, os.path.basename(current_path))
            self.cb_bg_image.setItemData(last, current_path)
            self._bg_image_items[last] = (os.path.basename(current_path), current_path)
            idx = last
        self.cb_bg_image.setCurrentIndex(idx)
        self._applying_state = False

    def _on_bg_image_change(self, idx: int) -> None:
        if self._applying_state:
            return
        val = self.cb_bg_image.itemData(idx)
        if val == "__custom__":
            path, _f = QFileDialog.getOpenFileName(
                self, _("Choose background image"), "", _BG_FILTER
            )
            if not path:
                self._select_bg_image(self._fx.get("bg_image", ""))
                return
            val = path
            self._applying_state = True
            self.cb_bg_image.setItemText(idx, os.path.basename(path))
            self.cb_bg_image.setItemData(idx, path)
            self._bg_image_items[idx] = (os.path.basename(path), path)
            self._applying_state = False
        self._set_fx("bg_image", val)

    def _on_chroma_color_change(self, idx: int) -> None:
        if self._applying_state:
            return
        val = self.cb_chroma_color.itemData(idx)
        if val == "custom":
            colour = QColorDialog.getColor(
                QColor(self._fx.get("chroma_custom", "#00ff00")), self, _("Key colour")
            )
            if not colour.isValid():
                prev = self._fx.get("chroma_color", "green")
                self._applying_state = True
                self.cb_chroma_color.setCurrentIndex(
                    next((i for i, (_l, v) in enumerate(self._chroma_colors) if v == prev), 0)
                )
                self._applying_state = False
                return
            self._fx["chroma_custom"] = colour.name()
            self._paint_swatch(self.lbl_chroma_swatch, colour.name())
        self._set_fx("chroma_color", val)

    def _pick_bg_color(self) -> None:
        colour = QColorDialog.getColor(
            QColor(self._fx.get("bg_color", "#1b2a4a")), self, _("Background colour")
        )
        if colour.isValid():
            self._fx["bg_color"] = colour.name()
            self._paint_swatch(self.lbl_bg_swatch, colour.name())
            _ui().save_switch_states()

    def _pick_laser_color(self) -> None:
        colour = QColorDialog.getColor(
            QColor(self._fx.get("laser_color", "#ff2020")), self, _("Laser colour")
        )
        if colour.isValid():
            self._fx["laser_color"] = colour.name()
            self._paint_swatch(self.lbl_laser_swatch, colour.name())
            _ui().save_switch_states()

    # ── tab: design ──────────────────────────────────────────────────────

    def _build_tab_design(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(6, 8, 6, 6)
        lay.setSpacing(8)

        box = QGroupBox(_("Design"))
        g = QGridLayout(box)
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(8)
        g.addWidget(QLabel(_("Theme:")), 0, 0)
        self.cb_theme = QComboBox()
        self.cb_theme.addItems(themes.THEME_NAMES)
        self.cb_theme.setCurrentText(themes.normalize(modules.globals.theme))
        self.cb_theme.currentTextChanged.connect(self._on_theme_change)
        self.cb_theme.setToolTip(_(
            "Switch the whole application appearance instantly. Windows 10 Dark "
            "is the Explorer-style default; Blur is the frosted backdrop theme."
        ))
        g.addWidget(self.cb_theme, 0, 1)

        g.addWidget(QLabel(_("Interface:")), 1, 0)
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
        g.addWidget(self.cb_ui_mode, 1, 1)

        g.addWidget(QLabel(_("App background (Blur theme):")), 2, 0)
        self.cb_app_bg = QComboBox()
        self._fill_app_bg()
        self.cb_app_bg.currentIndexChanged.connect(self._on_app_bg_change)
        self.cb_app_bg.setToolTip(_(
            "Backdrop picture for the Blur theme. Pick a bundled background or any image file."
        ))
        g.addWidget(self.cb_app_bg, 2, 1)
        g.setColumnStretch(1, 1)
        lay.addWidget(box)

        hint = QLabel(_(
            "Windows 10 Dark is the default Explorer-style theme. Choose Blur for the "
            "frosted backdrop with a light highlight, then pick any picture as the backdrop."
        ))
        hint.setObjectName("hintLabel")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        lay.addStretch(1)
        return page

    def _fill_app_bg(self) -> None:
        self._applying_state = True
        self.cb_app_bg.clear()
        cur = getattr(modules.globals, "app_background", "") or ""
        items = [(_("Default gradient"), "")] + [
            (_bg_label(p), p) for p in glass.list_backgrounds()
        ] + [(_("Custom file..."), "__custom__")]
        idx = 0
        for i, (label, value) in enumerate(items):
            self.cb_app_bg.addItem(label, value)
            if cur and value == cur:
                idx = i
        if cur and not any(v == cur for _l, v in items):
            idx = len(items) - 1
            self.cb_app_bg.setItemText(idx, os.path.basename(cur))
            self.cb_app_bg.setItemData(idx, cur)
        self.cb_app_bg.setCurrentIndex(idx)
        self._applying_state = False

    def _on_app_bg_change(self, idx: int) -> None:
        if self._applying_state:
            return
        value = self.cb_app_bg.itemData(idx)
        if value == "__custom__":
            path, _f = QFileDialog.getOpenFileName(
                self, _("Choose background image"), "", _BG_FILTER
            )
            if not path:
                self._fill_app_bg()
                return
            value = path
        modules.globals.app_background = value or ""
        _ui().save_switch_states()
        self._refresh_background()

    def _refresh_background(self) -> None:
        """Re-render the backdrop and drop cached card shadows."""
        try:
            self._root.refresh()
        except Exception:
            pass
        for card in self.findChildren(glass.GlassCard):
            card.invalidate_cache()
            card.update()

    # ── tab: advanced ────────────────────────────────────────────────────

    def _build_tab_advanced(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(6, 8, 6, 6)
        lay.setSpacing(8)

        box = QGroupBox(_("Performance"))
        g = QGridLayout(box)
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(8)
        g.addWidget(QLabel(_("Execution threads:")), 0, 0)
        self.sp_threads = QSpinBox()
        self.sp_threads.setRange(1, 64)
        self.sp_threads.setValue(int(modules.globals.execution_threads or 4))
        self.sp_threads.setToolTip(_("Number of CPU threads used for inference"))
        self.sp_threads.valueChanged.connect(self._on_threads_change)
        g.addWidget(self.sp_threads, 0, 1)
        g.addWidget(QLabel(_("Max memory (GB):")), 1, 0)
        self.sp_memory = QSpinBox()
        self.sp_memory.setRange(1, 128)
        self.sp_memory.setValue(int(modules.globals.max_memory or 16))
        self.sp_memory.valueChanged.connect(self._on_memory_change)
        g.addWidget(self.sp_memory, 1, 1)
        try:
            import onnxruntime as ort
            prov = ", ".join(ort.get_available_providers())
        except Exception:
            prov = "CPU"
        lbl = QLabel(_("Active providers:") + f" {prov}")
        lbl.setObjectName("hintLabel")
        lbl.setWordWrap(True)
        g.addWidget(lbl, 2, 0, 1, 2)
        g.setColumnStretch(1, 1)
        lay.addWidget(box)

        hint = QLabel(_(
            "Provider is chosen automatically or via --execution-provider (cuda / dml / cpu). "
            "Threads and the memory limit apply immediately."
        ))
        hint.setObjectName("hintLabel")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        lay.addStretch(1)
        return page

    # ── window plumbing ──────────────────────────────────────────────────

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

    def _tick_vcam(self) -> None:
        u = _ui()
        if not modules.globals.virtual_camera:
            return
        if not u._VIRTUAL_CAMERA.active:
            u._vcam_start()
            return
        if u._WEBCAM_PREVIEW is not None and u._WEBCAM_PREVIEW.isVisible():
            return
        u._VIRTUAL_CAMERA.send(u._vcam_placeholder_frame())

    # ── file selection / start / live ────────────────────────────────────

    def _on_select_source(self) -> None:
        u = _ui()
        if u._PREVIEW is not None:
            u._PREVIEW.hide()
        path, _filter = QFileDialog.getOpenFileName(
            self, _("select an source image"), u._RECENT_SOURCE_DIR or "", u._IMAGE_FILE_FILTER
        )
        if path and is_image(path):
            modules.globals.source_path = path
            u._RECENT_SOURCE_DIR = os.path.dirname(path)
            self.source_label.setPixmap(u.render_image_preview(path, (TILE, TILE)))
            self.source_label.setText("")
        elif not path:
            return
        else:
            modules.globals.source_path = None
            self.source_label.clear()
            self.source_label.setText(_("Source face"))

    def _on_select_target(self) -> None:
        u = _ui()
        if u._PREVIEW is not None:
            u._PREVIEW.hide()
        path, _filter = QFileDialog.getOpenFileName(
            self, _("select an target image or video"), u._RECENT_TARGET_DIR or "",
            u._MEDIA_FILE_FILTER,
        )
        if not path:
            return
        if is_image(path):
            modules.globals.target_path = path
            u._RECENT_TARGET_DIR = os.path.dirname(path)
            self.target_label.setPixmap(u.render_image_preview(path, (TILE, TILE)))
            self.target_label.setText("")
        elif is_video(path):
            modules.globals.target_path = path
            u._RECENT_TARGET_DIR = os.path.dirname(path)
            pm = u.render_video_preview(path, (TILE, TILE))
            if pm:
                self.target_label.setPixmap(pm)
                self.target_label.setText("")
        else:
            modules.globals.target_path = None
            self.target_label.clear()
            self.target_label.setText(_("Target"))

    def _on_random_face(self) -> None:
        u = _ui()
        if u._PREVIEW is not None:
            u._PREVIEW.hide()
        try:
            response = u.requests.get(
                "https://thispersondoesnotexist.com/random-person.jpeg",
                headers={"User-Agent": "Mozilla/5.0"}, timeout=10,
            )
            response.raise_for_status()
            content_type = response.headers.get("content-type", "")
            if not content_type.startswith("image/"):
                raise ValueError(f"expected an image, got {content_type!r}")
            temp_path = os.path.join(tempfile.gettempdir(), "deep_live_cam_random_face.jpg")
            staging_path = f"{temp_path}.part"
            try:
                with open(staging_path, "wb") as f:
                    f.write(response.content)
                pixmap = u.render_image_preview(staging_path, (TILE, TILE))
                if u.imread_unicode(staging_path) is None:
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
        u = _ui()
        sp = modules.globals.source_path
        tp = modules.globals.target_path
        if not (sp and tp and is_image(sp) and is_image(tp)):
            return
        modules.globals.source_path, modules.globals.target_path = tp, sp
        u._RECENT_SOURCE_DIR = os.path.dirname(tp)
        u._RECENT_TARGET_DIR = os.path.dirname(sp)
        if u._PREVIEW is not None:
            u._PREVIEW.hide()
        self.source_label.setPixmap(u.render_image_preview(tp, (TILE, TILE)))
        self.target_label.setPixmap(u.render_image_preview(sp, (TILE, TILE)))
        self.source_label.setText("")
        self.target_label.setText("")

    def _on_start(self) -> None:
        u = _ui()
        if u._MAPPER is not None and u._MAPPER.isVisible():
            u.update_status("Please complete pop-up or close it.")
            return
        if modules.globals.map_faces:
            modules.globals.source_target_map = []
            if is_image(modules.globals.target_path):
                u.update_status("Getting unique faces")
                u.get_unique_faces_from_target_image()
            elif is_video(modules.globals.target_path):
                u.update_status("Getting unique faces")
                u.get_unique_faces_from_target_video()
            if modules.globals.source_target_map:
                u._open_mapper_dialog(self._start_cb, modules.globals.source_target_map)
            else:
                u.update_status("No faces found in target")
        else:
            self._select_output_and_start()

    def _select_output_and_start(self) -> None:
        _ui()._pick_output_and_start(self, self._start_cb)

    def _on_preview(self) -> None:
        u = _ui()
        if u._PREVIEW is None:
            return
        if u._PREVIEW.isVisible():
            u._PREVIEW.hide()
        elif modules.globals.source_path and modules.globals.target_path:
            u._PREVIEW.init_for_target()
            u._PREVIEW.refresh_frame(0)
            u._PREVIEW.show()

    def _on_live(self) -> None:
        u = _ui()
        idx = self.cb_camera.currentIndex()
        if idx < 0 or idx >= len(self._camera_indices):
            u.update_status("No camera available")
            return
        u._start_live(self._camera_indices[idx])

    # ── setting handlers ─────────────────────────────────────────────────

    def _on_map_faces_toggled(self, value: bool) -> None:
        modules.globals.map_faces = value
        u = _ui()
        u.save_switch_states()
        if not value:
            u.close_mapper_window()

    def _on_enhancer_change(self, choice: str) -> None:
        u = _ui()
        key_map = {
            "None": None,
            "GFPGAN": "face_enhancer",
            "GPEN-512": "face_enhancer_gpen512",
            "GPEN-256": "face_enhancer_gpen256",
        }
        for key in ("face_enhancer", "face_enhancer_gpen256", "face_enhancer_gpen512"):
            u._update_tumbler(key, False)
        selected = key_map.get(choice)
        if selected:
            u._update_tumbler(selected, True)
        u.save_switch_states()

    def _on_encoder_change(self, name: str) -> None:
        modules.globals.video_encoder = name
        _ui().save_switch_states()

    def _on_quality_change(self, value: int) -> None:
        modules.globals.video_quality = int(value)

    def _on_transparency_change(self, value: int) -> None:
        u = _ui()
        modules.globals.opacity = value / 100.0
        if value <= 0:
            u.update_status("Transparency set to 0% - Face swapping disabled.")
        elif value >= 100:
            modules.globals.face_swapper_enabled = True
            u.update_status("Transparency set to 100%.")
        else:
            modules.globals.face_swapper_enabled = True
            u.update_status(f"Transparency set to {value}%")

    def _on_sharpness_change(self, value: int) -> None:
        modules.globals.sharpness = value / 10.0
        _ui().update_status(f"Sharpness set to {value / 10.0:.1f}")

    def _on_mouth_mask_change(self, value: int) -> None:
        modules.globals.mouth_mask_size = float(value)
        modules.globals.mouth_mask = value > 0
        if value <= 0:
            modules.globals.show_mouth_mask_box = False

    def _on_mouth_mask_pressed(self) -> None:
        if modules.globals.mouth_mask_size > 0:
            modules.globals.show_mouth_mask_box = True

    def _on_mouth_mask_released(self) -> None:
        modules.globals.show_mouth_mask_box = False

    def _on_resolution_change(self, idx: int) -> None:
        if 0 <= idx < len(self._resolution_options):
            _label, wh = self._resolution_options[idx]
            modules.globals.capture_resolution = wh
            u = _ui()
            u.save_switch_states()
            u.update_status(
                _("Capture resolution set (applies on next Live start):")
                + f" {wh[0]}x{wh[1]}"
            )

    def _on_det_size_change(self, idx: int) -> None:
        if 0 <= idx < len(self._det_size_options):
            v = self._det_size_options[idx]
            modules.globals.det_size = v
            u = _ui()
            u.reset_face_analyser()
            u.save_switch_states()
            u.update_status(
                _("Face detection size set (analyser re-inits on next call):")
                + f" {v}x{v}"
            )

    def _on_detect_interval_change(self, value: int) -> None:
        modules.globals.live_detect_interval = int(value)

    def _on_threads_change(self, value: int) -> None:
        modules.globals.execution_threads = int(value)
        _ui().save_switch_states()

    def _on_memory_change(self, value: int) -> None:
        modules.globals.max_memory = int(value)
        _ui().save_switch_states()

    def _on_virtual_camera_toggle(self, value: bool) -> None:
        u = _ui()
        modules.globals.virtual_camera = bool(value)
        if value:
            u._vcam_start()
        else:
            u._VIRTUAL_CAMERA.close()
        u.save_switch_states()

    def _on_theme_change(self, name: str) -> None:
        u = _ui()
        modules.globals.theme = themes.normalize(name)
        if u._APP is not None:
            themes.apply_theme(u._APP, modules.globals.theme)
        self._refresh_background()
        u.save_switch_states()
        u.update_status(_("Theme:") + f" {modules.globals.theme}")

    def _on_ui_mode_change(self, mode: str) -> None:
        modules.globals.ui_mode = "simple" if mode == "simple" else "full"
        if self._on_switch_mode is not None:
            self._on_switch_mode(modules.globals.ui_mode)

SIMPLE_WIDTH, SIMPLE_HEIGHT = 840, 470
SIMPLE_TILE = 132


class SimpleWindow(QMainWindow):
    """Minimal one-screen layout: pick a face, pick a target, press Start."""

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
        self.setMinimumSize(780, 430)
        self.resize(SIMPLE_WIDTH, SIMPLE_HEIGHT)

        root = QWidget()
        root.setObjectName("simpleRoot")
        root.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        root.setStyleSheet(_ui()._SIMPLE_QSS)
        self.setCentralWidget(root)

        outer = QHBoxLayout(root)
        outer.setContentsMargins(24, 20, 24, 18)
        outer.setSpacing(22)

        left = QVBoxLayout()
        left.setSpacing(10)
        title = QLabel("Deep Live Cam")
        title.setObjectName("simpleTitle")
        left.addWidget(title)
        subtitle = QLabel(_("Choose a face and a video or photo — then press one button."))
        subtitle.setObjectName("simpleSubtitle")
        subtitle.setWordWrap(True)
        left.addWidget(subtitle)

        tiles = QHBoxLayout()
        tiles.setSpacing(14)
        src_col = QVBoxLayout()
        src_col.setSpacing(8)
        self.source_label = QLabel(_("Face"))
        self.source_label.setObjectName("simpleTile")
        self.source_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.source_label.setFixedSize(SIMPLE_TILE, SIMPLE_TILE)
        src_col.addWidget(self.source_label, 0, Qt.AlignmentFlag.AlignHCenter)
        self.btn_select_source = QPushButton(_("Choose face photo"))
        self.btn_select_source.clicked.connect(self._on_select_source)
        src_col.addWidget(self.btn_select_source)

        tgt_col = QVBoxLayout()
        tgt_col.setSpacing(8)
        self.target_label = QLabel(_("Target"))
        self.target_label.setObjectName("simpleTile")
        self.target_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.target_label.setFixedSize(SIMPLE_TILE, SIMPLE_TILE)
        tgt_col.addWidget(self.target_label, 0, Qt.AlignmentFlag.AlignHCenter)
        self.btn_select_target = QPushButton(_("Choose photo or video"))
        self.btn_select_target.clicked.connect(self._on_select_target)
        tgt_col.addWidget(self.btn_select_target)

        tiles.addLayout(src_col, 1)
        tiles.addLayout(tgt_col, 1)
        left.addLayout(tiles)

        self.btn_start = QPushButton("▶  " + _("Process file"))
        self.btn_start.setObjectName("simplePrimary")
        self.btn_start.setMinimumHeight(52)
        self.btn_start.setToolTip(_(
            "Swap the face on the chosen photo or video and save the result"
        ))
        self.btn_start.clicked.connect(self._on_start)
        left.addWidget(self.btn_start)

        right = QVBoxLayout()
        right.setSpacing(10)
        live_title = QLabel(_("Camera / Live"))
        live_title.setObjectName("simpleSection")
        right.addWidget(live_title)

        u = _ui()
        self._camera_indices, self._camera_names = u.get_available_cameras()
        self.cb_camera = QComboBox()
        if not self._camera_names or self._camera_names[0] == "No cameras found":
            self.cb_camera.addItem("No cameras found")
            self.cb_camera.setEnabled(False)
            cam_ok = False
        else:
            self.cb_camera.addItems(self._camera_names)
            cam_ok = True
        right.addWidget(self.cb_camera)
        self.btn_live = QPushButton(_("Live"))
        self.btn_live.setObjectName("simpleAccent")
        self.btn_live.setMinimumHeight(44)
        self.btn_live.setEnabled(cam_ok)
        self.btn_live.setToolTip(_("Start real-time face swap using webcam"))
        self.btn_live.clicked.connect(self._on_live)
        right.addWidget(self.btn_live)

        self._status_label = QLabel("")
        self._status_label.setObjectName("simpleStatus")
        self._status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status_label.setWordWrap(True)
        self._status_label.setMinimumHeight(44)
        right.addWidget(self._status_label)
        right.addStretch(1)

        self.btn_full = QPushButton(_("Full interface"))
        self.btn_full.setObjectName("simpleGhost")
        self.btn_full.setToolTip(
            _("Open the full interface: options, enhancers, effects and themes")
        )
        self.btn_full.clicked.connect(lambda: self._request_switch("full"))
        right.addWidget(self.btn_full)

        outer.addLayout(left, 1)
        outer.addLayout(right, 1)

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
        u = _ui()
        if u._PREVIEW is not None:
            u._PREVIEW.hide()
        path, _filter = QFileDialog.getOpenFileName(
            self, _("select an source image"), u._RECENT_SOURCE_DIR or "",
            u._IMAGE_FILE_FILTER,
        )
        if path and is_image(path):
            modules.globals.source_path = path
            u._RECENT_SOURCE_DIR = os.path.dirname(path)
            self.source_label.setPixmap(u.render_image_preview(path, (SIMPLE_TILE, SIMPLE_TILE)))
            self.source_label.setText("")
        elif not path:
            return
        else:
            modules.globals.source_path = None
            self.source_label.clear()
            self.source_label.setText(_("Face"))

    def _on_select_target(self) -> None:
        u = _ui()
        if u._PREVIEW is not None:
            u._PREVIEW.hide()
        path, _filter = QFileDialog.getOpenFileName(
            self, _("select an target image or video"), u._RECENT_TARGET_DIR or "",
            u._MEDIA_FILE_FILTER,
        )
        if not path:
            return
        if is_image(path):
            modules.globals.target_path = path
            u._RECENT_TARGET_DIR = os.path.dirname(path)
            self.target_label.setPixmap(u.render_image_preview(path, (SIMPLE_TILE, SIMPLE_TILE)))
            self.target_label.setText("")
        elif is_video(path):
            modules.globals.target_path = path
            u._RECENT_TARGET_DIR = os.path.dirname(path)
            pm = u.render_video_preview(path, (SIMPLE_TILE, SIMPLE_TILE))
            if pm:
                self.target_label.setPixmap(pm)
                self.target_label.setText("")
        else:
            modules.globals.target_path = None
            self.target_label.clear()
            self.target_label.setText(_("Target"))

    def _on_start(self) -> None:
        u = _ui()
        if not modules.globals.source_path:
            u.update_status(_("Please select a source image first"))
            return
        if not modules.globals.target_path:
            u.update_status(_("Please select a target image or video first"))
            return
        if modules.globals.map_faces:
            u.update_status(_("Map faces is on: switching to the full interface."))
            self._request_switch("full")
            return
        self._select_output_and_start()

    def _select_output_and_start(self) -> None:
        _ui()._pick_output_and_start(self, self._start_cb)

    def _on_live(self) -> None:
        u = _ui()
        idx = self.cb_camera.currentIndex()
        if idx < 0 or idx >= len(self._camera_indices):
            u.update_status("No camera available")
            return
        u._start_live(self._camera_indices[idx])

