"""Real blurred "liquid glass" rendering for the PySide6 UI.

Qt stylesheets cannot blur what is *behind* a widget, so the old Liquid Glass
theme only drew translucent gradients over a static image.  This module renders
the actual effect:

* :class:`GlassBackdrop` paints a living, animated backdrop (navy gradient +
  artwork + slowly drifting coloured light blobs) and keeps a pre-blurred copy
  of it.
* :class:`GlassCard` paints itself by sampling that blurred backdrop inside its
  rounded rect (slightly magnified, as if seen through a lens), then adds the
  glass layers on top: tint, top glow, specular bloom, diagonal sheen, film
  grain, inner rim light, hairline border and a soft cached shadow.

Everything is sampled from pre-computed pixmaps, so cards repaint cheaply and
the backdrop can animate without re-blurring the whole window every frame.
"""

from __future__ import annotations

import math
import os
import sys
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import QGroupBox, QWidget

import modules.globals
from modules.paths import ROOT_DIR

GLASS_THEME = "Liquid Glass"

CARD_RADIUS = 24.0
CARD_SHADOW = 16          # transparent margin around the visible glass card
CARD_SHADOW_DY = 8        # shadow offset downwards
CARD_SHADOW_SIGMA = 10.0
BLUR_SIGMA = 28.0         # backdrop blur radius in window pixels
GLASS_ZOOM = 1.12         # magnification of the backdrop inside a card (lens)

_BACKDROP_ART = os.path.join(ROOT_DIR, "assets", "glass_bg.png")

_ART_CACHE: Optional[np.ndarray] = None
_ART_LOADED = False

# (x, y, radius, RGB colour, strength, phase, speed) — fractions of the window.
_BLOBS = (
    (0.12, 0.14, 0.30, (0, 196, 255), 0.95, 0.0, 1.0),
    (0.90, 0.08, 0.34, (150, 96, 255), 0.90, 1.3, 0.8),
    (0.82, 0.58, 0.30, (255, 86, 190), 0.62, 2.1, 0.7),
    (0.14, 0.74, 0.36, (0, 224, 196), 0.72, 3.0, 0.9),
    (0.50, 0.40, 0.26, (52, 120, 255), 0.55, 4.2, 0.6),
)

_NOISE_TILE: Optional[QPixmap] = None
_NOISE_SIZE = 96


def glass_enabled() -> bool:
    """True when the active theme is Liquid Glass."""
    return getattr(modules.globals, "theme", GLASS_THEME) == GLASS_THEME


def _load_art() -> Optional[np.ndarray]:
    global _ART_CACHE, _ART_LOADED
    if _ART_LOADED:
        return _ART_CACHE
    _ART_LOADED = True
    if not os.path.isfile(_BACKDROP_ART):
        return None
    img = cv2.imread(_BACKDROP_ART, cv2.IMREAD_COLOR)
    if img is None:
        return None
    _ART_CACHE = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
    return _ART_CACHE


def _render_backdrop(width: int, height: int, phase: float) -> np.ndarray:
    """Render the animated backdrop as an RGB uint8 array of (height, width)."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xn = xx / max(width - 1, 1)
    yn = yy / max(height - 1, 1)

    top = np.array((9, 18, 44), np.float32)
    bottom = np.array((20, 14, 48), np.float32)
    mix = np.clip(0.55 * xn + 0.45 * yn, 0.0, 1.0)[..., None]
    img = top * (1.0 - mix) + bottom * mix

    art = _load_art()
    if art is not None:
        ah, aw = art.shape[:2]
        scale = max(width / aw, height / ah)
        nw, nh = max(1, int(round(aw * scale))), max(1, int(round(ah * scale)))
        resized = cv2.resize(art, (nw, nh), interpolation=cv2.INTER_AREA)
        ox, oy = (nw - width) // 2, (nh - height) // 2
        crop = resized[oy:oy + height, ox:ox + width]
        if crop.shape[0] == height and crop.shape[1] == width:
            img = img * 0.70 + crop * 0.30

    for bx, by, br, colour, strength, ph, sp in _BLOBS:
        cx = bx + 0.040 * math.sin(phase * sp + ph)
        cy = by + 0.050 * math.cos(phase * sp * 0.8 + ph * 1.7)
        g = np.exp(-(((xn - cx) ** 2 + (yn - cy) ** 2) / (2.0 * br * br)))
        img += np.array(colour, np.float32) * (g[..., None] * strength * 0.30)

    # Keep the backdrop deep and moody so light text on glass stays readable.
    img *= 0.95
    img = np.clip(img, 0.0, 255.0)
    return img.astype(np.uint8)


def _array_to_pixmap(rgb: np.ndarray) -> QPixmap:
    rgb = np.ascontiguousarray(rgb)
    h, w = rgb.shape[:2]
    qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def _blur_argb_image(img: QImage, sigma: float) -> QImage:
    """Gaussian-blur an ARGB32_Premultiplied image channel by channel."""
    w, h = img.width(), img.height()
    ptr = img.constBits()
    arr = np.frombuffer(ptr, np.uint8, h * img.bytesPerLine()).reshape(h, img.bytesPerLine())
    arr = arr[:, : w * 4].reshape(h, w, 4).copy()
    blurred = cv2.GaussianBlur(arr, (0, 0), sigma)
    out = QImage(blurred.data, w, h, w * 4, QImage.Format.Format_ARGB32_Premultiplied).copy()
    return out


def _noise_tile() -> QPixmap:
    global _NOISE_TILE
    if _NOISE_TILE is not None:
        return _NOISE_TILE
    rng = np.random.default_rng(7)
    size = _NOISE_SIZE
    alpha = rng.integers(0, 20, (size, size), dtype=np.uint8)
    # Slightly brighten the speckle so it reads as fine glass grain.
    lum = rng.integers(180, 256, (size, size), dtype=np.uint8)
    rgba = np.dstack([lum, lum, lum, alpha])
    rgba = np.ascontiguousarray(rgba)
    qimg = QImage(rgba.data, size, size, size * 4, QImage.Format.Format_RGBA8888)
    _NOISE_TILE = QPixmap.fromImage(qimg.copy())
    return _NOISE_TILE


class GlassBackdrop(QWidget):
    """Animated backdrop widget that also serves blurred pixels to GlassCards."""

    changed = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("glassRoot")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)
        self._phase = 0.0
        self._pixmap: Optional[QPixmap] = None
        self._dirty = True
        self.blur_pixmap: Optional[QPixmap] = None
        self.blur_scale = 0.5
        self._timer = QTimer(self)
        self._timer.setInterval(50)  # ~20 fps, slow drift
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    @property
    def phase(self) -> float:
        return self._phase

    def _tick(self) -> None:
        if not glass_enabled() or not self.isVisible():
            return
        self._phase += 0.045
        self._rebuild()
        self.changed.emit()

    def refresh(self) -> None:
        """Force a rebuild now (e.g. after theme switch or resize)."""
        self._rebuild()
        self.changed.emit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refresh()

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()

    def _rebuild(self) -> None:
        w, h = self.width(), self.height()
        if w < 8 or h < 8:
            return
        gw, gh = max(w // 2, 32), max(h // 2, 32)
        small = _render_backdrop(gw, gh, self._phase)
        full = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        self._pixmap = _array_to_pixmap(full)
        sigma_small = max(BLUR_SIGMA * (gw / float(w)), 1.0)
        blurred = cv2.GaussianBlur(small, (0, 0), sigma_small)
        self.blur_pixmap = _array_to_pixmap(blurred)
        self.blur_scale = gw / float(w)
        self._dirty = False
        self.update()

    def paintEvent(self, event):
        if not glass_enabled() or self._pixmap is None:
            return
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._pixmap)
        painter.end()


class GlassCard(QGroupBox):
    """Frosted-glass card: blurred backdrop + layered light effects."""

    def __init__(self, title: str = "", parent: Optional[QWidget] = None):
        super().__init__(title, parent)
        self.setObjectName("glassCard")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)
        self._radius = CARD_RADIUS
        self._shadow_pm: Optional[QPixmap] = None
        self._shadow_size = (0, 0)
        self._backdrop_ref: Optional[GlassBackdrop] = None
        self._backdrop_connected = False

    # -- layout -------------------------------------------------------------
    def setLayout(self, layout):  # noqa: N802 (Qt naming)
        if layout is not None:
            m = CARD_SHADOW
            layout.setContentsMargins(m + 20, m + 46, m + 20, m + 16)
            layout.setSpacing(10)
        super().setLayout(layout)

    # -- backdrop link ------------------------------------------------------
    def _backdrop(self) -> Optional[GlassBackdrop]:
        parent = self.parentWidget()
        while parent is not None:
            if isinstance(parent, GlassBackdrop):
                return parent
            parent = parent.parentWidget()
        return None

    def _ensure_backdrop_link(self) -> None:
        bd = self._backdrop()
        if bd is self._backdrop_ref:
            return
        self._backdrop_ref = bd
        if bd is not None and not self._backdrop_connected:
            bd.changed.connect(self.update)
            self._backdrop_connected = True

    def showEvent(self, event):
        super().showEvent(event)
        self._ensure_backdrop_link()

    # -- cached shadow ------------------------------------------------------
    def _ensure_shadow(self) -> Optional[QPixmap]:
        w, h = self.width(), self.height()
        if self._shadow_pm is not None and self._shadow_size == (w, h):
            return self._shadow_pm
        self._shadow_size = (w, h)
        if w <= 2 * CARD_SHADOW + 4 or h <= 2 * CARD_SHADOW + 4:
            self._shadow_pm = None
            return None
        img = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
        img.fill(Qt.GlobalColor.transparent)
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 4, 18, 165))
        m = CARD_SHADOW
        p.drawRoundedRect(
            QRectF(m, m + CARD_SHADOW_DY, w - 2 * m, h - 2 * m),
            self._radius,
            self._radius,
        )
        p.end()
        blurred = _blur_argb_image(img, CARD_SHADOW_SIGMA)
        self._shadow_pm = QPixmap.fromImage(blurred)
        return self._shadow_pm

    # -- painting -----------------------------------------------------------
    def paintEvent(self, event):  # noqa: N802 (Qt naming)
        if not glass_enabled():
            super().paintEvent(event)
            return
        self._ensure_backdrop_link()
        painter = QPainter(self)
        painter.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
            | QPainter.RenderHint.TextAntialiasing
        )
        w, h = self.width(), self.height()
        m = CARD_SHADOW
        card = QRectF(m, m, max(w - 2 * m, 0), max(h - 2 * m, 0))
        if card.width() <= 2 or card.height() <= 2:
            painter.end()
            return
        radius = self._radius
        path = QPainterPath()
        path.addRoundedRect(card, radius, radius)

        # 1) soft shadow
        shadow = self._ensure_shadow()
        if shadow is not None:
            painter.drawPixmap(0, 0, shadow)

        painter.save()
        painter.setClipPath(path)

        # 2) blurred backdrop sampled through a lens (magnified + neutral tint)
        bd = self._backdrop_ref
        if bd is not None and bd.blur_pixmap is not None and not bd.blur_pixmap.isNull():
            origin = self.mapTo(bd, QPoint(0, 0))
            s = bd.blur_scale
            bp = bd.blur_pixmap
            cx = origin.x() + card.center().x()
            cy = origin.y() + card.center().y()
            sw = card.width() / GLASS_ZOOM
            sh = card.height() / GLASS_ZOOM
            sx = cx - sw / 2.0
            sy = cy - sh / 2.0
            src = QRectF(sx * s, sy * s, sw * s, sh * s)
            bounds = QRectF(0, 0, bp.width(), bp.height())
            clipped = src.intersected(bounds)
            if clipped.width() > 1.0 and clipped.height() > 1.0:
                painter.drawPixmap(card, bp, clipped)
            # Dim the refracted image a little for text contrast.
            painter.fillRect(card, QColor(8, 16, 36, 92))
        else:
            painter.fillRect(card, QColor(22, 34, 64, 220))

        # 3) cool translucent tint (stronger top-left, lighter bottom-right)
        tint = QLinearGradient(card.topLeft(), card.bottomRight())
        tint.setColorAt(0.0, QColor(255, 255, 255, 44))
        tint.setColorAt(0.45, QColor(255, 255, 255, 16))
        tint.setColorAt(1.0, QColor(150, 196, 255, 24))
        painter.fillRect(card, QBrush(tint))

        # 4) body shading: light from above, inner shadow below
        glow = QLinearGradient(card.topLeft(), card.bottomLeft())
        glow.setColorAt(0.0, QColor(255, 255, 255, 56))
        glow.setColorAt(0.22, QColor(255, 255, 255, 0))
        glow.setColorAt(0.80, QColor(0, 0, 0, 0))
        glow.setColorAt(1.0, QColor(2, 8, 26, 70))
        painter.fillRect(card, QBrush(glow))

        # 5) specular bloom at the top-left corner
        bloom = QRadialGradient(
            QPointF(card.left() + card.width() * 0.18, card.top() + card.height() * 0.02),
            max(card.width() * 0.55, 80.0),
        )
        bloom.setColorAt(0.0, QColor(255, 255, 255, 76))
        bloom.setColorAt(0.38, QColor(255, 255, 255, 18))
        bloom.setColorAt(1.0, QColor(255, 255, 255, 0))
        painter.fillRect(card, QBrush(bloom))

        # 6) diagonal liquid sheen streak
        sheen_end = card.topLeft() + QPointF(card.width() * 0.6, card.height() * 0.95)
        sheen = QLinearGradient(card.topLeft(), sheen_end)
        sheen.setColorAt(0.0, QColor(255, 255, 255, 0))
        sheen.setColorAt(0.40, QColor(255, 255, 255, 26))
        sheen.setColorAt(0.50, QColor(255, 255, 255, 6))
        sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
        painter.fillRect(card, QBrush(sheen))

        # 7) fine film grain
        painter.setOpacity(0.38)
        painter.fillRect(card, QBrush(_noise_tile()))
        painter.setOpacity(1.0)
        painter.restore()

        # 8) inner rim light (bright top-left, subtle elsewhere)
        rim_path = QPainterPath()
        inset = 1.4
        rim_path.addRoundedRect(
            card.adjusted(inset, inset, -inset, -inset),
            max(radius - inset, 1.0),
            max(radius - inset, 1.0),
        )
        rim = QLinearGradient(card.topLeft(), card.bottomRight())
        rim.setColorAt(0.0, QColor(255, 255, 255, 170))
        rim.setColorAt(0.30, QColor(255, 255, 255, 44))
        rim.setColorAt(0.68, QColor(255, 255, 255, 10))
        rim.setColorAt(1.0, QColor(186, 220, 255, 78))
        painter.setPen(QPen(QBrush(rim), 1.8))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(rim_path)

        # 9) outer hairline
        painter.setPen(QPen(QColor(255, 255, 255, 24), 1.0))
        painter.drawPath(path)

        # 10) title
        title = self.title()
        if title:
            font = QFont(self.font())
            font.setWeight(QFont.Weight.DemiBold)
            if font.pointSizeF() < 10.5:
                font.setPointSizeF(10.5)
            painter.setFont(font)
            painter.setPen(QColor(214, 238, 255, 240))
            painter.drawText(
                QRectF(card.left() + 22, card.top() + 12, card.width() - 44, 30),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                title,
            )
        painter.end()


def polish_window(window) -> None:
    """Dark title bar + rounded corners on Windows 10/11 (best effort)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        hwnd = int(window.winId())
        dwm = ctypes.windll.dwmapi
        dark = ctypes.c_int(1)
        # 20 = DWMWA_USE_IMMERSIVE_DARK_MODE (Win10 1809+)
        dwm.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(dark), ctypes.sizeof(dark))
        corner = ctypes.c_int(2)
        # 33 = DWMWA_WINDOW_CORNER_PREFERENCE, 2 = DWMWCP_ROUND (Win11)
        dwm.DwmSetWindowAttribute(hwnd, 33, ctypes.byref(corner), ctypes.sizeof(corner))
    except Exception:
        pass
