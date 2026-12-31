"""Simple frosted-blur backdrop and cards for the "Blur" theme.

Unlike the earlier liquid-glass experiment there are no bloom, sheen, grain or
rim-light layers: a card simply shows a blurred (slightly magnified) copy of
the backdrop behind it, a light dim tint and a thin bright highlight along the
top edge.

The backdrop itself is selectable in the app (``modules.globals.app_background``):
an image file (built-in from ``assets/backgrounds`` or any user picture) or the
default deep-blue gradient when the value is empty.
"""

from __future__ import annotations

import os
import sys
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QPoint, QRectF, Qt, Signal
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
)
from PySide6.QtWidgets import QGroupBox, QWidget

import modules.globals
from modules.paths import BUNDLE_DIR

BLUR_THEME = "Blur"
CARD_RADIUS = 14.0
CARD_SHADOW = 10         # transparent margin around the visible card
CARD_SHADOW_DY = 4
CARD_SHADOW_SIGMA = 6.0
BLUR_SIGMA = 20.0        # backdrop blur radius in window pixels
GLASS_ZOOM = 1.10        # slight magnification of the blurred backdrop

BACKGROUNDS_DIR = os.path.join(BUNDLE_DIR, "assets", "backgrounds")

_BG_CACHE = {"key": None, "img": None}


def glass_enabled() -> bool:
    """True when the active theme is the blurred-glass theme."""
    return getattr(modules.globals, "theme", "") == BLUR_THEME


def list_backgrounds() -> list[str]:
    """Paths of the bundled backdrop pictures (sorted)."""
    if not os.path.isdir(BACKGROUNDS_DIR):
        return []
    result = []
    for name in sorted(os.listdir(BACKGROUNDS_DIR)):
        if name.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp")):
            result.append(os.path.join(BACKGROUNDS_DIR, name))
    return result


def _background_image() -> Optional[np.ndarray]:
    """Selected backdrop as RGB float32, reloaded when the choice changes."""
    path = getattr(modules.globals, "app_background", "") or ""
    if not path or not os.path.isfile(path):
        return None
    try:
        key = (path, os.path.getmtime(path))
    except OSError:
        return None
    if _BG_CACHE["key"] != key:
        img = None
        try:
            from modules import imread_unicode
            img = imread_unicode(path)
        except Exception:
            img = cv2.imread(path, cv2.IMREAD_COLOR)
        _BG_CACHE["img"] = None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32)
        _BG_CACHE["key"] = key
    return _BG_CACHE["img"]


def _render_backdrop(width: int, height: int) -> np.ndarray:
    """Render the (static) backdrop as RGB uint8 array of (height, width)."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    xn = xx / max(width - 1, 1)
    yn = yy / max(height - 1, 1)

    top = np.array((16, 26, 52), np.float32)
    bottom = np.array((26, 20, 56), np.float32)
    mix = np.clip(0.5 * xn + 0.5 * yn, 0.0, 1.0)[..., None]
    img = top * (1.0 - mix) + bottom * mix

    art = _background_image()
    if art is not None:
        ah, aw = art.shape[:2]
        scale = max(width / float(aw), height / float(ah))
        nw, nh = max(width, int(round(aw * scale))), max(height, int(round(ah * scale)))
        resized = cv2.resize(art, (nw, nh), interpolation=cv2.INTER_AREA)
        ox, oy = (nw - width) // 2, (nh - height) // 2
        crop = resized[oy:oy + height, ox:ox + width]
        if crop.shape[0] == height and crop.shape[1] == width:
            img = crop * 0.86
    else:
        # Two very soft colour glows make the blur visible without being loud.
        for (gx, gy, gr, colour, strength) in (
            (0.18, 0.15, 0.42, (0, 150, 220), 0.34),
            (0.85, 0.82, 0.48, (120, 80, 220), 0.30),
        ):
            g = np.exp(-(((xn - gx) ** 2 + (yn - gy) ** 2) / (2.0 * gr * gr)))
            img = img + np.array(colour, np.float32) * (g[..., None] * strength)

    return np.clip(img, 0.0, 255.0).astype(np.uint8)


def _array_to_pixmap(rgb: np.ndarray) -> QPixmap:
    rgb = np.ascontiguousarray(rgb)
    h, w = rgb.shape[:2]
    qimg = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def _blur_argb_image(img: QImage, sigma: float) -> QImage:
    w, h = img.width(), img.height()
    ptr = img.constBits()
    arr = np.frombuffer(ptr, np.uint8, h * img.bytesPerLine()).reshape(h, img.bytesPerLine())
    arr = arr[:, : w * 4].reshape(h, w, 4).copy()
    blurred = cv2.GaussianBlur(arr, (0, 0), sigma)
    return QImage(blurred.data, w, h, w * 4, QImage.Format.Format_ARGB32_Premultiplied).copy()


class GlassBackdrop(QWidget):
    """Root widget that paints the backdrop and feeds blurred pixels to cards."""

    changed = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("glassRoot")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)
        self._pixmap: Optional[QPixmap] = None
        self.blur_pixmap: Optional[QPixmap] = None
        self.blur_scale = 0.5

    def refresh(self) -> None:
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
        small = _render_backdrop(gw, gh)
        full = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        self._pixmap = _array_to_pixmap(full)
        sigma_small = max(BLUR_SIGMA * (gw / float(w)), 1.0)
        blurred = cv2.GaussianBlur(small, (0, 0), sigma_small)
        self.blur_pixmap = _array_to_pixmap(blurred)
        self.blur_scale = gw / float(w)
        self.update()

    def paintEvent(self, event):
        if not glass_enabled() or self._pixmap is None:
            return
        painter = QPainter(self)
        painter.drawPixmap(0, 0, self._pixmap)
        painter.end()


class GlassCard(QGroupBox):
    """Frosted card: blurred backdrop + light tint + thin top highlight."""

    def __init__(self, title: str = "", parent: Optional[QWidget] = None):
        super().__init__(title, parent)
        self.setObjectName("glassCard")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)
        self._radius = CARD_RADIUS
        self._shadow_pm: Optional[QPixmap] = None
        self._shadow_size = (0, 0)
        self._backdrop_ref: Optional[GlassBackdrop] = None
        self._backdrop_connected = False

    def setLayout(self, layout):  # noqa: N802 (Qt naming)
        if layout is not None:
            m = CARD_SHADOW
            layout.setContentsMargins(m + 16, m + 40, m + 16, m + 14)
            layout.setSpacing(8)
        super().setLayout(layout)

    def invalidate_cache(self) -> None:
        self._shadow_pm = None
        self._shadow_size = (0, 0)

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
        p.setBrush(QColor(0, 2, 10, 140))
        m = CARD_SHADOW
        p.drawRoundedRect(
            QRectF(m, m + CARD_SHADOW_DY, w - 2 * m, h - 2 * m),
            self._radius,
            self._radius,
        )
        p.end()
        self._shadow_pm = QPixmap.fromImage(_blur_argb_image(img, CARD_SHADOW_SIGMA))
        return self._shadow_pm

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

        shadow = self._ensure_shadow()
        if shadow is not None:
            painter.drawPixmap(0, 0, shadow)

        painter.save()
        painter.setClipPath(path)

        # 1) blurred backdrop sampled slightly magnified through the glass
        bd = self._backdrop_ref
        if bd is not None and bd.blur_pixmap is not None and not bd.blur_pixmap.isNull():
            origin = self.mapTo(bd, QPoint(0, 0))
            s = bd.blur_scale
            bp = bd.blur_pixmap
            cx = origin.x() + card.center().x()
            cy = origin.y() + card.center().y()
            sw = card.width() / GLASS_ZOOM
            sh = card.height() / GLASS_ZOOM
            src = QRectF((cx - sw / 2.0) * s, (cy - sh / 2.0) * s, sw * s, sh * s)
            clipped = src.intersected(QRectF(0, 0, bp.width(), bp.height()))
            if clipped.width() > 1.0 and clipped.height() > 1.0:
                painter.drawPixmap(card, bp, clipped)
            painter.fillRect(card, QColor(10, 18, 36, 72))
        else:
            painter.fillRect(card, QColor(22, 34, 64, 225))

        # 2) light translucent tint, brighter at the top
        tint = QLinearGradient(card.topLeft(), card.bottomLeft())
        tint.setColorAt(0.0, QColor(255, 255, 255, 30))
        tint.setColorAt(0.35, QColor(255, 255, 255, 10))
        tint.setColorAt(1.0, QColor(255, 255, 255, 6))
        painter.fillRect(card, QBrush(tint))
        painter.restore()

        # 3) hairline border with a small highlight along the top-left edge
        border = QLinearGradient(card.topLeft(), card.bottomRight())
        border.setColorAt(0.0, QColor(255, 255, 255, 150))
        border.setColorAt(0.35, QColor(255, 255, 255, 52))
        border.setColorAt(1.0, QColor(255, 255, 255, 34))
        painter.setPen(QPen(QBrush(border), 1.2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)

        highlight_end = card.left() + card.width() * 0.55
        highlight = QLinearGradient(card.left(), card.top(), highlight_end, card.top())
        highlight.setColorAt(0.0, QColor(255, 255, 255, 210))
        highlight.setColorAt(1.0, QColor(255, 255, 255, 0))
        painter.setPen(QPen(QBrush(highlight), 1.6))
        top_line = QPainterPath()
        top_line.moveTo(card.left() + radius, card.top() + 1.0)
        top_line.lineTo(highlight_end, card.top() + 1.0)
        painter.drawPath(top_line)

        # 4) title
        title = self.title().replace("&&", "&")
        if title:
            font = QFont(self.font())
            font.setWeight(QFont.Weight.DemiBold)
            if font.pointSizeF() < 10.0:
                font.setPointSizeF(10.0)
            painter.setFont(font)
            painter.setPen(QColor(228, 242, 255, 240))
            painter.drawText(
                QRectF(card.left() + 18, card.top() + 10, card.width() - 36, 26),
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
        dwm.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(dark), ctypes.sizeof(dark))
        corner = ctypes.c_int(2)
        dwm.DwmSetWindowAttribute(hwnd, 33, ctypes.byref(corner), ctypes.sizeof(corner))
    except Exception:
        pass
