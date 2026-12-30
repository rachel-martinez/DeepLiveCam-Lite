"""Selectable UI themes, including a liquid-glass style.

The Liquid Glass theme is painted by :mod:`modules.glass`: cards are frosted
glass widgets (:class:`modules.glass.GlassCard`) drawn over an animated
backdrop (:class:`modules.glass.GlassBackdrop`).  The stylesheet below styles
all the controls that sit on top of the glass so they stay translucent and
readable.

Usage:
    from modules import themes
    themes.apply_theme(app, modules.globals.theme)
"""

from __future__ import annotations

THEME_NAMES = ("Liquid Glass", "Neon Dark", "Classic Light")
DEFAULT_THEME = "Liquid Glass"

_FONT_STACK = '"Segoe UI Variable Display", "Segoe UI", "SF Pro Display", "Helvetica Neue", Arial, sans-serif'


def _build_stylesheet(p: dict) -> str:
    return f"""
QMainWindow, QDialog {{
    background: {p["window"]};
    color: {p["text"]};
    font-family: {_FONT_STACK};
    font-size: 10.5pt;
}}
QWidget {{
    color: {p["text"]};
    font-family: {_FONT_STACK};
    font-size: 10.5pt;
}}
QToolTip {{
    background: {p["menu"]};
    color: {p["text"]};
    border: 1px solid {p["border"]};
    border-radius: 8px;
    padding: 6px 8px;
}}

QGroupBox {{
    background: {p["panel"]};
    border: 1px solid {p["border"]};
    border-radius: 16px;
    margin-top: 16px;
    padding-top: 22px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0 10px;
    color: {p["accent_text"]};
}}
QFrame#card {{
    background: {p["panel"]};
    border: 1px solid {p["border"]};
    border-radius: 16px;
}}

QPushButton {{
    background: {p["panel_alt"]};
    color: {p["text"]};
    border: 1px solid {p["button_border"]};
    border-radius: 12px;
    padding: 9px 18px;
    font-weight: 600;
}}
QPushButton:hover {{
    background: {p["panel_hover"]};
    border-color: {p["accent"]};
}}
QPushButton:pressed {{ background: {p["button_pressed"]}; }}
QPushButton:disabled {{
    background: {p["disabled"]};
    color: {p["muted"]};
    border-color: transparent;
}}
QPushButton#accent {{
    background: {p["button"]};
    color: {p["button_text"]};
    border: 1px solid {p["button_border"]};
}}
QPushButton#accent:hover {{ background: {p["button_hover"]}; }}
QPushButton#accent:pressed {{ background: {p["button_pressed"]}; }}
QPushButton#accent:disabled {{
    background: {p["disabled"]};
    color: {p["muted"]};
}}
QPushButton#secondary {{
    background: {p["panel_alt"]};
    color: {p["text"]};
    border: 1px solid {p["border"]};
}}
QPushButton#secondary:hover {{ background: {p["panel_hover"]}; }}
QPushButton#danger {{
    background: {p["danger"]};
    color: #ffffff;
    border: 1px solid {p["danger"]};
}}
QPushButton#danger:hover {{ background: {p["danger_hover"]}; }}

QComboBox {{
    background: {p["panel_alt"]};
    color: {p["text"]};
    border: 1px solid {p["border"]};
    border-radius: 10px;
    padding: 6px 12px;
    min-height: 22px;
}}
QComboBox:hover {{ border-color: {p["accent"]}; }}
QComboBox:focus {{ border-color: {p["accent"]}; }}
QComboBox:disabled {{ background: {p["disabled"]}; color: {p["muted"]}; }}
QComboBox QAbstractItemView {{
    background: {p["menu"]};
    color: {p["text"]};
    border: 1px solid {p["border"]};
    border-radius: 8px;
    outline: none;
    padding: 4px;
    selection-background-color: {p["accent"]};
    selection-color: {p["menu_text"]};
}}

QCheckBox {{
    spacing: 10px;
    padding: 5px 0;
    color: {p["text"]};
    background: transparent;
}}
QCheckBox::indicator {{
    width: 40px;
    height: 22px;
    border-radius: 11px;
    background: {p["track"]};
    border: 1px solid {p["border"]};
}}
QCheckBox::indicator:hover {{ border-color: {p["accent"]}; }}
QCheckBox::indicator:checked {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {p["accent"]}, stop:1 {p["accent2"]});
    border: 1px solid {p["button_border"]};
}}

QSlider {{ min-height: 22px; }}
QSlider::groove:horizontal {{
    height: 6px;
    background: {p["track"]};
    border-radius: 3px;
    margin: 0 3px;
}}
QSlider::sub-page:horizontal {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {p["accent"]}, stop:1 {p["accent2"]});
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    background: {p["handle"]};
    width: 14px;
    height: 14px;
    margin: -6px 0;
    border-radius: 9px;
    border: 2px solid {p["button_border"]};
}}
QSlider::handle:horizontal:hover {{ border-color: {p["accent"]}; }}

QLabel#imageDrop {{
    background: {p["panel_alt"]};
    border: 2px dashed {p["border"]};
    border-radius: 14px;
    color: {p["muted"]};
}}
QLabel#statusLabel {{ color: {p["muted"]}; font-size: 9.5pt; font-style: italic; background: transparent; }}
QLabel#linkLabel {{ color: {p["accent"]}; text-decoration: underline; background: transparent; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{
    background: transparent;
    width: 10px;
    margin: 4px 2px 4px 2px;
}}
QScrollBar::handle:vertical {{
    background: {p["track"]};
    border-radius: 3px;
    min-height: 30px;
}}
QScrollBar::handle:vertical:hover {{ background: {p["accent"]}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
{p.get("extra", "")}
"""


_PALETTES = {
    "Liquid Glass": {
        "window": "#0b1428",
        "extra": """
/* The backdrop is painted by modules.glass.GlassBackdrop; the window itself
   stays transparent so dialogs keep their solid fallback colour. */
QMainWindow { background: transparent; }
QWidget#glassRoot { background: transparent; }
QScrollArea#glassScroll, QScrollArea#glassScroll > QWidget > QWidget {
    background: transparent;
}
/* GlassCard draws everything itself: no QSS box behind the frosted paint. */
QGroupBox#glassCard {
    background: transparent;
    border: none;
    margin-top: 0;
    padding-top: 0;
}
""",
        "panel": "rgba(255, 255, 255, 22)",
        "panel_alt": "rgba(255, 255, 255, 28)",
        "panel_hover": "rgba(255, 255, 255, 46)",
        "border": "rgba(255, 255, 255, 88)",
        "menu": "#14223d",
        "menu_text": "#ffffff",
        "text": "#f2f7ff",
        "muted": "#b9cbe4",
        "accent": "#69d7ff",
        "accent2": "#b488ff",
        "accent_text": "#a9e9ff",
        "button": "qlineargradient(x1:0, y1:0, x2:1, y2:1, "
                  "stop:0 rgba(64, 186, 255, 235), stop:1 rgba(150, 112, 255, 235))",
        "button_hover": "qlineargradient(x1:0, y1:0, x2:1, y2:1, "
                        "stop:0 rgba(92, 208, 255, 250), stop:1 rgba(174, 140, 255, 250))",
        "button_pressed": "rgba(62, 132, 226, 235)",
        "button_text": "#ffffff",
        "button_border": "rgba(255, 255, 255, 110)",
        "track": "rgba(255, 255, 255, 42)",
        "handle": "#f6fbff",
        "disabled": "rgba(255, 255, 255, 16)",
        "danger": "rgba(226, 78, 104, 225)",
        "danger_hover": "rgba(248, 102, 126, 245)",
    },
    "Neon Dark": {
        "window": "qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #05080d, stop:1 #111627)",
        "panel": "rgba(15, 24, 38, 235)",
        "panel_alt": "rgba(25, 36, 54, 235)",
        "panel_hover": "rgba(35, 50, 72, 245)",
        "border": "#2b6f8a",
        "menu": "#0b111c",
        "menu_text": "#ffffff",
        "text": "#d9f8ff",
        "muted": "#8bb3c4",
        "accent": "#00e5ff",
        "accent2": "#9464f0",
        "accent_text": "#4df3ff",
        "button": "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #008b9e, stop:1 #7648d8)",
        "button_hover": "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #00b3cc, stop:1 #9464f0)",
        "button_pressed": "#005b73",
        "button_text": "#ffffff",
        "button_border": "#1edcff",
        "track": "#24384a",
        "handle": "#00e5ff",
        "disabled": "#1b2634",
        "danger": "#e03964",
        "danger_hover": "#ff547c",
    },
    "Classic Light": {
        "window": "qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #f7f9fc, stop:1 #e8eef6)",
        "panel": "rgba(255, 255, 255, 235)",
        "panel_alt": "#ffffff",
        "panel_hover": "#f2f6fc",
        "border": "#cbd5e1",
        "menu": "#ffffff",
        "menu_text": "#ffffff",
        "text": "#1f2937",
        "muted": "#5f6f84",
        "accent": "#2563eb",
        "accent2": "#60a5fa",
        "accent_text": "#1d4ed8",
        "button": "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #2563eb, stop:1 #4f46e5)",
        "button_hover": "qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #3b82f6, stop:1 #6366f1)",
        "button_pressed": "#1d4ed8",
        "button_text": "#ffffff",
        "button_border": "#1d4ed8",
        "track": "#d7dfeb",
        "handle": "#ffffff",
        "disabled": "#e5e9f0",
        "danger": "#dc2626",
        "danger_hover": "#ef4444",
    },
}

STYLESHEETS = {name: _build_stylesheet(palette) for name, palette in _PALETTES.items()}


def normalize(name: str | None) -> str:
    return name if name in STYLESHEETS else DEFAULT_THEME


def apply_theme(app, name: str | None) -> str:
    """Apply a stylesheet to QApplication and return the applied theme name."""
    chosen = normalize(name)
    app.setStyleSheet(STYLESHEETS[chosen])
    return chosen
