"""Selectable UI themes.

The default theme, ``Windows 10 Dark``, mimics the dark File Explorer of
Windows 10: flat #202020 window, #272727 panels, thin #3a3a3a borders, square
checkboxes, the Windows blue accent (#0078d4 / #4cc2ff) and compact 4 px
corners.

``Blur`` is the frosted-glass look: cards are painted by :mod:`modules.glass`
(a blurred, dimmed copy of the chosen backdrop + a thin light highlight) and
the backdrop itself is selectable in the Design tab.

Usage:
    from modules import themes
    themes.apply_theme(app, modules.globals.theme)
"""

from __future__ import annotations

THEME_NAMES = ("Windows 10 Dark", "Blur", "Neon Dark", "Classic Light")
DEFAULT_THEME = "Windows 10 Dark"

_FONT_STACK = '"Segoe UI", "Segoe UI Variable Display", "SF Pro Display", "Helvetica Neue", Arial, sans-serif'


def _build_stylesheet(p: dict) -> str:
    return f"""
QMainWindow, QDialog {{
    background: {p["window"]};
    color: {p["text"]};
    font-family: {_FONT_STACK};
    font-size: 9.5pt;
}}
QWidget {{
    color: {p["text"]};
    font-family: {_FONT_STACK};
    font-size: 9.5pt;
}}
QToolTip {{
    background: {p["menu"]};
    color: {p["text"]};
    border: 1px solid {p["border"]};
    border-radius: 6px;
    padding: 4px 6px;
}}

QGroupBox {{
    background: {p["panel"]};
    border: 1px solid {p["border"]};
    border-radius: 8px;
    margin-top: 14px;
    padding-top: 18px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    padding: 0 4px;
    color: {p["accent_text"]};
}}
QFrame#card {{
    background: {p["panel"]};
    border: 1px solid {p["border"]};
    border-radius: 8px;
}}

QPushButton {{
    background: {p["panel_alt"]};
    color: {p["text"]};
    border: 1px solid {p["button_border"]};
    border-radius: 8px;
    padding: 7px 14px;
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
    border-radius: 8px;
    padding: 5px 10px;
    min-height: 22px;
}}
QComboBox:hover {{ border-color: {p["accent"]}; }}
QComboBox:focus {{ border-color: {p["accent"]}; }}
QComboBox:disabled {{ background: {p["disabled"]}; color: {p["muted"]}; }}
QComboBox QAbstractItemView {{
    background: {p["menu"]};
    color: {p["text"]};
    border: 1px solid {p["border"]};
    border-radius: 6px;
    outline: none;
    padding: 2px;
    selection-background-color: {p["accent"]};
    selection-color: {p["menu_text"]};
}}

QSpinBox {{
    background: {p["panel_alt"]};
    color: {p["text"]};
    border: 1px solid {p["border"]};
    border-radius: 8px;
    padding: 3px 6px;
    min-height: 22px;
}}
QSpinBox:focus {{ border-color: {p["accent"]}; }}

QCheckBox {{
    spacing: 8px;
    padding: 3px 0;
    color: {p["text"]};
    background: transparent;
    font-weight: 400;
}}
QCheckBox::indicator {{
    width: 38px;
    height: 20px;
    border-radius: 10px;
    background: {p["track"]};
    border: 1px solid {p["border"]};
}}
QCheckBox::indicator:hover {{ border-color: {p["accent"]}; }}
QCheckBox::indicator:checked {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {p["accent"]}, stop:1 {p["accent2"]});
    border: 1px solid {p["button_border"]};
}}

QSlider {{ min-height: 20px; }}
QSlider::groove:horizontal {{
    height: 5px;
    background: {p["track"]};
    border-radius: 3px;
    margin: 0 3px;
}}
QSlider::sub-page:horizontal {{
    background: {p["accent"]};
    border-radius: 3px;
}}
QSlider::handle:horizontal {{
    background: {p["handle"]};
    width: 13px;
    height: 13px;
    margin: -5px 0;
    border-radius: 8px;
    border: 2px solid {p["button_border"]};
}}
QSlider::handle:horizontal:hover {{ border-color: {p["accent"]}; }}

QTabWidget::pane {{
    border: 1px solid {p["border"]};
    border-radius: 8px;
    background: {p["panel"]};
    top: -1px;
}}
QTabBar::tab {{
    background: transparent;
    color: {p["muted"]};
    padding: 7px 13px;
    border: none;
    border-bottom: 2px solid transparent;
    font-weight: 600;
}}
QTabBar::tab:hover {{ color: {p["text"]}; }}
QTabBar::tab:selected {{
    color: {p["text"]};
    border-bottom: 2px solid {p["accent"]};
}}

QLabel#imageDrop {{
    background: {p["panel_alt"]};
    border: 2px dashed {p["border"]};
    border-radius: 8px;
    color: {p["muted"]};
}}
QLabel#statusLabel {{ color: {p["muted"]}; font-size: 9pt; background: transparent; }}
QLabel#linkLabel {{ color: {p["accent"]}; text-decoration: underline; background: transparent; }}
QLabel#hintLabel {{ color: {p["muted"]}; font-size: 8.5pt; background: transparent; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{
    background: transparent;
    width: 10px;
    margin: 2px;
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
    "Windows 10 Dark": {
        "window": "#202020",
        "panel": "#272727",
        "panel_alt": "#2d2d2d",
        "panel_hover": "#3a3a3a",
        "border": "#3f3f3f",
        "menu": "#2b2b2b",
        "menu_text": "#ffffff",
        "text": "#ffffff",
        "muted": "#b0b0b0",
        "accent": "#4cc2ff",
        "accent2": "#4cc2ff",
        "accent_text": "#ffffff",
        "button": "#0078d4",
        "button_hover": "#1a86df",
        "button_pressed": "#005a9e",
        "button_text": "#ffffff",
        "button_border": "#4a4a4a",
        "track": "#4a4a4a",
        "handle": "#ffffff",
        "disabled": "#2c2c2c",
        "danger": "#c42b1c",
        "danger_hover": "#d83b2c",
        "extra": """
/* File Explorer dark look: compact 4 px corners, square checkboxes,
   flat panels, Windows blue selection. */
QMainWindow, QDialog { background: #202020; }
QGroupBox {
    background: #272727;
    border: 1px solid #383838;
    border-radius: 4px;
    margin-top: 14px;
    padding-top: 18px;
}
QGroupBox::title { left: 8px; color: #ffffff; }
QGroupBox#glassCard {
    background: #272727;
    border: 1px solid #383838;
    border-radius: 4px;
    margin-top: 14px;
    padding-top: 18px;
}
QPushButton { border-radius: 4px; padding: 5px 12px; font-weight: 400; }
QPushButton#accent { border-color: #0078d4; }
QPushButton#secondary { background: #2f2f2f; }
QComboBox { border-radius: 4px; padding: 4px 8px; min-height: 20px; }
QSpinBox { border-radius: 4px; min-height: 20px; }
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 2px;
    background: #2d2d2d;
    border: 1px solid #6a6a6a;
}
QCheckBox::indicator:hover { border-color: #4cc2ff; }
QCheckBox::indicator:checked {
    background: #0078d4;
    border: 1px solid #4cc2ff;
}
QSlider::groove:horizontal { height: 4px; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #4cc2ff; border-radius: 2px; }
QSlider::handle:horizontal {
    width: 11px;
    height: 11px;
    margin: -5px 0;
    border-radius: 7px;
    background: #ffffff;
    border: none;
}
QSlider::handle:horizontal:hover { background: #d9f1ff; }
QTabWidget::pane {
    border: 1px solid #383838;
    border-radius: 4px;
    background: #252525;
    top: -1px;
}
QTabBar::tab { padding: 6px 12px; font-weight: 400; color: #c9c9c9; }
QTabBar::tab:hover { background: #2d2d2d; color: #ffffff; }
QTabBar::tab:selected { color: #ffffff; border-bottom: 2px solid #4cc2ff; }
QLabel#imageDrop {
    background: #1b1b1b;
    border: 2px dashed #4a4a4a;
    border-radius: 4px;
    color: #a6a6a6;
}
QLabel#statusLabel { font-style: normal; color: #b3b3b3; }
""",
    },
    "Blur": {
        "window": "#101a2e",
        "extra": """
/* Backdrop and cards are painted by modules.glass; controls stay translucent. */
QMainWindow { background: transparent; }
QWidget#glassRoot { background: transparent; }
QScrollArea#glassScroll, QScrollArea#glassScroll > QWidget > QWidget {
    background: transparent;
}
QGroupBox#glassCard {
    background: transparent;
    border: none;
    margin-top: 0;
    padding-top: 0;
}
QTabWidget::pane { background: rgba(16, 26, 46, 130); }
""",
        "panel": "rgba(255, 255, 255, 20)",
        "panel_alt": "rgba(255, 255, 255, 26)",
        "panel_hover": "rgba(255, 255, 255, 42)",
        "border": "rgba(255, 255, 255, 70)",
        "menu": "#14223d",
        "menu_text": "#ffffff",
        "text": "#f2f7ff",
        "muted": "#b9cbe4",
        "accent": "#69d7ff",
        "accent2": "#9d8cff",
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
        "button_border": "#cbd5e1",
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
