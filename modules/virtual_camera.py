"""Built-in virtual camera output (Unity Capture first, OBS fallback).

No app needs to be running: camera is registered once in Windows and this
module pushes frames directly through DirectShow via pyvirtualcam.
"""

from __future__ import annotations

import cv2
import numpy as np

try:
    import pyvirtualcam
except Exception:  # optional dependency
    pyvirtualcam = None

# Order matters: Unity Capture is the standalone driver (no OBS app needed).
# OBS backend is kept as a fallback in case its virtual camera driver is
# already installed on the machine.
BACKENDS = ("unitycapture", "obs")


class VirtualCamera:
    def __init__(self):
        self.camera = None
        self.error = ""
        self.backend = ""
        self.device = ""

    @property
    def active(self) -> bool:
        return self.camera is not None

    @staticmethod
    def driver_available() -> bool:
        return pyvirtualcam is not None

    def start(self, width: int, height: int, fps: float = 30.0) -> bool:
        if self.camera is not None:
            return True
        if pyvirtualcam is None:
            self.error = "pyvirtualcam is not installed"
            return False
        errors = []
        for backend in BACKENDS:
            try:
                cam = pyvirtualcam.Camera(
                    width=int(width),
                    height=int(height),
                    fps=float(fps),
                    fmt=pyvirtualcam.PixelFormat.BGR,
                    backend=backend,
                )
                self.camera = cam
                self.backend = backend
                self.device = str(getattr(cam, "device", backend))
                self.error = ""
                return True
            except Exception as exc:
                errors.append(f"{backend}: {exc}")
        self.error = " | ".join(errors)
        self.camera = None
        return False

    def send(self, frame: np.ndarray) -> bool:
        if self.camera is None:
            return False
        try:
            if frame.shape[1] != self.camera.width or frame.shape[0] != self.camera.height:
                frame = cv2.resize(
                    frame, (self.camera.width, self.camera.height),
                    interpolation=cv2.INTER_AREA,
                )
            self.camera.send(np.ascontiguousarray(frame))
            return True
        except Exception as exc:
            self.error = str(exc)
            self.close()
            return False

    def close(self) -> None:
        if self.camera is None:
            return
        try:
            self.camera.close()
        except Exception as exc:
            self.error = str(exc)
        self.camera = None
        self.device = ""
        self.backend = ""
