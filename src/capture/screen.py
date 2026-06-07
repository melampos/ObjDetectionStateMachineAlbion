"""Screen capture module for real-time bot loop."""

import time
from typing import Optional, Tuple

import cv2
import mss
import numpy as np

from src.data.capture import RETINA_SCALE_FACTOR


class ScreenCapture:
    """Captures screen frames via mss with dynamic dt tracking."""

    def __init__(self, monitor_index: int = 1) -> None:
        self._monitor_index = monitor_index
        self._sct = mss.mss()
        self._monitor = self._sct.monitors[monitor_index]
        self._last_capture_time: Optional[float] = None
        self.retina_scale = RETINA_SCALE_FACTOR

    def capture(self) -> Tuple[np.ndarray, float]:
        """
        Capture one frame as RGB numpy array.
        Returns (frame_rgb, dt_seconds since previous capture).
        """
        now = time.perf_counter()
        if self._last_capture_time is None:
            dt = 1.0 / 30.0
        else:
            dt = max(now - self._last_capture_time, 1e-6)
        self._last_capture_time = now

        shot = self._sct.grab(self._monitor)
        frame_bgra = np.array(shot)
        frame_bgr = cv2.cvtColor(frame_bgra, cv2.COLOR_BGRA2BGR)
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return frame_rgb, dt

    def close(self) -> None:
        self._sct.close()
