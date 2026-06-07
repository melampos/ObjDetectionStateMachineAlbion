"""Mouse automation with Bezier paths and Retina scaling."""

import time
from typing import List, Optional, Tuple

import pyautogui

from src.control.bezier import BezierGenerator
from src.data.capture import RETINA_SCALE_FACTOR

pyautogui.FAILSAFE = True


class MouseController:
    """Humanized mouse movement and click injection."""

    def __init__(self, retina_scale: float = RETINA_SCALE_FACTOR) -> None:
        self.retina_scale = retina_scale
        self._bezier = BezierGenerator()

    def _to_logical(self, x: float, y: float) -> Tuple[int, int]:
        return int(x / self.retina_scale), int(y / self.retina_scale)

    def get_position(self) -> Tuple[float, float]:
        pos = pyautogui.position()
        return float(pos.x * self.retina_scale), float(pos.y * self.retina_scale)

    def move_along_path(self, path: List[Tuple[float, float]], step_delay: float = 0.005) -> None:
        for x, y in path:
            lx, ly = self._to_logical(x, y)
            pyautogui.moveTo(lx, ly, duration=0)
            if step_delay > 0:
                time.sleep(step_delay)

    def move_bezier(self, end: Tuple[float, float], steps: int = 50) -> None:
        start = self.get_position()
        path = self._bezier.generate_path(start, end, steps=steps)
        self.move_along_path(path)

    def click(self, duration_ms: float = 100.0) -> None:
        pyautogui.mouseDown()
        time.sleep(max(duration_ms, 50.0) / 1000.0)
        pyautogui.mouseUp()

    def click_at(self, x: float, y: float, duration_ms: float = 100.0, bezier_steps: int = 50) -> None:
        self.move_bezier((x, y), steps=bezier_steps)
        self.click(duration_ms)
