"""Finite State Machine for the Albion fishing bot."""

import math
import time
from enum import Enum, auto
from typing import List, Optional, Tuple

from src.control.pid import DiscretePID
from src.inference.detector import Detection, ObjectDetector
from src.peripheral.mouse import MouseController


class BotState(Enum):
    BOOTSTRAP = auto()
    IDLE = auto()
    PESCANDO = auto()
    MINIJUEGO = auto()


class FishingFSM:
    """
    State machine coordinating detection-driven fishing actions.

    Transitions (project_scope.md):
    - BOOTSTRAP -> PESCANDO if boya_flotando detected, else IDLE
    - IDLE -> PESCANDO after Bezier move + cast click toward spot_pesca
    - PESCANDO -> MINIJUEGO on boya_hundida
    - MINIJUEGO -> IDLE if barra_minijuego absent for > 1.5s
    """

    BAR_MISSING_TIMEOUT_S = 1.5

    def __init__(
        self,
        detector: ObjectDetector,
        mouse: MouseController,
        pid: Optional[DiscretePID] = None,
        screen_center: Optional[Tuple[float, float]] = None,
    ) -> None:
        self.detector = detector
        self.mouse = mouse
        self.pid = pid or DiscretePID(Kp=0.8, Ki=0.05, Kd=0.15)
        self.screen_center = screen_center
        self.state = BotState.BOOTSTRAP
        self._bar_missing_since: Optional[float] = None
        self._last_action: str = "init"

    @property
    def last_action(self) -> str:
        return self._last_action

    def _center(self, frame_shape: Tuple[int, ...]) -> Tuple[float, float]:
        if self.screen_center is not None:
            return self.screen_center
        h, w = frame_shape[:2]
        return w / 2.0, h / 2.0

    @staticmethod
    def _distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def step(self, detections: List[Detection], frame_shape: Tuple[int, ...], dt: float) -> BotState:
        if self.state == BotState.BOOTSTRAP:
            return self._step_bootstrap(detections)
        if self.state == BotState.IDLE:
            return self._step_idle(detections, frame_shape)
        if self.state == BotState.PESCANDO:
            return self._step_pescando(detections)
        if self.state == BotState.MINIJUEGO:
            return self._step_minijuego(detections, dt)
        return self.state

    def _step_bootstrap(self, detections: List[Detection]) -> BotState:
        if self.detector.find_by_class(detections, "boya_flotando"):
            self.state = BotState.PESCANDO
            self._last_action = "bootstrap->pescando (boya_flotando)"
        else:
            self.state = BotState.IDLE
            self._last_action = "bootstrap->idle"
        return self.state

    def _step_idle(self, detections: List[Detection], frame_shape: Tuple[int, ...]) -> BotState:
        spot = self.detector.find_by_class(detections, "spot_pesca")
        if spot is None:
            self._last_action = "idle: no spot_pesca"
            return self.state

        center = self._center(frame_shape)
        dist = self._distance(center, spot.center)
        cast_ms = max(50.0, min(600.0, dist * 0.5))
        self.mouse.click_at(spot.x_center, spot.y_center, duration_ms=cast_ms)
        self.state = BotState.PESCANDO
        self._last_action = f"idle->pescando cast {cast_ms:.0f}ms"
        return self.state

    def _step_pescando(self, detections: List[Detection]) -> BotState:
        sunk = self.detector.find_by_class(detections, "boya_hundida")
        if sunk is None:
            self._last_action = "pescando: waiting boya_hundida"
            return self.state

        self.mouse.click(duration_ms=80.0)
        self.state = BotState.MINIJUEGO
        self.pid.reset()
        self._bar_missing_since = None
        self._last_action = "pescando->minijuego"
        return self.state

    def _step_minijuego(self, detections: List[Detection], dt: float) -> BotState:
        bar = self.detector.find_by_class(detections, "barra_minijuego")
        tension = self.detector.find_by_class(detections, "boya_tension")

        if bar is None:
            now = time.monotonic()
            if self._bar_missing_since is None:
                self._bar_missing_since = now
            elif now - self._bar_missing_since >= self.BAR_MISSING_TIMEOUT_S:
                self.state = BotState.IDLE
                self._last_action = "minijuego->idle (bar timeout)"
                return self.state
            self._last_action = "minijuego: bar missing"
            return self.state

        self._bar_missing_since = None

        if tension is None:
            self._last_action = "minijuego: no boya_tension"
            return self.state

        bar_width = max(bar.width, 1.0)
        bar_left = bar.x_center - bar_width / 2.0
        tension_pct = ((tension.x_center - bar_left) / bar_width) * 100.0
        click_ms = self.pid.update(tension_pct, dt)
        self.mouse.click(duration_ms=click_ms)
        self._last_action = f"minijuego pid click {click_ms:.0f}ms tension={tension_pct:.1f}%"
        return self.state
