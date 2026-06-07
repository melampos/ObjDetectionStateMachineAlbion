"""Object detection wrapper for CoreML / ONNX YOLO models."""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from ultralytics import YOLO

from src.model.paths import coreml_path


# Albion fishing classes for the custom-trained model.
GAME_CLASSES = (
    "boya_flotando",
    "spot_pesca",
    "boya_hundida",
    "barra_minijuego",
    "boya_tension",
)


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    x_center: float
    y_center: float
    width: float
    height: float

    @property
    def center(self) -> Tuple[float, float]:
        return self.x_center, self.y_center


class ObjectDetector:
    """YOLO inference wrapper with optional class filtering."""

    def __init__(self, model_path: Optional[str] = None, conf: float = 0.25) -> None:
        path = model_path or str(coreml_path())
        self._model = YOLO(path)
        self._conf = conf
        self._names = self._model.names

    @property
    def class_names(self) -> dict:
        return self._names

    def predict(self, frame_rgb: np.ndarray) -> List[Detection]:
        results = self._model(frame_rgb, verbose=False, conf=self._conf)
        if not results:
            return []

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []

        h, w = frame_rgb.shape[:2]
        detections: List[Detection] = []
        for box in result.boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = xyxy
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            cx = (x1 + x2) / 2.0 / w
            cy = (y1 + y2) / 2.0 / h
            bw = (x2 - x1) / w
            bh = (y2 - y1) / h
            name = self._names.get(cls_id, str(cls_id))
            detections.append(
                Detection(
                    class_id=cls_id,
                    class_name=name,
                    confidence=conf,
                    x_center=cx * w,
                    y_center=cy * h,
                    width=bw * w,
                    height=bh * h,
                )
            )
        return detections

    def find_by_class(self, detections: List[Detection], class_name: str) -> Optional[Detection]:
        matches = [d for d in detections if d.class_name == class_name]
        if not matches:
            return None
        return max(matches, key=lambda d: d.confidence)

    def find_any(self, detections: List[Detection], class_names: Tuple[str, ...]) -> Optional[Detection]:
        for name in class_names:
            found = self.find_by_class(detections, name)
            if found is not None:
                return found
        return None
