"""Main runtime loop: capture -> infer -> FSM -> actuate."""

import argparse
import time
from typing import Optional

import cv2
import numpy as np

from src.capture.screen import ScreenCapture
from src.fsm.states import BotState, FishingFSM
from src.inference.detector import ObjectDetector
from src.model.paths import coreml_path
from src.peripheral.mouse import MouseController
from src.safety.failsafe import FailSafe


def run_bot(
    model_path: Optional[str] = None,
    max_iterations: Optional[int] = None,
    dry_run: bool = False,
    synthetic_image: Optional[str] = None,
) -> int:
    """
    Run the fishing bot loop until fail-safe or max_iterations.
    Returns number of iterations completed.
    """
    failsafe = FailSafe()
    failsafe.start()

    detector = ObjectDetector(model_path=model_path or str(coreml_path()))
    if dry_run:
        from unittest.mock import MagicMock

        mouse = MagicMock(spec=MouseController)
    else:
        mouse = MouseController()
    fsm = FishingFSM(detector=detector, mouse=mouse)

    screen = None
    iterations = 0

    try:
        if synthetic_image:
            frame_rgb = cv2.cvtColor(cv2.imread(synthetic_image), cv2.COLOR_BGR2RGB)
            if frame_rgb is None:
                raise FileNotFoundError(f"Cannot load synthetic image: {synthetic_image}")
            dt = 1.0 / 30.0
            while not failsafe.is_set():
                detections = detector.predict(frame_rgb)
                fsm.step(detections, frame_rgb.shape, dt)
                iterations += 1
                if max_iterations and iterations >= max_iterations:
                    break
                time.sleep(dt)
        else:
            screen = ScreenCapture()
            while not failsafe.is_set():
                frame_rgb, dt = screen.capture()
                detections = detector.predict(frame_rgb)
                fsm.step(detections, frame_rgb.shape, dt)
                iterations += 1
                if max_iterations and iterations >= max_iterations:
                    break
    finally:
        failsafe.stop()
        if screen is not None:
            screen.close()

    return iterations


def main() -> None:
    parser = argparse.ArgumentParser(description="Albion fishing bot main loop")
    parser.add_argument("--model", type=str, default=str(coreml_path()), help="Path to CoreML/ONNX/PT model")
    parser.add_argument("--max-iterations", type=int, default=None, help="Stop after N loop iterations")
    parser.add_argument("--dry-run", action="store_true", help="Run inference + FSM without mouse actions")
    parser.add_argument(
        "--synthetic-image",
        type=str,
        default=None,
        help="Use a static image instead of live screen capture (smoke test)",
    )

    args = parser.parse_args()
    print("Fail-safe active: press ESC or Q to stop.")
    count = run_bot(
        model_path=args.model,
        max_iterations=args.max_iterations,
        dry_run=args.dry_run,
        synthetic_image=args.synthetic_image,
    )
    print(f"Bot loop finished after {count} iteration(s).")


if __name__ == "__main__":
    main()
