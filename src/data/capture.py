import argparse
import os
import sys
import time
from datetime import datetime
from typing import Optional, Tuple

import cv2
import mss
import numpy as np
from pynput import keyboard

# Retina displays report logical pixels; mouse automation needs x2 scaling on macOS.
RETINA_SCALE_FACTOR = 2.0


class CaptureFailSafe:
    """Global stop flag triggered by ESC or Q."""

    def __init__(self) -> None:
        self._stop = False
        self._listener: Optional[keyboard.Listener] = None

    @property
    def stopped(self) -> bool:
        return self._stop

    def _on_press(self, key) -> None:
        try:
            if key == keyboard.Key.esc:
                self._stop = True
            elif hasattr(key, "char") and key.char and key.char.lower() == "q":
                self._stop = True
        except Exception:
            pass

    def start(self) -> None:
        self._listener = keyboard.Listener(on_press=self._on_press)
        self._listener.daemon = True
        self._listener.start()

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None


def _resolve_region(monitor_index: int, region: str) -> dict:
    with mss.mss() as sct:
        if region == "full":
            return sct.monitors[monitor_index]
        return sct.monitors[monitor_index]


def capture_frame_rgb(sct: mss.mss, monitor: dict) -> np.ndarray:
    """Capture a screen region and return an RGB numpy array."""
    shot = sct.grab(monitor)
    frame_bgra = np.array(shot)
    frame_bgr = cv2.cvtColor(frame_bgra, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def save_frame_rgb(path: str, frame_rgb: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cv2.imwrite(path, cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))


def run_capture(
    output_dir: str,
    fps: float = 1.0,
    monitor_index: int = 1,
    region: str = "full",
    max_frames: Optional[int] = None,
) -> int:
    """
    Capture screen frames at the given FPS until stopped or max_frames reached.
    Returns the number of frames saved.
    """
    if fps <= 0:
        raise ValueError("fps must be greater than 0")

    failsafe = CaptureFailSafe()
    failsafe.start()

    interval = 1.0 / fps
    saved = 0
    monitor = _resolve_region(monitor_index, region)

    print(f"Capturing at {fps} FPS -> {output_dir}")
    print(f"Retina scale factor for mouse mapping: {RETINA_SCALE_FACTOR}x")
    print("Press ESC or Q to stop.")

    try:
        with mss.mss() as sct:
            while not failsafe.stopped:
                loop_start = time.perf_counter()
                frame_rgb = capture_frame_rgb(sct, monitor)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                out_path = os.path.join(output_dir, f"frame_{timestamp}.jpg")
                save_frame_rgb(out_path, frame_rgb)
                saved += 1
                print(f"Saved {out_path}")

                if max_frames is not None and saved >= max_frames:
                    break

                elapsed = time.perf_counter() - loop_start
                sleep_time = interval - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)
    finally:
        failsafe.stop()

    print(f"Capture finished. Saved {saved} frame(s).")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture game frames for YOLO dataset (1 FPS default)")
    parser.add_argument("--output", type=str, default="data/raw", help="Output directory for captured frames")
    parser.add_argument("--fps", type=float, default=1.0, help="Capture rate in frames per second")
    parser.add_argument("--monitor", type=int, default=1, help="mss monitor index (1 = primary display)")
    parser.add_argument("--region", type=str, default="full", choices=["full"], help="Capture region preset")
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after N frames (optional)")

    args = parser.parse_args()
    try:
        run_capture(
            output_dir=args.output,
            fps=args.fps,
            monitor_index=args.monitor,
            region=args.region,
            max_frames=args.max_frames,
        )
    except KeyboardInterrupt:
        print("\nInterrupted.")
        sys.exit(0)


if __name__ == "__main__":
    main()
