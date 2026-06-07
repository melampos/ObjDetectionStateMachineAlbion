"""Global fail-safe listener for macOS (ESC / Q)."""

import threading
from typing import Optional

from pynput import keyboard


class FailSafe:
    """Thread-safe stop event triggered by ESC or Q."""

    def __init__(self) -> None:
        self._stop_event = threading.Event()
        self._listener: Optional[keyboard.Listener] = None

    @property
    def stop_event(self) -> threading.Event:
        return self._stop_event

    def is_set(self) -> bool:
        return self._stop_event.is_set()

    def _on_press(self, key) -> None:
        try:
            if key == keyboard.Key.esc:
                self._stop_event.set()
            elif hasattr(key, "char") and key.char and key.char.lower() == "q":
                self._stop_event.set()
        except Exception:
            pass

    def start(self) -> None:
        if self._listener is not None:
            return
        self._listener = keyboard.Listener(on_press=self._on_press)
        self._listener.daemon = True
        self._listener.start()

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
