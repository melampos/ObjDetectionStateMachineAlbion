import os
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from src.data.capture import (
    RETINA_SCALE_FACTOR,
    capture_frame_rgb,
    run_capture,
    save_frame_rgb,
)
from src.fsm.states import BotState, FishingFSM
from src.inference.detector import Detection, ObjectDetector
from src.main import run_bot
from src.model.paths import coreml_path, pt_path
from src.peripheral.mouse import MouseController
from src.safety.failsafe import FailSafe


class TestCapture(unittest.TestCase):
    def test_save_and_load_rgb(self):
        with tempfile.TemporaryDirectory() as tmp:
            frame = np.zeros((100, 100, 3), dtype=np.uint8)
            frame[:, :] = [10, 80, 110]
            path = os.path.join(tmp, "test.jpg")
            save_frame_rgb(path, frame)
            loaded = cv2.imread(path)
            self.assertIsNotNone(loaded)
            loaded_rgb = cv2.cvtColor(loaded, cv2.COLOR_BGR2RGB)
            np.testing.assert_allclose(frame, loaded_rgb, atol=2)

    def test_retina_scale_constant(self):
        self.assertEqual(RETINA_SCALE_FACTOR, 2.0)

    @patch("src.data.capture.mss.mss")
    def test_run_capture_max_frames(self, mock_mss_cls):
        mock_sct = MagicMock()
        mock_mss_cls.return_value.__enter__.return_value = mock_sct
        mock_mss_cls.return_value = mock_sct
        mock_sct.monitors = [{}, {"top": 0, "left": 0, "width": 10, "height": 10}]
        mock_sct.grab.return_value = MagicMock()

        fake_bgra = np.zeros((10, 10, 4), dtype=np.uint8)
        with patch("src.data.capture.capture_frame_rgb", return_value=fake_bgra[:, :, :3]):
            with patch("src.data.capture.CaptureFailSafe") as mock_fs:
                mock_fs.return_value.stopped = False
                mock_fs.return_value.start = MagicMock()
                mock_fs.return_value.stop = MagicMock()

                with tempfile.TemporaryDirectory() as tmp:
                    saved = run_capture(tmp, fps=100.0, max_frames=3)
                    self.assertEqual(saved, 3)


class TestFSM(unittest.TestCase):
    def setUp(self):
        self.detector = ObjectDetector.__new__(ObjectDetector)
        self.mouse = MagicMock(spec=MouseController)
        self.fsm = FishingFSM(detector=self.detector, mouse=self.mouse)

    def test_bootstrap_to_idle(self):
        self.fsm.state = BotState.BOOTSTRAP
        self.detector.find_by_class = MagicMock(return_value=None)
        state = self.fsm.step([], (720, 1280, 3), 0.033)
        self.assertEqual(state, BotState.IDLE)

    def test_bootstrap_to_pescando(self):
        self.fsm.state = BotState.BOOTSTRAP
        self.detector.find_by_class = MagicMock(return_value=Detection(0, "boya_flotando", 0.9, 100, 100, 20, 20))
        state = self.fsm.step([], (720, 1280, 3), 0.033)
        self.assertEqual(state, BotState.PESCANDO)

    def test_pescando_to_minijuego(self):
        self.fsm.state = BotState.PESCANDO
        self.detector.find_by_class = MagicMock(return_value=Detection(0, "boya_hundida", 0.9, 200, 200, 20, 20))
        state = self.fsm.step([], (720, 1280, 3), 0.033)
        self.assertEqual(state, BotState.MINIJUEGO)
        self.mouse.click.assert_called_once()

    def test_minijuego_bar_timeout(self):
        self.fsm.state = BotState.MINIJUEGO
        self.detector.find_by_class = MagicMock(return_value=None)
        self.fsm._bar_missing_since = time.monotonic() - 2.0
        state = self.fsm.step([], (720, 1280, 3), 0.033)
        self.assertEqual(state, BotState.IDLE)


class TestIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model_path = str(coreml_path())
        if not os.path.isdir(cls.model_path):
            raise unittest.SkipTest("CoreML model not exported yet")

    def test_detector_inference(self):
        detector = ObjectDetector(model_path=self.model_path)
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        cv2.circle(dummy, (320, 240), 20, (230, 40, 40), -1)
        detections = detector.predict(dummy)
        self.assertIsInstance(detections, list)

    def test_dry_run_synthetic_loop(self):
        image_path = "data/raw/synthetic_fishing_spot_1.jpg"
        if not os.path.exists(image_path):
            self.skipTest("Synthetic image missing")
        iterations = run_bot(
            model_path=self.model_path,
            max_iterations=5,
            dry_run=True,
            synthetic_image=image_path,
        )
        self.assertEqual(iterations, 5)

    def test_failsafe_event(self):
        fs = FailSafe()
        fs.start()
        fs.stop_event.set()
        self.assertTrue(fs.is_set())


class TestTrainingScript(unittest.TestCase):
    def test_generate_dataset_yaml(self):
        from pathlib import Path

        from src.model.train import DEFAULT_CLASSES, write_dataset_yaml

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            yaml_path = write_dataset_yaml(root / "dataset.yaml", root, DEFAULT_CLASSES)
            content = yaml_path.read_text(encoding="utf-8")
            self.assertIn("boya_flotando", content)
            self.assertIn("spot_pesca", content)


if __name__ == "__main__":
    unittest.main()
