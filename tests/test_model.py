import os
import unittest

import numpy as np
from ultralytics import YOLO

from src.model.export import export_model
from src.model.paths import coreml_path, onnx_path, pt_path


class TestModelOptimization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model_name = str(pt_path())
        cls.mlpackage_name = str(coreml_path())
        cls.onnx_name = str(onnx_path())

    def test_a_export_execution(self):
        export_model(self.model_name, imgsz=640)

        self.assertTrue(os.path.exists(self.mlpackage_name), "CoreML (.mlpackage) export not found")
        self.assertTrue(os.path.isdir(self.mlpackage_name), "CoreML output should be a directory (.mlpackage)")
        self.assertTrue(os.path.exists(self.onnx_name), "ONNX (.onnx) export not found")
        self.assertTrue(os.path.isfile(self.onnx_name), "ONNX output should be a file")

    def test_b_coreml_inference(self):
        self.assertTrue(os.path.exists(self.mlpackage_name))
        model = YOLO(self.mlpackage_name)

        dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
        results = model(dummy_img, verbose=False)
        self.assertEqual(len(results), 1, "Should return one prediction result")
        self.assertIsNotNone(results[0].boxes, "Bounding boxes object should not be None")

    def test_c_onnx_inference(self):
        self.assertTrue(os.path.exists(self.onnx_name))
        model = YOLO(self.onnx_name)

        dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
        results = model(dummy_img, verbose=False)
        self.assertEqual(len(results), 1)
        self.assertIsNotNone(results[0].boxes)


if __name__ == "__main__":
    unittest.main()
