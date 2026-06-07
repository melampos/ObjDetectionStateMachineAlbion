import unittest
import os
import shutil
import numpy as np
from src.data.augmentation import AugmentationPipeline, generate_synthetic_placeholder

class TestAugmentationPipeline(unittest.TestCase):
    def setUp(self):
        self.test_dir = "tests/test_data_temp"
        self.raw_dir = os.path.join(self.test_dir, "raw")
        self.aug_dir = os.path.join(self.test_dir, "augmented")
        os.makedirs(self.raw_dir, exist_ok=True)
        self.pipeline = AugmentationPipeline()

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    def test_synthetic_generation(self):
        filename = "test_synthetic.jpg"
        generate_synthetic_placeholder(self.raw_dir, filename, width=640, height=480)
        
        img_path = os.path.join(self.raw_dir, filename)
        label_path = os.path.join(self.raw_dir, "test_synthetic.txt")

        self.assertTrue(os.path.exists(img_path))
        self.assertTrue(os.path.exists(label_path))

        # Check YOLO label format
        bboxes, classes = self.pipeline.load_yolo_labels(label_path)
        self.assertEqual(len(classes), 2)  # Should have buoy (0) and minigame bar (1)
        self.assertEqual(classes[0], 0)
        self.assertEqual(classes[1], 1)

        for bbox in bboxes:
            self.assertEqual(len(bbox), 4)
            for coord in bbox:
                self.assertTrue(0.0 <= coord <= 1.0)

    def test_augmentation_process(self):
        # Generate some synthetic files
        generate_synthetic_placeholder(self.raw_dir, "spot_1.jpg", width=640, height=480)
        generate_synthetic_placeholder(self.raw_dir, "spot_2.jpg", width=640, height=480)

        # Run process
        self.pipeline.process_dataset(self.raw_dir, self.aug_dir, augmentations_per_image=3)

        # We generated 2 source images.
        # For each source image, it saves the original copy plus 3 augmented copies.
        # Total files in aug_dir should be: 2 images * 4 copies = 8 images + 8 label files = 16 files.
        files = os.listdir(self.aug_dir)
        jpg_files = [f for f in files if f.endswith('.jpg')]
        txt_files = [f for f in files if f.endswith('.txt')]

        self.assertEqual(len(jpg_files), 8)
        self.assertEqual(len(txt_files), 8)

        # Let's check that the output files exist and are not empty
        for txt_file in txt_files:
            txt_path = os.path.join(self.aug_dir, txt_file)
            self.assertTrue(os.path.exists(txt_path))
            
            # Ensure label files can be loaded
            bboxes, class_labels = self.pipeline.load_yolo_labels(txt_path)
            for bbox in bboxes:
                self.assertEqual(len(bbox), 4)
                for coord in bbox:
                    self.assertTrue(0.0 <= coord <= 1.0)

if __name__ == "__main__":
    unittest.main()
