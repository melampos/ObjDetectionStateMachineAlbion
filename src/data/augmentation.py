import os
import random
import cv2
import numpy as np
from typing import List, Tuple, Dict, Any
import albumentations as A

class AugmentationPipeline:
    """
    Automated Data Augmentation pipeline for YOLO dataset.
    Processes images in RGB format and updates bounding box coordinates accordingly.
    """
    def __init__(self):
        # Configure albumentations pipeline
        self.transform = A.Compose([
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.8),
            A.GaussianBlur(blur_limit=(3, 7), p=0.4),
            A.MotionBlur(blur_limit=(3, 7), p=0.4),
            # GaussNoise std_range is used in newer Albumentations versions instead of var_limit
            A.GaussNoise(std_range=(0.01, 0.04), p=0.4),
            # ShiftScaleRotate is a subset of Affine, we use fill instead of value for background pixels
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=10, border_mode=cv2.BORDER_CONSTANT, fill=(128, 128, 128), p=0.5),
        ], bbox_params=A.BboxParams(
            format='yolo',
            label_fields=['class_labels'],
            min_area=100.0,      # Drop bboxes smaller than 100 pixels squared
            min_visibility=0.2   # Drop bboxes if less than 20% of their area remains visible
        ))

    def load_image_rgb(self, image_path: str) -> np.ndarray:
        """Loads an image from disk and converts it to RGB."""
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Image not found at {image_path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def save_image_rgb(self, image_path: str, img_rgb: np.ndarray) -> None:
        """Saves an RGB image to disk by converting it to BGR for OpenCV."""
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(image_path, img_bgr)

    def load_yolo_labels(self, label_path: str) -> Tuple[List[List[float]], List[int]]:
        """
        Reads YOLO format label file.
        Each line is: class_id x_center y_center width height
        """
        bboxes = []
        class_labels = []
        if not os.path.exists(label_path):
            return bboxes, class_labels

        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 5:
                    # Convert via float first to safely handle '0.0' or '1.0' formats
                    class_id = int(float(parts[0]))
                    coords = [float(x) for x in parts[1:]]
                    # Check for valid coordinate range
                    if all(0.0 <= c <= 1.0 for c in coords):
                        bboxes.append(coords)
                        class_labels.append(class_id)
        return bboxes, class_labels

    def save_yolo_labels(self, label_path: str, bboxes: List[Tuple[float, float, float, float]], class_labels: List[int]) -> None:
        """Writes YOLO format label file."""
        with open(label_path, 'w') as f:
            for bbox, class_id in zip(bboxes, class_labels):
                # Always write class ID as an integer string
                f.write(f"{int(float(class_id))} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n")

    def augment(self, img_rgb: np.ndarray, bboxes: List[List[float]], class_labels: List[int]) -> Dict[str, Any]:
        """Applies the augmentation transformations to the image and labels."""
        return self.transform(image=img_rgb, bboxes=bboxes, class_labels=class_labels)

    def process_dataset(self, input_dir: str, output_dir: str, augmentations_per_image: int = 5) -> None:
        """
        Walks through the input directory, finds all images and matching labels,
        and generates augmented copies in the output directory.
        """
        os.makedirs(output_dir, exist_ok=True)
        
        valid_extensions = ('.jpg', '.jpeg', '.png')
        files = os.listdir(input_dir)
        image_files = [f for f in files if f.lower().endswith(valid_extensions)]

        print(f"Found {len(image_files)} source images in '{input_dir}'")

        for img_name in image_files:
            base_name, ext = os.path.splitext(img_name)
            img_path = os.path.join(input_dir, img_name)
            label_path = os.path.join(input_dir, base_name + '.txt')

            try:
                img_rgb = self.load_image_rgb(img_path)
                bboxes, class_labels = self.load_yolo_labels(label_path)
            except Exception as e:
                print(f"Skipping {img_name} due to load error: {e}")
                continue

            # Copy original to output directory (optional, but lets keep outputs self-contained)
            self.save_image_rgb(os.path.join(output_dir, f"{base_name}_orig{ext}"), img_rgb)
            self.save_yolo_labels(os.path.join(output_dir, f"{base_name}_orig.txt"), bboxes, class_labels)

            # Generate augmented versions
            for i in range(augmentations_per_image):
                augmented = self.augment(img_rgb, bboxes, class_labels)
                aug_img = augmented['image']
                aug_bboxes = augmented['bboxes']
                aug_class_labels = augmented['class_labels']

                aug_img_name = f"{base_name}_aug_{i}{ext}"
                aug_label_name = f"{base_name}_aug_{i}.txt"

                self.save_image_rgb(os.path.join(output_dir, aug_img_name), aug_img)
                self.save_yolo_labels(os.path.join(output_dir, aug_label_name), aug_bboxes, aug_class_labels)

        print(f"Augmentation completed! Output stored in '{output_dir}'")


def generate_synthetic_placeholder(
    output_dir: str,
    filename: str = "synthetic_fishing_spot.jpg",
    width: int = 640,
    height: int = 480
) -> None:
    """
    Generates a synthetic fishing frame (RGB) and matching YOLO label for smoke testing.
    Classes:
      0: boya_flotando (Floating buoy - Red circle)
      1: barra_minijuego (Minigame bar - Yellow rectangle)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Generate image (water color: deep teal/blue)
    # Start in RGB (10, 80, 110)
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :] = [10, 80, 110]

    # Draw some "water ripples" (darker blue lines)
    for _ in range(10):
        y = random.randint(0, height - 1)
        x = random.randint(0, width - 150)
        cv2.line(image, (x, y), (x + random.randint(50, 150), y), (8, 65, 90), 2)

    bboxes = []
    class_labels = []

    # 2. Add floating buoy (class 0, Red circle)
    buoy_center_x = random.randint(200, 440)
    buoy_center_y = random.randint(150, 300)
    buoy_r = random.randint(15, 25)
    # Red in RGB: (230, 40, 40)
    cv2.circle(image, (buoy_center_x, buoy_center_y), buoy_r, (230, 40, 40), -1)
    
    # Calculate YOLO bounding box coordinates (normalized)
    bx_center = buoy_center_x / width
    by_center = buoy_center_y / height
    b_width = (buoy_r * 2) / width
    b_height = (buoy_r * 2) / height
    bboxes.append([bx_center, by_center, b_width, b_height])
    class_labels.append(0)

    # 3. Add minigame bar (class 1, Yellow rectangle)
    # Position: near the bottom center of the screen
    bar_width = random.randint(200, 300)
    bar_height = random.randint(20, 35)
    bar_x1 = (width - bar_width) // 2
    bar_y1 = height - 80
    bar_x2 = bar_x1 + bar_width
    bar_y2 = bar_y1 + bar_height

    # Draw yellow bar in RGB: (240, 210, 30)
    cv2.rectangle(image, (bar_x1, bar_y1), (bar_x2, bar_y2), (240, 210, 30), -1)
    
    # Calculate YOLO coordinates
    bar_xc = (bar_x1 + bar_width / 2) / width
    bar_yc = (bar_y1 + bar_height / 2) / height
    bar_w = bar_width / width
    bar_h = bar_height / height
    bboxes.append([bar_xc, bar_yc, bar_w, bar_h])
    class_labels.append(1)

    # Save synthetic image (convert to BGR for imwrite)
    img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    img_path = os.path.join(output_dir, filename)
    cv2.imwrite(img_path, img_bgr)

    # Save YOLO labels
    base_name, _ = os.path.splitext(filename)
    label_path = os.path.join(output_dir, base_name + ".txt")
    with open(label_path, 'w') as f:
        for bbox, class_id in zip(bboxes, class_labels):
            f.write(f"{class_id} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n")

    print(f"Generated synthetic image and label at {img_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Albion Advanced AI Dataset Augmentation Pipeline")
    parser.add_argument("--input_dir", type=str, default="data/raw", help="Path to raw dataset")
    parser.add_argument("--output_dir", type=str, default="data/augmented", help="Path to output augmented dataset")
    parser.add_argument("--count", type=str, default="5", help="Number of augmented copies per image")
    parser.add_argument("--generate_test", action="store_true", help="Generate synthetic test image first")
    
    args = parser.parse_args()

    if args.generate_test or not os.path.exists(args.input_dir) or len(os.listdir(args.input_dir)) == 0:
        print("Generating synthetic dataset in raw folder for verification...")
        generate_synthetic_placeholder(args.input_dir, "synthetic_fishing_spot_1.jpg")
        generate_synthetic_placeholder(args.input_dir, "synthetic_fishing_spot_2.jpg")

    pipeline = AugmentationPipeline()
    pipeline.process_dataset(args.input_dir, args.output_dir, int(args.count))
