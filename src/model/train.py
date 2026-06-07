"""
Train a custom YOLOv8 model on Albion fishing dataset and export to CoreML.

Prerequisites:
  1. Capture frames with src/data/capture.py
  2. Annotate in YOLO format (.txt per image)
  3. Optionally augment with src/data/augmentation.py
  4. Prepare dataset YAML pointing to train/val splits
"""

import argparse
import os
import shutil
from pathlib import Path

from ultralytics import YOLO

from src.model.export import export_model
from src.model.paths import ensure_models_dir, pt_path


DEFAULT_CLASSES = [
    "boya_flotando",
    "spot_pesca",
    "boya_hundida",
    "barra_minijuego",
    "boya_tension",
]


def write_dataset_yaml(output_path: Path, data_root: Path, classes: list) -> Path:
    """Generate a minimal YOLO dataset YAML."""
    yaml_content = f"""path: {data_root.resolve()}
train: augmented
val: raw
names:
"""
    for i, name in enumerate(classes):
        yaml_content += f"  {i}: {name}\n"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(yaml_content, encoding="utf-8")
    return output_path


def train_custom_model(
    data_yaml: str,
    base_model: str = "yolov8n.pt",
    epochs: int = 50,
    imgsz: int = 640,
    project: str = "runs/train",
    name: str = "albion_fishing",
    export_name: str = "albion_fishing",
) -> str:
    """
    Fine-tune YOLOv8 on custom Albion dataset and export to CoreML/ONNX.
    Returns path to best weights.
    """
    if not os.path.exists(data_yaml):
        raise FileNotFoundError(
            f"Dataset YAML not found: {data_yaml}\n"
            "Create it with --generate-yaml or provide a valid path."
        )

    model = YOLO(base_model)
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        project=project,
        name=name,
        exist_ok=True,
    )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    if not best_weights.exists():
        raise FileNotFoundError(f"Training finished but best.pt not found at {best_weights}")

    ensure_models_dir()
    target = pt_path(export_name)
    if target.exists():
        target.unlink()
    shutil.move(str(best_weights), str(target))

    export_model(str(target), imgsz=imgsz, name=export_name)
    return str(target)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train custom YOLOv8 for Albion fishing classes")
    parser.add_argument("--data-yaml", type=str, default="data/dataset.yaml", help="YOLO dataset YAML path")
    parser.add_argument("--generate-yaml", action="store_true", help="Generate dataset YAML from data/ layout")
    parser.add_argument("--data-root", type=str, default="data", help="Dataset root for YAML generation")
    parser.add_argument("--base-model", type=str, default="yolov8n.pt", help="Base pretrained weights")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--export-name", type=str, default="albion_fishing", help="Output model base name in models/")

    args = parser.parse_args()

    if args.generate_yaml:
        yaml_path = write_dataset_yaml(
            Path(args.data_yaml),
            Path(args.data_root),
            DEFAULT_CLASSES,
        )
        print(f"Generated dataset YAML: {yaml_path}")
        print("Ensure train/val folders contain paired images and YOLO labels before training.")

    if not os.path.exists(args.data_yaml):
        print(f"Dataset YAML missing: {args.data_yaml}. Run with --generate-yaml after annotating data.")
        return

    weights = train_custom_model(
        data_yaml=args.data_yaml,
        base_model=args.base_model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        export_name=args.export_name,
    )
    print(f"Training complete. Weights: {weights}")


if __name__ == "__main__":
    main()
