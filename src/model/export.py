import argparse
import os
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

from src.model.paths import coreml_path, ensure_models_dir, onnx_path, pt_path


def _check_coreml_python_compat() -> None:
    """Warn if Python version is known to break coremltools native extensions."""
    major, minor = sys.version_info[:2]
    if (major, minor) >= (3, 14):
        print(
            "WARNING: coremltools native extensions are not available on Python 3.14+.\n"
            "Use the project venv: .venv_coreml/bin/python (Python 3.12).\n"
            "Example:\n"
            "  PYTHONPATH=. .venv_coreml/bin/python src/model/export.py --model models/yolov8n.pt"
        )
    elif (major, minor) < (3, 10):
        print("WARNING: Python 3.10+ is recommended for ultralytics and coremltools.")


def _relocate_export(output_path: str, target: Path) -> Path:
    """Move export artifact from CWD to models/ if needed."""
    src = Path(output_path)
    ensure_models_dir()
    if not src.exists():
        return target
    if src.resolve() == target.resolve():
        return target
    if target.exists():
        if target.is_dir():
            shutil.rmtree(target)
        else:
            target.unlink()
    shutil.move(str(src), str(target))
    return target


def export_model(model_path: str, imgsz: int = 640, name: str = "yolov8n") -> None:
    """
    Loads a PyTorch YOLOv8 model (.pt) and exports it to:
    1. CoreML (.mlpackage) with FP16 half-precision and embedded NMS (optimised for ANE)
    2. ONNX (.onnx) for fallback runtime
    """
    _check_coreml_python_compat()
    ensure_models_dir()

    print(f"Loading PyTorch model: {model_path}")
    if not os.path.exists(model_path) and Path(model_path).name == "yolov8n.pt":
        print("Model file not found locally. Ultralytics will download it automatically.")

    model = YOLO(model_path)
    coreml_target = coreml_path(name)
    onnx_target = onnx_path(name)

    print("\n--- Exporting to CoreML (.mlpackage) ---")
    print(f"Parameters: imgsz={imgsz}, half=True (FP16), nms=True (Embedded NMS)")
    try:
        coreml_out = model.export(
            format="coreml",
            imgsz=imgsz,
            half=True,
            nms=True,
        )
        final_coreml = _relocate_export(coreml_out, coreml_target)
        print(f"CoreML Export successful! Output path: {final_coreml}")
    except Exception as e:
        print(f"CoreML Export failed: {e}")
        if "BlobWriter" in str(e) or "libmilstoragepython" in str(e):
            print(
                "\nHint: Run export with Python 3.12 venv:\n"
                "  PYTHONPATH=. .venv_coreml/bin/python src/model/export.py"
            )

    print("\n--- Exporting to ONNX (.onnx) ---")
    print(f"Parameters: imgsz={imgsz}")
    try:
        onnx_out = model.export(
            format="onnx",
            imgsz=imgsz,
            dynamic=False,
        )
        final_onnx = _relocate_export(onnx_out, onnx_target)
        print(f"ONNX Export successful! Output path: {final_onnx}")
    except Exception as e:
        print(f"ONNX Export failed: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export YOLOv8 model to CoreML (ANE) and ONNX formats")
    parser.add_argument(
        "--model",
        type=str,
        default=str(pt_path()),
        help="Path to PyTorch (.pt) weights file",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Input image resolution (default 640x640)")
    parser.add_argument("--name", type=str, default="yolov8n", help="Base name for exported artifacts")

    args = parser.parse_args()
    export_model(args.model, args.imgsz, args.name)
