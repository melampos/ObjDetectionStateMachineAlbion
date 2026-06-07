import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"


def model_stem(name: str = "yolov8n") -> str:
    return name


def pt_path(name: str = "yolov8n") -> Path:
    return MODELS_DIR / f"{model_stem(name)}.pt"


def onnx_path(name: str = "yolov8n") -> Path:
    return MODELS_DIR / f"{model_stem(name)}.onnx"


def coreml_path(name: str = "yolov8n") -> Path:
    return MODELS_DIR / f"{model_stem(name)}.mlpackage"


def ensure_models_dir() -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return MODELS_DIR
