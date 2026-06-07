import argparse
import os
import time

import cv2
import numpy as np
from ultralytics import YOLO

from src.model.paths import coreml_path, onnx_path, pt_path


def benchmark_model(model_path: str, test_image_path: str, runs: int = 100, warmup: int = 10) -> float:
    """
    Loads a model and benchmarks its inference latency.
    Returns average latency per frame in milliseconds.
    """
    print(f"\nBenchmarking: {model_path}")
    if not os.path.exists(model_path):
        if not (model_path.endswith(".mlpackage") and os.path.isdir(model_path)):
            raise FileNotFoundError(f"Model path not found: {model_path}")

    model = YOLO(model_path)

    print(f"Running {warmup} warmup iterations...")
    for _ in range(warmup):
        _ = model(test_image_path, verbose=False)

    print(f"Measuring latency over {runs} runs...")
    latencies = []
    for _ in range(runs):
        start = time.perf_counter()
        _ = model(test_image_path, verbose=False)
        end = time.perf_counter()
        latencies.append((end - start) * 1000.0)

    avg_latency = float(np.mean(latencies))
    std_latency = float(np.std(latencies))
    fps = 1000.0 / avg_latency

    print(f"Result: Avg Latency = {avg_latency:.2f} ms ± {std_latency:.2f} ms | Throughput = {fps:.1f} FPS")
    return avg_latency


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and benchmark optimized YOLO models")
    parser.add_argument("--image", type=str, default="data/raw/synthetic_fishing_spot_1.jpg", help="Path to test image")
    parser.add_argument("--runs", type=int, default=100, help="Number of benchmarking runs")
    parser.add_argument("--warmup", type=int, default=10, help="Number of warmup runs")
    parser.add_argument("--name", type=str, default="yolov8n", help="Base model name in models/")

    args = parser.parse_args()

    pt_model = str(pt_path(args.name))
    coreml_model = str(coreml_path(args.name))
    onnx_model = str(onnx_path(args.name))

    if not os.path.exists(args.image):
        print(f"Test image not found at '{args.image}'. Creating a synthetic dummy image...")
        os.makedirs(os.path.dirname(args.image), exist_ok=True)
        dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
        dummy_img[:, :] = [10, 80, 110]
        cv2.circle(dummy_img, (320, 240), 20, (230, 40, 40), -1)
        cv2.rectangle(dummy_img, (170, 560), (470, 590), (240, 210, 30), -1)
        cv2.imwrite(args.image, cv2.cvtColor(dummy_img, cv2.COLOR_RGB2BGR))

    pt_latency = benchmark_model(pt_model, args.image, args.runs, args.warmup)

    coreml_latency = None
    if os.path.exists(coreml_model) or os.path.isdir(coreml_model):
        coreml_latency = benchmark_model(coreml_model, args.image, args.runs, args.warmup)
    else:
        print(f"\nCoreML model '{coreml_model}' not found. Skipping CoreML benchmark.")

    onnx_latency = None
    if os.path.exists(onnx_model):
        onnx_latency = benchmark_model(onnx_model, args.image, args.runs, args.warmup)
    else:
        print(f"\nONNX model '{onnx_model}' not found. Skipping ONNX benchmark.")

    print("\n=== Performance Comparison ===")
    print(f"PyTorch (CPU/GPU default) : {pt_latency:.2f} ms ({1000.0 / pt_latency:.1f} FPS)")
    if coreml_latency is not None:
        speedup = pt_latency / coreml_latency
        print(
            f"CoreML (Apple Silicon ANE): {coreml_latency:.2f} ms "
            f"({1000.0 / coreml_latency:.1f} FPS) -> Speedup: {speedup:.2f}x"
        )
        if coreml_latency < 33.3:
            print("CoreML model satisfies the 30 FPS real-time target (<33.3ms latency)!")
        else:
            print("CoreML model does not satisfy the 30 FPS real-time target.")
    if onnx_latency is not None:
        speedup = pt_latency / onnx_latency
        print(
            f"ONNX (fallback runtime)   : {onnx_latency:.2f} ms "
            f"({1000.0 / onnx_latency:.1f} FPS) -> Speedup: {speedup:.2f}x"
        )


if __name__ == "__main__":
    main()
