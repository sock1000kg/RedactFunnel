"""Export YOLO26 .pt weights to dynamic ONNX models and verify loading/shapes.

Offline CLI script using ultralytics.YOLO from the dev/training environment.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

DEFAULT_MODELS = (
    "engine/models/yolo26n-1280-e5-dashcam-clean.pt",
    "engine/models/yolo26s-1280-e5-dashcam-clean.pt",
)
VERIFY_SHAPES = (
    (640, 640),
    (960, 960),
    (1280, 1280),
    (736, 1280),
)


def export_and_verify(pt_path: Path) -> Path:
    if not pt_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {pt_path}")

    print(f"\n=== Exporting {pt_path} ===")
    model = YOLO(str(pt_path))
    exported = model.export(format="onnx", dynamic=True, opset=17, simplify=False, nms=False)
    onnx_path = Path(exported)
    if not onnx_path.is_file():
        raise FileNotFoundError(f"Exported ONNX file not found: {onnx_path}")

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    meta_map = session.get_modelmeta().custom_metadata_map
    print(f"ONNX path: {onnx_path} ({onnx_path.stat().st_size / (1024 * 1024):.2f} MB)")
    print(f"Input: name={input_name}, shape={input_meta.shape}, type={input_meta.type}")
    print(f"Metadata names: {meta_map.get('names')}")

    for h, w in VERIFY_SHAPES:
        dummy = np.zeros((1, 3, h, w), dtype=np.float32)
        outputs = session.run(None, {input_name: dummy})
        print(f"  Verified shape (1, 3, {h}, {w}) -> output shape {outputs[0].shape}")

    return onnx_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export YOLO26 .pt models to dynamic ONNX.")
    parser.add_argument(
        "models",
        nargs="*",
        default=list(DEFAULT_MODELS),
        help="Paths to .pt model files (defaults to both yolo26n and yolo26s).",
    )
    args = parser.parse_args(argv)

    for model_arg in args.models:
        export_and_verify(Path(model_arg))
    return 0


if __name__ == "__main__":
    sys.exit(main())
