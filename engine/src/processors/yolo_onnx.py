"""Pure ONNX Runtime YOLO object detector compatible with RedactFunnel processors.

Supports both:
- End-to-end NMS-free YOLO26 ONNX exports with output shape ``(1, max_det, 6)``
  formatted as ``[x1, y1, x2, y2, conf, cls]`` in letterboxed pixel coordinates.
- Raw Ultralytics ONNX exports with output shape ``(1, 4 + nc, num_preds)`` or
  ``(1, num_preds, 4 + nc)`` requiring confidence filtering and class-aware NMS.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import gc
import logging
import os
from typing import Iterator, Optional, Union

import cv2
import numpy as np
from PIL import Image

from .base import resolve_model_path
from .onnx_runtime import create_session

logger = logging.getLogger(__name__)

DEFAULT_CLASS_NAMES: dict[int, str] = {
    0: "Human face",
    1: "Vehicle registration plate",
}
_LETTERBOX_PAD_VALUE = (114, 114, 114)
_NMS_CLASS_OFFSET = 7680.0


class DetectionBox:
    """Lightweight single-box view matching Ultralytics ``box.xyxy/conf/cls`` access."""

    def __init__(self, xyxy: np.ndarray, conf: float, cls_id: float) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(1, 4)
        self.conf = np.asarray([conf], dtype=np.float32)
        self.cls = np.asarray([cls_id], dtype=np.float32)


class DetectionBoxes:
    """Collection of detected bounding boxes backed by numpy arrays."""

    def __init__(
        self,
        xyxy: np.ndarray,
        conf: np.ndarray,
        cls: np.ndarray,
    ) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)

    @property
    def xywh(self) -> np.ndarray:
        """Return ``(N, 4)`` boxes formatted as ``[cx, cy, w, h]``."""
        if len(self.xyxy) == 0:
            return np.empty((0, 4), dtype=np.float32)
        x1 = self.xyxy[:, 0]
        y1 = self.xyxy[:, 1]
        x2 = self.xyxy[:, 2]
        y2 = self.xyxy[:, 3]
        w = x2 - x1
        h = y2 - y1
        cx = x1 + w * 0.5
        cy = y1 + h * 0.5
        return np.stack([cx, cy, w, h], axis=1).astype(np.float32)

    def __len__(self) -> int:
        return len(self.conf)

    def __iter__(self) -> Iterator[DetectionBox]:
        for i in range(len(self.conf)):
            yield DetectionBox(self.xyxy[i], float(self.conf[i]), float(self.cls[i]))

    def cpu(self) -> DetectionBoxes:
        return self

    def numpy(self) -> DetectionBoxes:
        return self

    @classmethod
    def empty(cls) -> DetectionBoxes:
        """Return an empty :class:`DetectionBoxes` collection."""
        return cls(
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    @classmethod
    def from_array(cls, rows: np.ndarray) -> DetectionBoxes:
        """Construct from an ``(N, 6)`` array of ``[x1, y1, x2, y2, conf, cls]``."""
        arr = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
        if len(arr) == 0:
            return cls.empty()
        return cls(arr[:, :4], arr[:, 4], arr[:, 5])


@dataclass
class DetectionResult:
    """Single-image inference result wrapping :class:`DetectionBoxes`."""

    boxes: DetectionBoxes


def _to_bgr_or_rgb(source: Union[Image.Image, np.ndarray]) -> tuple[np.ndarray, bool]:
    """Convert source to a 3-channel uint8 array and return ``(img, swap_rb)``.

    3-channel numpy arrays (BGR OpenCV frames) skip full-resolution BGR->RGB conversion
    and let ``cv2.dnn.blobFromImage`` swap channels on the letterboxed tensor instead.
    """
    if isinstance(source, Image.Image):
        img = source if source.mode == "RGB" else source.convert("RGB")
        return np.asarray(img, dtype=np.uint8), False
    if isinstance(source, np.ndarray):
        if source.ndim == 2:
            return cv2.cvtColor(source, cv2.COLOR_GRAY2RGB), False
        if source.ndim == 3 and source.shape[2] == 4:
            return cv2.cvtColor(source, cv2.COLOR_BGRA2RGB), False
        return source, True
    raise TypeError(f"Unsupported source type: {type(source).__name__}")


def _letterbox(
    img_rgb: np.ndarray,
    new_shape: tuple[int, int],
    stride: int = 32,
    auto: bool = True,
) -> tuple[np.ndarray, float, float, float]:
    """Resize and pad ``img_rgb`` matching Ultralytics ``LetterBox(auto=..., stride=32)``."""
    h, w = img_rgb.shape[:2]
    target_h, target_w = new_shape
    r = min(target_h / h, target_w / w)
    new_unpad_w = int(round(w * r))
    new_unpad_h = int(round(h * r))
    if auto:
        dw = float((target_w - new_unpad_w) % stride) * 0.5
        dh = float((target_h - new_unpad_h) % stride) * 0.5
    else:
        dw = float(target_w - new_unpad_w) * 0.5
        dh = float(target_h - new_unpad_h) * 0.5

    if (w, h) != (new_unpad_w, new_unpad_h):
        resized = cv2.resize(img_rgb, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = img_rgb

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    if top == 0 and bottom == 0 and left == 0 and right == 0:
        return resized, r, dw, dh
    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=_LETTERBOX_PAD_VALUE,
    )
    return padded, r, dw, dh


def _parse_names_metadata(raw: Optional[str]) -> dict[int, str]:
    if not raw:
        return dict(DEFAULT_CLASS_NAMES)
    try:
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, dict):
            return {int(k): str(v) for k, v in parsed.items()}
    except Exception:
        logger.warning("Failed to parse ONNX 'names' metadata (%r); using defaults.", raw)
    return dict(DEFAULT_CLASS_NAMES)


def _unletterbox_and_clip(
    xyxy: np.ndarray,
    r: float,
    pad_w: float,
    pad_h: float,
    orig_w: int,
    orig_h: int,
) -> np.ndarray:
    out = xyxy.astype(np.float32, copy=True)
    out[:, [0, 2]] = np.clip((out[:, [0, 2]] - pad_w) / r, 0.0, float(orig_w))
    out[:, [1, 3]] = np.clip((out[:, [1, 3]] - pad_h) / r, 0.0, float(orig_h))
    return out


def _infer_output_format(shape: tuple, num_classes: int) -> Optional[str]:
    """Classify YOLO ONNX output format once from output tensor shape and class count."""
    if len(shape) != 3:
        return None
    d1, d2 = shape[1], shape[2]
    expected_raw = 4 + num_classes
    if d2 == 6 and (not isinstance(d1, int) or d1 <= 1000 or (num_classes != 2 and d1 != expected_raw)):
        return "end2end"
    if isinstance(d2, int) and d2 > 1000 and d1 == expected_raw:
        return "raw"
    if isinstance(d1, int) and d1 > 1000 and d2 == expected_raw:
        return "raw"
    return None


class OnnxYoloDetector:
    """ONNX Runtime YOLO detector with dynamic input sizing."""

    def __init__(self, model_path: str, device: Optional[str] = None) -> None:
        self.model_path = model_path
        self.session = create_session(model_path, device=device)
        self.is_cuda: bool = "CUDAExecutionProvider" in self.session.get_providers()
        self.input_name = self.session.get_inputs()[0].name
        meta_map = self.session.get_modelmeta().custom_metadata_map or {}
        self.names: dict[int, str] = _parse_names_metadata(meta_map.get("names"))
        outputs = self.session.get_outputs() if hasattr(self.session, "get_outputs") else []
        output_shape = tuple(outputs[0].shape) if outputs else ()
        self._output_format: Optional[str] = _infer_output_format(output_shape, len(self.names))

    def predict(
        self,
        source: Union[Image.Image, np.ndarray],
        conf: float = 0.25,
        imgsz: int = 1280,
        iou: float = 0.7,
        verbose: bool = False,
        auto_rect: bool = True,
    ) -> list[DetectionResult]:
        del verbose  # Kept for drop-in compatibility with Ultralytics .predict() callers.
        img, swap_rb = _to_bgr_or_rgb(source)
        orig_h, orig_w = img.shape[:2]

        padded, r, pad_w, pad_h = _letterbox(img, (imgsz, imgsz), stride=32, auto=auto_rect)
        blob = cv2.dnn.blobFromImage(padded, scalefactor=1.0 / 255.0, swapRB=swap_rb, crop=False)
        raw = self.session.run(None, {self.input_name: blob})[0]

        if raw.ndim == 3 and raw.shape[0] == 1:
            preds = raw[0]
        elif raw.ndim == 2:
            preds = raw
        else:
            raise ValueError(f"Unexpected YOLO ONNX output shape: {raw.shape}")

        num_classes = len(self.names)
        if self._output_format == "end2end":
            boxes = self._decode_end2end(preds, conf, r, pad_w, pad_h, orig_w, orig_h)
        elif self._output_format == "raw":
            boxes = self._decode_raw(preds, raw.shape, num_classes, conf, iou, r, pad_w, pad_h, orig_w, orig_h)
        elif preds.ndim == 2 and preds.shape[1] == 6 and (
            num_classes != 2 or self._looks_like_end2end(preds)
        ):
            boxes = self._decode_end2end(preds, conf, r, pad_w, pad_h, orig_w, orig_h)
        else:
            boxes = self._decode_raw(preds, raw.shape, num_classes, conf, iou, r, pad_w, pad_h, orig_w, orig_h)
        return [DetectionResult(boxes=boxes)]

    @staticmethod
    def _decode_end2end(
        preds: np.ndarray,
        conf: float,
        r: float,
        pad_w: float,
        pad_h: float,
        orig_w: int,
        orig_h: int,
    ) -> DetectionBoxes:
        """Decode end-to-end NMS-free YOLO26 output ``(N, 6)`` = ``[x1, y1, x2, y2, conf, cls]``."""
        kept = preds[preds[:, 4] >= conf]
        if len(kept) == 0:
            return DetectionBoxes.empty()
        xyxy = _unletterbox_and_clip(kept[:, :4], r, pad_w, pad_h, orig_w, orig_h)
        return DetectionBoxes(
            xyxy,
            kept[:, 4].astype(np.float32),
            kept[:, 5].astype(np.float32),
        )

    @staticmethod
    def _decode_raw(
        preds: np.ndarray,
        raw_shape: tuple[int, ...],
        num_classes: int,
        conf: float,
        iou: float,
        r: float,
        pad_w: float,
        pad_h: float,
        orig_w: int,
        orig_h: int,
    ) -> DetectionBoxes:
        """Decode raw Ultralytics output ``(4 + nc, N)`` or ``(N, 4 + nc)`` with class-aware NMS."""
        expected_cols = 4 + num_classes
        if preds.shape[0] == expected_cols and preds.shape[1] != expected_cols:
            preds = preds.T
        elif preds.shape[0] < preds.shape[1] and preds.shape[1] != expected_cols:
            preds = preds.T

        if preds.shape[1] < 5:
            raise ValueError(f"Unexpected YOLO ONNX prediction tensor shape: {raw_shape}")

        cx, cy, w, h = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
        scores_all = preds[:, 4:]
        cls_ids = np.argmax(scores_all, axis=1)
        confs = scores_all[np.arange(len(cls_ids)), cls_ids]

        mask = confs >= conf
        if not np.any(mask):
            return DetectionBoxes.empty()

        cx, cy, w, h = cx[mask], cy[mask], w[mask], h[mask]
        confs = confs[mask].astype(np.float32)
        cls_ids = cls_ids[mask].astype(np.float32)

        x1 = cx - w * 0.5
        y1 = cy - h * 0.5
        x2 = cx + w * 0.5
        y2 = cy + h * 0.5

        # Class-offset boxes so NMS never suppresses a face against an overlapping plate.
        offsets = cls_ids * _NMS_CLASS_OFFSET
        nms_boxes = np.stack([x1 + offsets, y1 + offsets, w, h], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(
            bboxes=nms_boxes,
            scores=confs.tolist(),
            score_threshold=float(conf),
            nms_threshold=float(iou),
        )
        if len(indices) == 0:
            return DetectionBoxes.empty()

        keep = np.asarray(indices, dtype=np.int64).reshape(-1)
        xyxy_raw = np.stack([x1[keep], y1[keep], x2[keep], y2[keep]], axis=1)
        xyxy = _unletterbox_and_clip(xyxy_raw, r, pad_w, pad_h, orig_w, orig_h)
        return DetectionBoxes(xyxy, confs[keep], cls_ids[keep])

    @staticmethod
    def _looks_like_end2end(preds: np.ndarray) -> bool:
        """Distinguish ``(N, 6)`` end-to-end ``[x1, y1, x2, y2, conf, cls]`` from raw ``(N, 4+nc)``."""
        if len(preds) == 0:
            return True
        cls_col = preds[:, 5]
        is_int_like = np.allclose(cls_col, np.round(cls_col), atol=1e-4)
        return bool(is_int_like and np.all(cls_col >= 0))


class YoloModelSlot:
    """Owns a single loaded ``OnnxYoloDetector`` instance in RAM for <= 1.5 GB pods."""

    def __init__(self, initial_model_name: Optional[str] = None) -> None:
        self.model: Optional[OnnxYoloDetector] = None
        self.current_model_name: Optional[str] = None
        self.current_model_path: Optional[str] = None
        self.model_tag: str = (
            os.path.splitext(os.path.basename(initial_model_name))[0]
            if initial_model_name
            else ""
        )

    def _switch_to(
        self,
        target_path: str,
        target_model_name: str,
        lazy: bool = False,
    ) -> Optional[OnnxYoloDetector]:
        if self.current_model_path == target_path and (lazy or self.model is not None):
            return self.model

        logger.info(
            "Model switch: '%s' -> '%s' (path: %s)",
            self.current_model_name,
            target_model_name,
            target_path,
        )
        if self.model is not None:
            del self.model
            self.model = None
            gc.collect()

        self.current_model_name = target_model_name
        self.current_model_path = target_path
        self.model_tag = os.path.splitext(os.path.basename(target_path))[0]
        if lazy:
            return None
        self.model = OnnxYoloDetector(target_path)
        logger.info(
            "YOLO model (%s) loaded successfully from %s with %d classes!",
            self.model_tag,
            target_path,
            len(self.model.names),
        )
        return self.model

    def ensure(self, target_model_name: str, lazy: bool = False) -> Optional[OnnxYoloDetector]:
        """Resolve ``target_model_name`` and ensure it is the active model in RAM."""
        target_path = resolve_model_path(target_model_name)
        return self._switch_to(target_path, target_model_name, lazy=lazy)

    def select_path(self, target_path: str, lazy: bool = True) -> Optional[OnnxYoloDetector]:
        """Switch the active model by resolved filesystem path."""
        return self._switch_to(target_path, os.path.basename(target_path), lazy=lazy)

    def get(self) -> OnnxYoloDetector:
        """Return the loaded detector, lazily instantiating ``current_model_path`` if needed."""
        if self.model is None:
            if not self.current_model_path:
                raise RuntimeError("YoloModelSlot has no model path configured.")
            logger.info("Loading ONNX YOLO model from: %s...", self.current_model_path)
            self.model = OnnxYoloDetector(self.current_model_path)
            logger.info("YOLO model (%s) loaded successfully!", self.model_tag)
        return self.model
