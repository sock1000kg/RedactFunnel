"""Face Embedding extraction module using lightweight MobileFaceNet / ArcFace ONNX.

Runs both MobileFaceNet (w600k_mbf.onnx) and YuNet face alignment (yunet.onnx)
on the shared ONNX Runtime helper so CPU and GPU execution share one code path.
"""
import logging
import os
from typing import Optional

import cv2
import numpy as np

from src.processors.onnx_runtime import create_session

logger = logging.getLogger(__name__)

# ArcFace expects 112x112 BGR input crops.
ARCFACE_INPUT_SIZE = 112

# YuNet 2023mar static input resolution and decoding parameters.
YUNET_INPUT_SIZE = 640
YUNET_STRIDES = (8, 16, 32)
YUNET_SCORE_THRESHOLD = 0.6
YUNET_NMS_THRESHOLD = 0.3

# Where ArcFace expects the eyes, nose tip and mouth corners inside the 112x112 input.
ARCFACE_TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)


def align_face(image_bgr: np.ndarray, points: np.ndarray) -> Optional[np.ndarray]:
    """Warp `image_bgr` to ARCFACE_INPUT_SIZE x ARCFACE_INPUT_SIZE so the 5 landmark `points` land on ARCFACE_TEMPLATE.

    Returns None when no transform can be estimated.
    """
    pts = np.asarray(points, dtype=np.float32).reshape(5, 2)
    matrix, _ = cv2.estimateAffinePartial2D(pts, ARCFACE_TEMPLATE, method=cv2.LMEDS)
    if matrix is None:
        return None
    return cv2.warpAffine(image_bgr, matrix, (ARCFACE_INPUT_SIZE, ARCFACE_INPUT_SIZE), borderValue=0.0)


class FaceEmbedder:
    """Lightweight 512-d Face Embedding extractor for CPU.

    ArcFace (w600k_mbf) expects faces rotated and scaled so eyes, nose and mouth corners sit on fixed
    positions. Resizing the raw YOLO box loses that (owner kept ~39% of the time on LFW vs ~86% aligned),
    so each crop is aligned with the 5 landmarks from YuNet. If alignment is unavailable (model file
    missing, no face found, bad transform, any error) it logs one warning and falls back to the plain
    resize of the crop.
    """

    def __init__(
        self,
        model_name: str = "w600k_mbf.onnx",
        models_dir: str = "models",
        align_model: str = "yunet.onnx",
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        self.models_dir = models_dir
        self.align_model = align_model
        self.device = device
        self._align_session = None
        self._align_input_name = None
        self._align_output_names = None
        self._align_unavailable = False
        self._align_warned = False
        self.session = None
        self.backend = None

        candidate_paths = [
            os.path.join(models_dir, model_name),
            os.path.join("models", model_name),
            os.path.join("engine", "models", model_name),
            os.path.join("/app", "models", model_name),
            model_name,
            os.path.join("engine", "models", "mobilefacenet.onnx"),
            os.path.join("models", "mobilefacenet.onnx"),
        ]

        model_path = None
        for p in candidate_paths:
            if os.path.exists(p) and os.path.isfile(p):
                model_path = p
                break

        if not model_path:
            raise FileNotFoundError(
                f"Face embedding model '{model_name}' not found in candidate paths: {candidate_paths}"
            )

        self.model_path = model_path
        self._init_runtime(model_path)
        self._align_path = os.path.join(os.path.dirname(model_path), align_model)

    def _init_runtime(self, model_path: str):
        """Initialize ONNX Runtime session via the shared helper."""
        self.session = create_session(model_path, device=self.device)
        self.input_name = self.session.get_inputs()[0].name
        self.backend = "onnxruntime"
        logger.info("FaceEmbedder initialized with onnxruntime backend from %s", model_path)

    def _warn_align_once(self, reason: str):
        if not self._align_warned:
            self._align_warned = True
            logger.warning(f"Face alignment unavailable ({reason}); using plain resize (lower accuracy).")

    def _get_align_session(self):
        """Load the YuNet ONNX Runtime session once; None if the model file is missing."""
        if self._align_session is None and not self._align_unavailable:
            if not os.path.isfile(self._align_path):
                self._align_unavailable = True
                self._warn_align_once(f"{self._align_path} not found")
            else:
                try:
                    self._align_session = create_session(self._align_path, device=self.device)
                except Exception as e:
                    self._align_unavailable = True
                    self._warn_align_once(f"failed to load {self._align_path}: {e}")
                    return None
                self._align_input_name = self._align_session.get_inputs()[0].name
                self._align_output_names = [o.name for o in self._align_session.get_outputs()]
        return self._align_session

    def _decode_yunet_outputs(
        self, outputs_by_name: dict[str, np.ndarray]
    ) -> Optional[np.ndarray]:
        """Decode YuNet 2023mar head outputs at 640x640 and return the largest face's 5 landmarks."""
        boxes: list[list[float]] = []
        scores_list: list[float] = []
        landmarks_list: list[np.ndarray] = []

        for stride in YUNET_STRIDES:
            grid = YUNET_INPUT_SIZE // stride
            cls_pred = outputs_by_name[f"cls_{stride}"].reshape(-1)
            obj_pred = outputs_by_name[f"obj_{stride}"].reshape(-1)
            bbox_pred = outputs_by_name[f"bbox_{stride}"].reshape(-1, 4)
            kps_pred = outputs_by_name[f"kps_{stride}"].reshape(-1, 10)

            scores = np.sqrt(
                np.clip(cls_pred, 0.0, 1.0) * np.clip(obj_pred, 0.0, 1.0)
            ).reshape(-1)
            keep = np.where(scores >= YUNET_SCORE_THRESHOLD)[0]
            if keep.size == 0:
                continue

            rows = (keep // grid).astype(np.float32)
            cols = (keep % grid).astype(np.float32)
            bbox = bbox_pred[keep]
            kps = kps_pred[keep]

            cx = (cols + bbox[:, 0]) * stride
            cy = (rows + bbox[:, 1]) * stride
            bw = np.exp(bbox[:, 2]) * stride
            bh = np.exp(bbox[:, 3]) * stride
            x1 = cx - bw / 2.0
            y1 = cy - bh / 2.0

            kx = (cols[:, None] + kps[:, 0::2]) * stride
            ky = (rows[:, None] + kps[:, 1::2]) * stride
            pts = np.stack([kx, ky], axis=-1)  # (N, 5, 2)

            for i in range(keep.size):
                boxes.append([float(x1[i]), float(y1[i]), float(bw[i]), float(bh[i])])
                scores_list.append(float(scores[keep[i]]))
                landmarks_list.append(pts[i])

        if not boxes:
            return None

        indices = cv2.dnn.NMSBoxes(
            boxes,
            scores_list,
            score_threshold=YUNET_SCORE_THRESHOLD,
            nms_threshold=YUNET_NMS_THRESHOLD,
        )
        if indices is None or len(indices) == 0:
            return None

        surviving = [int(idx) for idx in np.asarray(indices).reshape(-1)]
        best_idx = max(surviving, key=lambda idx: boxes[idx][2] * boxes[idx][3])
        return landmarks_list[best_idx]

    def align_crop(self, face_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Align a face crop to ARCFACE_INPUT_SIZE x ARCFACE_INPUT_SIZE using YuNet landmarks.

        Returns None when the detector is unavailable, finds no face, or cannot estimate a transform,
        so extract_embedding can fall back to resize_crop.
        """
        try:
            session = self._get_align_session()
            if session is None:
                return None

            h, w = face_bgr.shape[:2]
            ph, pw = h // 2, w // 2
            padded = cv2.copyMakeBorder(face_bgr, ph, ph, pw, pw, cv2.BORDER_REPLICATE)
            padded_h, padded_w = padded.shape[:2]

            resized = cv2.resize(
                padded,
                (YUNET_INPUT_SIZE, YUNET_INPUT_SIZE),
                interpolation=cv2.INTER_LINEAR,
            )
            blob = np.transpose(resized.astype(np.float32), (2, 0, 1))[np.newaxis, ...]

            raw_outputs = session.run(None, {self._align_input_name: blob})
            outputs_by_name = dict(zip(self._align_output_names, raw_outputs))
            pts = self._decode_yunet_outputs(outputs_by_name)
            if pts is None:
                self._warn_align_once("no face found by YuNet in a crop")
                return None

            scale = np.array(
                [padded_w / float(YUNET_INPUT_SIZE), padded_h / float(YUNET_INPUT_SIZE)],
                dtype=np.float32,
            )
            aligned = align_face(padded, pts * scale)
            if aligned is None:
                self._warn_align_once("could not estimate the alignment transform")
            return aligned
        except Exception as e:
            self._warn_align_once(f"error: {e}")
            return None

    def resize_crop(self, face_bgr: np.ndarray) -> np.ndarray:
        """Resize a face crop to ARCFACE_INPUT_SIZE x ARCFACE_INPUT_SIZE when alignment is unavailable.

        Returns the input unchanged if it already has the target dimensions.
        """
        h, w = face_bgr.shape[:2]
        if (w, h) != (ARCFACE_INPUT_SIZE, ARCFACE_INPUT_SIZE):
            return cv2.resize(
                face_bgr,
                (ARCFACE_INPUT_SIZE, ARCFACE_INPUT_SIZE),
                interpolation=cv2.INTER_LINEAR,
            )
        return face_bgr

    def embed_aligned(self, face_112: np.ndarray) -> np.ndarray:
        """Run ArcFace on an ARCFACE_INPUT_SIZE x ARCFACE_INPUT_SIZE BGR crop and return an L2-normalized vector."""
        # Convert BGR -> RGB and normalize: (pixel - 127.5) / 127.5
        face_rgb = cv2.cvtColor(face_112, cv2.COLOR_BGR2RGB).astype(np.float32)
        face_norm = (face_rgb - 127.5) / 127.5
        # Transpose to (1, 3, ARCFACE_INPUT_SIZE, ARCFACE_INPUT_SIZE)
        blob = np.transpose(face_norm, (2, 0, 1))[np.newaxis, ...]

        outputs = self.session.run(None, {self.input_name: blob})
        raw_vec = outputs[0].flatten().astype(np.float32)

        # L2 normalize
        norm = np.linalg.norm(raw_vec)
        if norm > 1e-12:
            return raw_vec / norm
        return raw_vec

    def extract_embedding(self, face_bgr: np.ndarray) -> np.ndarray:
        """Extract a 512-dimensional normalized face embedding vector from a BGR face crop.

        The crop is aligned to the ArcFace template using YuNet landmarks (see class docstring); when
        that is not possible it falls back to resizing the crop to ARCFACE_INPUT_SIZE x ARCFACE_INPUT_SIZE.

        Args:
            face_bgr: Face crop in BGR format (H, W, 3).

        Returns:
            512-dimensional L2-normalized float32 numpy array.
        """
        if face_bgr is None or face_bgr.size == 0:
            raise ValueError("Invalid or empty face crop provided for embedding extraction.")

        h, w = face_bgr.shape[:2]
        if h <= 0 or w <= 0:
            raise ValueError(f"Invalid face crop dimensions: {w}x{h}")

        aligned = self.align_crop(face_bgr)
        prepared = aligned if aligned is not None else self.resize_crop(face_bgr)
        return self.embed_aligned(prepared)

    @staticmethod
    def compute_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Compute Cosine Similarity between two L2-normalized vectors.

        Clamped to [0.0, 1.0].
        """
        if vec1 is None or vec2 is None:
            return 0.0
        dot = float(np.dot(vec1, vec2))
        return max(0.0, min(1.0, dot))
