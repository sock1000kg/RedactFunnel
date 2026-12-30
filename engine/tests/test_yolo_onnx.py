"""Unit tests for OnnxYoloDetector and standalone ByteTrack."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest

from src.processors.bytetrack import ByteTrack
from src.processors.yolo_onnx import (
    DetectionBoxes,
    OnnxYoloDetector,
    YoloModelSlot,
    _letterbox,
    _unletterbox_and_clip,
)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
YOLO26N_ONNX = MODELS_DIR / "yolo26n-1280-e5-dashcam-clean.onnx"
YOLO26S_ONNX = MODELS_DIR / "yolo26s-1280-e5-dashcam-clean.onnx"
EXPECTED_NAMES = {0: "Human face", 1: "Vehicle registration plate"}


@pytest.mark.parametrize("model_path", [YOLO26N_ONNX, YOLO26S_ONNX], ids=["yolo26n", "yolo26s"])
def test_onnx_yolo_detector_loads_names_metadata(model_path: Path) -> None:
    detector = OnnxYoloDetector(str(model_path))
    assert detector.names == EXPECTED_NAMES


@pytest.mark.parametrize("imgsz", [640, 960, 1280])
def test_onnx_yolo_detector_dynamic_imgsz_pil_and_ndarray(imgsz: int) -> None:
    detector = OnnxYoloDetector(str(YOLO26N_ONNX))

    pil_img = Image.fromarray(np.zeros((480, 640, 3), dtype=np.uint8), mode="RGB")
    res_pil = detector.predict(pil_img, conf=0.25, imgsz=imgsz)
    assert len(res_pil) == 1
    assert isinstance(res_pil[0].boxes, DetectionBoxes)

    bgr_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    res_np = detector.predict(bgr_frame, conf=0.25, imgsz=imgsz)
    assert len(res_np) == 1
    assert isinstance(res_np[0].boxes, DetectionBoxes)


def test_onnx_yolo_detector_gpu_fails_fast_without_cuda() -> None:
    with patch(
        "src.processors.onnx_runtime.ort.get_available_providers",
        return_value=["CPUExecutionProvider"],
    ):
        with pytest.raises(RuntimeError, match="DEVICE=gpu"):
            OnnxYoloDetector(str(YOLO26N_ONNX), device="gpu")


def test_bytetrack_keeps_consistent_id_for_moving_box() -> None:
    tracker = ByteTrack(
        track_high_thresh=0.2,
        track_low_thresh=0.05,
        new_track_thresh=0.2,
        track_buffer=30,
        match_thresh=0.75,
        fuse_score=False,
    )
    ids = []
    for step in range(6):
        det = DetectionBoxes.from_array(
            np.array([[100 + step * 5, 100, 180 + step * 5, 180, 0.9, 0]], dtype=np.float32)
        )
        out = tracker.update(det)
        assert len(out) == 1
        ids.append(int(out[0, 4]))
    assert len(set(ids)) == 1


def test_bytetrack_recovers_low_confidence_detection() -> None:
    tracker = ByteTrack(
        track_high_thresh=0.3,
        track_low_thresh=0.05,
        new_track_thresh=0.3,
        track_buffer=30,
        match_thresh=0.75,
        fuse_score=False,
    )
    # Frame 1: high-confidence box starts track.
    out1 = tracker.update(
        DetectionBoxes.from_array(np.array([[200, 200, 280, 280, 0.85, 0]], dtype=np.float32))
    )
    assert len(out1) == 1
    tid = int(out1[0, 4])

    # Frame 2: confidence dips into low-thresh band; track must stay alive with same ID.
    out2 = tracker.update(
        DetectionBoxes.from_array(np.array([[202, 200, 282, 280, 0.12, 0]], dtype=np.float32))
    )
    assert len(out2) == 1
    assert int(out2[0, 4]) == tid

    # Frame 3: high-confidence returns; still same ID.
    out3 = tracker.update(
        DetectionBoxes.from_array(np.array([[204, 200, 284, 280, 0.82, 0]], dtype=np.float32))
    )
    assert len(out3) == 1
    assert int(out3[0, 4]) == tid


def test_bytetrack_per_instance_id_isolation() -> None:
    det = DetectionBoxes.from_array(np.array([[50, 50, 120, 120, 0.9, 1]], dtype=np.float32))
    t1 = ByteTrack(track_high_thresh=0.2, track_low_thresh=0.05, new_track_thresh=0.2)
    t2 = ByteTrack(track_high_thresh=0.2, track_low_thresh=0.05, new_track_thresh=0.2)
    out1 = t1.update(det)
    out2 = t2.update(det)
    assert int(out1[0, 4]) == 1
    assert int(out2[0, 4]) == 1


def test_bytetrack_expired_lost_track_not_resurrected() -> None:
    """A lost track past track_buffer is permanently removed and cannot resurrect on the next frame."""
    tracker = ByteTrack(
        track_high_thresh=0.2,
        track_low_thresh=0.05,
        new_track_thresh=0.2,
        track_buffer=2,
        match_thresh=0.75,
        fuse_score=False,
    )
    box = DetectionBoxes.from_array(np.array([[100, 100, 200, 200, 0.9, 0]], dtype=np.float32))
    empty = DetectionBoxes.empty()

    # Frame 1: create and activate track.
    out1 = tracker.update(box)
    assert len(out1) == 1
    original_id = int(out1[0, 4])

    # Frame 2: marked lost (end_frame=1).
    tracker.update(empty)
    # Frame 3: age = 2 == track_buffer (still retained).
    tracker.update(empty)
    # Frame 4: age = 3 > track_buffer (removed immediately on this frame).
    tracker.update(empty)

    # Frame 5: detection at the exact same coordinates must get a brand-new track ID
    # (and must not resurrect original_id from lost_stracks).
    tracker.update(box)
    candidate_ids = [
        int(t.track_id)
        for t in tracker.tracked_stracks
        if t.start_frame == tracker.frame_id or t.is_activated
    ]
    assert original_id not in candidate_ids
    assert len(candidate_ids) == 1
    assert candidate_ids[0] != original_id


def test_onnx_yolo_detector_raw_decode_class_aware_nms() -> None:
    """Raw (1, 4+nc, num_preds) output applies class-aware NMS without cross-class suppression."""
    class _FakeInput:
        name = "images"

    class _FakeMeta:
        custom_metadata_map = {"names": "{0: 'Human face', 1: 'Vehicle registration plate'}"}

    class _FakeSession:
        def get_inputs(self):
            return [_FakeInput()]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def get_modelmeta(self):
            return _FakeMeta()

        def run(self, _outputs, _feed):
            # 3 predictions in (4 + 2, 3) layout:
            # - pred 0: face at (100, 100, 60, 60), conf=0.90
            # - pred 1: overlapping face at (102, 102, 60, 60), conf=0.70 (must be suppressed)
            # - pred 2: overlapping plate at (100, 100, 60, 60), conf=0.80 (must survive)
            # - pred 3: below-threshold face (must be filtered out)
            preds = np.array(
                [
                    [100.0, 102.0, 100.0, 300.0],  # cx
                    [100.0, 102.0, 100.0, 300.0],  # cy
                    [60.0, 60.0, 60.0, 40.0],      # w
                    [60.0, 60.0, 60.0, 40.0],      # h
                    [0.90, 0.70, 0.05, 0.10],      # class 0 score (face)
                    [0.05, 0.05, 0.80, 0.05],      # class 1 score (plate)
                ],
                dtype=np.float32,
            )
            return [preds[None, ...]]

    with patch("src.processors.yolo_onnx.create_session", return_value=_FakeSession()):
        detector = OnnxYoloDetector("fake.onnx")

    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    result = detector.predict(frame, conf=0.25, imgsz=640, iou=0.5)[0]
    boxes = result.boxes
    assert len(boxes) == 2

    classes_and_confs = sorted((int(c), round(float(s), 2)) for c, s in zip(boxes.cls, boxes.conf))
    assert classes_and_confs == [(0, 0.90), (1, 0.80)]


def test_onnx_yolo_detector_blob_from_image_parity() -> None:
    """cv2.dnn.blobFromImage preprocessing matches float32 transpose/divide within 1e-6."""
    rng = np.random.default_rng(123)
    rgb = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    expected_blob = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    captured: dict[str, np.ndarray] = {}

    class _FakeInput:
        name = "images"

    class _FakeMeta:
        custom_metadata_map = {"names": "{0: 'Human face', 1: 'Vehicle registration plate'}"}

    class _FakeSession:
        def get_inputs(self):
            return [_FakeInput()]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def get_modelmeta(self):
            return _FakeMeta()

        def run(self, _outputs, feed):
            captured["blob"] = feed["images"]
            return [np.empty((1, 0, 6), dtype=np.float32)]

    with patch("src.processors.yolo_onnx.create_session", return_value=_FakeSession()):
        detector = OnnxYoloDetector("fake.onnx")

    # PIL RGB image at matching shape avoids resize/padding so rgb == padded.
    pil_img = Image.fromarray(rgb, mode="RGB")
    detector.predict(pil_img, conf=0.25, imgsz=640)

    blob = captured["blob"]
    assert blob.shape == (1, 3, 480, 640)
    assert blob.dtype == np.float32
    assert blob.flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(blob, expected_blob, atol=1e-6)


def test_onnx_yolo_detector_bgr_ndarray_matches_rgb_pil() -> None:
    """BGR numpy input with swapRB=True produces identical blobs and boxes as RGB PIL input."""
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    bgr = rgb[:, :, ::-1].copy()
    pil_img = Image.fromarray(rgb, mode="RGB")

    captured_blobs: list[np.ndarray] = []

    class _FakeInput:
        name = "images"

    class _FakeMeta:
        custom_metadata_map = {"names": "{0: 'Human face', 1: 'Vehicle registration plate'}"}

    class _FakeSession:
        def get_inputs(self):
            return [_FakeInput()]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def get_modelmeta(self):
            return _FakeMeta()

        def run(self, _outputs, feed):
            captured_blobs.append(feed["images"].copy())
            return [np.array([[[10.0, 20.0, 110.0, 140.0, 0.9, 0.0]]], dtype=np.float32)]

    with patch("src.processors.yolo_onnx.create_session", return_value=_FakeSession()):
        detector = OnnxYoloDetector("fake.onnx")

    res_pil = detector.predict(pil_img, conf=0.25, imgsz=640)[0].boxes
    res_bgr = detector.predict(bgr, conf=0.25, imgsz=640)[0].boxes

    assert len(captured_blobs) == 2
    np.testing.assert_array_equal(captured_blobs[0], captured_blobs[1])
    np.testing.assert_array_equal(res_pil.xyxy, res_bgr.xyxy)
    np.testing.assert_array_equal(res_pil.conf, res_bgr.conf)
    np.testing.assert_array_equal(res_pil.cls, res_bgr.cls)


@pytest.mark.parametrize("orig_hw", [(720, 1280), (1920, 1080), (600, 900)])
def test_letterbox_auto_false_produces_exact_square_and_roundtrips(orig_hw: tuple[int, int]) -> None:
    orig_h, orig_w = orig_hw
    img = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
    padded, r, pad_w, pad_h = _letterbox(img, (1280, 1280), stride=32, auto=False)

    assert padded.shape == (1280, 1280, 3)

    orig_box = np.array([[50.0, 40.0, orig_w - 50.0, orig_h - 40.0]], dtype=np.float32)
    letterboxed_box = orig_box.copy()
    letterboxed_box[:, [0, 2]] = letterboxed_box[:, [0, 2]] * r + pad_w
    letterboxed_box[:, [1, 3]] = letterboxed_box[:, [1, 3]] * r + pad_h

    recovered = _unletterbox_and_clip(letterboxed_box, r, pad_w, pad_h, orig_w, orig_h)
    np.testing.assert_allclose(recovered, orig_box, atol=1e-4)


def test_onnx_yolo_detector_predict_auto_rect_false_feeds_square_tensor() -> None:
    captured: dict[str, np.ndarray] = {}

    class _FakeInput:
        name = "images"

    class _FakeMeta:
        custom_metadata_map = {"names": "{0: 'Human face', 1: 'Vehicle registration plate'}"}

    class _FakeSession:
        def get_inputs(self):
            return [_FakeInput()]

        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

        def get_modelmeta(self):
            return _FakeMeta()

        def run(self, _outputs, feed):
            captured["blob"] = feed["images"]
            return [np.empty((1, 0, 6), dtype=np.float32)]

    with patch("src.processors.yolo_onnx.create_session", return_value=_FakeSession()):
        detector = OnnxYoloDetector("fake.onnx")

    assert detector.is_cuda is True
    landscape = np.zeros((720, 1280, 3), dtype=np.uint8)
    detector.predict(landscape, conf=0.25, imgsz=1280, auto_rect=False)

    assert captured["blob"].shape == (1, 3, 1280, 1280)


def test_onnx_yolo_detector_one_time_format_detection_blank_raw_two_class() -> None:
    """A 2-class raw export (1, 8400, 6) with all-zero scores must be decoded as raw, not end2end."""
    class _FakeInput:
        name = "images"

    class _FakeOutput:
        def __init__(self, shape):
            self.shape = shape

    class _FakeMeta:
        custom_metadata_map = {"names": "{0: 'Human face', 1: 'Vehicle registration plate'}"}

    class _FakeSession:
        def __init__(self, out_shape, raw_output):
            self._out_shape = out_shape
            self._raw_output = raw_output

        def get_inputs(self):
            return [_FakeInput()]

        def get_outputs(self):
            return [_FakeOutput(self._out_shape)]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def get_modelmeta(self):
            return _FakeMeta()

        def run(self, _outputs, _feed):
            return [self._raw_output]

    blank_raw = np.zeros((1, 8400, 6), dtype=np.float32)
    with patch("src.processors.yolo_onnx.create_session", return_value=_FakeSession((1, 8400, 6), blank_raw)):
        detector = OnnxYoloDetector("raw_2class.onnx")

    assert detector._output_format == "raw"
    with patch.object(detector, "_decode_end2end", side_effect=AssertionError("must not decode as end2end")):
        res = detector.predict(np.zeros((640, 640, 3), dtype=np.uint8), conf=0.25, imgsz=640)
    assert len(res[0].boxes) == 0

    with patch("src.processors.yolo_onnx.create_session", return_value=_FakeSession((1, 6, 8400), np.zeros((1, 6, 8400), dtype=np.float32))):
        assert OnnxYoloDetector("raw_chw.onnx")._output_format == "raw"

    with patch("src.processors.yolo_onnx.create_session", return_value=_FakeSession((1, 300, 6), np.zeros((1, 300, 6), dtype=np.float32))):
        assert OnnxYoloDetector("end2end.onnx")._output_format == "end2end"


def test_yolo_model_slot_swap_and_cache_hit() -> None:
    """YoloModelSlot reuses the loaded detector on cache hit and swaps cleanly on model change."""
    slot = YoloModelSlot(initial_model_name="a.onnx")
    created: list[str] = []

    class _FakeDetector:
        def __init__(self, path: str) -> None:
            self.path = path
            self.names = {0: "Human face", 1: "Vehicle registration plate"}
            created.append(path)

    with (
        patch("src.processors.yolo_onnx.resolve_model_path", side_effect=lambda name: f"/models/{name}"),
        patch("src.processors.yolo_onnx.OnnxYoloDetector", side_effect=_FakeDetector),
    ):
        first = slot.ensure("a.onnx")
        assert first is not None and slot.model_tag == "a"
        assert slot.ensure("a.onnx") is first
        assert created == ["/models/a.onnx"]

        second = slot.ensure("b.onnx")
        assert second is not first and slot.model_tag == "b"
        assert slot.current_model_path == "/models/b.onnx"
        assert created == ["/models/a.onnx", "/models/b.onnx"]


def test_bytetrack_include_new_unconfirmed() -> None:
    """include_new_unconfirmed=True returns newly initialized tracks from the current frame."""
    tracker = ByteTrack(
        track_high_thresh=0.2,
        track_low_thresh=0.05,
        new_track_thresh=0.2,
        track_buffer=30,
        match_thresh=0.75,
        fuse_score=False,
    )
    # Frame 1 auto-activates tracks; advance to frame 2 so new tracks start unconfirmed.
    tracker.update(DetectionBoxes.empty())

    det = DetectionBoxes.from_array(np.array([[100, 100, 180, 180, 0.9, 0]], dtype=np.float32))
    out_default = tracker.update(det)
    assert len(out_default) == 0

    # Frame 3: new track at a different location is returned only with include_new_unconfirmed=True.
    det_new = DetectionBoxes.from_array(np.array([[400, 300, 480, 380, 0.9, 1]], dtype=np.float32))
    out_with_new = tracker.update(det_new, include_new_unconfirmed=True)
    assert len(out_with_new) == 1
    assert int(out_with_new[0, 6]) == 1
    assert int(out_with_new[0, 7]) == 0
    assert int(out_with_new[0, 4]) > 0

