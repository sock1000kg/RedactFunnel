"""Tests for YuNet-based face alignment in FaceEmbedder (runnable as a script)."""
import os
import sys

import numpy as np
import onnxruntime as ort
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.processors.face_embedding import (
    ARCFACE_TEMPLATE,
    YUNET_INPUT_SIZE,
    FaceEmbedder,
    align_face,
)

MODELS_DIR = os.environ.get("MODELS_DIR", "models")


def test_align_identity():
    rng = np.random.RandomState(0)
    img = rng.randint(0, 255, (112, 112, 3), dtype=np.uint8)
    out = align_face(img, ARCFACE_TEMPLATE)
    assert out is not None and out.shape == (112, 112, 3)
    assert np.abs(out.astype(int) - img.astype(int)).max() <= 1
    print("✅ align identity")


def test_missing_align_model_matches_resize():
    emb = FaceEmbedder(models_dir=MODELS_DIR, align_model="does_not_exist.onnx")
    rng = np.random.RandomState(1)
    crop = rng.randint(0, 255, (150, 130, 3), dtype=np.uint8)
    got = emb.extract_embedding(crop)
    ref = FaceEmbedder(models_dir=MODELS_DIR)
    ref.align_crop = lambda _img: None  # old path: plain resize
    assert np.allclose(got, ref.extract_embedding(crop), atol=1e-6)
    print("✅ missing align model falls back")


def test_no_face_falls_back():
    emb = FaceEmbedder(models_dir=MODELS_DIR)
    vec = emb.extract_embedding(np.full((160, 160, 3), 128, dtype=np.uint8))
    assert vec.shape == (512,)
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-4
    print("✅ no-face crop falls back")


def test_yunet_ort_alignment_produces_112_crop():
    """Verify YuNet runs through ORT session and decodes landmarks into a 112x112 crop."""
    emb = FaceEmbedder(models_dir=MODELS_DIR)
    session = emb._get_align_session()
    assert isinstance(session, ort.InferenceSession)

    # Synthesize a single confident detection at stride 8, cell (40, 40) (center of 640x640)
    # with valid 5-point landmarks shaped like ARCFACE_TEMPLATE.
    scale_x = YUNET_INPUT_SIZE / 112.0
    scale_y = YUNET_INPUT_SIZE / 112.0
    template_640 = ARCFACE_TEMPLATE * np.array([scale_x, scale_y], dtype=np.float32)

    fake_outputs = []
    for name in ("cls", "obj"):
        for stride in (8, 16, 32):
            n = (YUNET_INPUT_SIZE // stride) ** 2
            arr = np.zeros((1, n, 1), dtype=np.float32)
            if stride == 8:
                arr[0, 40 * 80 + 40, 0] = 0.95
            fake_outputs.append(arr)
    for stride in (8, 16, 32):
        n = (YUNET_INPUT_SIZE // stride) ** 2
        arr = np.zeros((1, n, 4), dtype=np.float32)
        if stride == 8:
            arr[0, 40 * 80 + 40] = [0.0, 0.0, np.log(20.0), np.log(20.0)]
        fake_outputs.append(arr)
    for stride in (8, 16, 32):
        n = (YUNET_INPUT_SIZE // stride) ** 2
        arr = np.zeros((1, n, 10), dtype=np.float32)
        if stride == 8:
            rel = (template_640 / float(stride)) - np.array([40.0, 40.0], dtype=np.float32)
            arr[0, 40 * 80 + 40] = rel.reshape(-1)
        fake_outputs.append(arr)

    class StubSession:
        def run(self, _output_names, feed):
            tensor = next(iter(feed.values()))
            assert tensor.shape == (1, 3, YUNET_INPUT_SIZE, YUNET_INPUT_SIZE)
            return fake_outputs

    emb._align_session = StubSession()
    crop = np.random.RandomState(2).randint(0, 255, (160, 160, 3), dtype=np.uint8)
    aligned = emb.align_crop(crop)
    assert aligned is not None and aligned.shape == (112, 112, 3)


def test_face_embedder_gpu_fails_fast_without_cuda():
    if "CUDAExecutionProvider" in ort.get_available_providers():
        pytest.skip("CUDA is available on this host")
    with pytest.raises(RuntimeError, match="DEVICE=gpu"):
        FaceEmbedder(models_dir=MODELS_DIR, device="gpu")


def test_yunet_session_failure_is_cached_once(monkeypatch, tmp_path):
    fake_yunet = tmp_path / "yunet.onnx"
    fake_yunet.write_bytes(b"invalid-onnx")
    emb = FaceEmbedder(models_dir=MODELS_DIR)
    emb._align_session = None
    emb._align_unavailable = False
    emb._align_warned = False
    emb._align_path = str(fake_yunet)

    calls = []

    def _boom(*_args, **_kwargs):
        calls.append(1)
        raise RuntimeError("corrupt yunet model")

    monkeypatch.setattr("src.processors.face_embedding.create_session", _boom)

    assert emb._get_align_session() is None
    assert emb._align_unavailable is True
    assert emb._get_align_session() is None
    assert len(calls) == 1


if __name__ == "__main__":
    test_align_identity()
    test_missing_align_model_matches_resize()
    test_no_face_falls_back()
    test_yunet_ort_alignment_produces_112_crop()
    print("🎉 face alignment tests passed")
