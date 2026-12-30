"""Unit test kiểm tra các processor của Engine (Không cần bật Docker hay NATS/MinIO)."""
import os
import sys

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Add engine directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Re-direct to the comprehensive test suite in test_image_redact.py and test_whitelist.py
try:
    from test_image_redact import (
        test_redaction_styles,
        test_padding_and_preservation,
        test_pixel_invariance_outside_box,
        test_exif_removal,
        test_invalid_input_file,
        test_output_formats,
        test_output_quality_presets,
        test_alpha_compositing_to_jpeg,
        test_contract_result_summary_schema,
        test_parse_confidence_thresholds,
        test_per_class_threshold_filtering,
    )
    from test_whitelist import (
        test_face_embedder_basics,
        test_whitelist_cache_and_mock_storage,
        test_whitelist_reference_errors,
        test_vlogger_mode_two_persons,
        test_whitelist_cache_ttl_and_biometric_removal,
    )
except ImportError:
    from tests.test_image_redact import (
        test_redaction_styles,
        test_padding_and_preservation,
        test_pixel_invariance_outside_box,
        test_exif_removal,
        test_invalid_input_file,
        test_output_formats,
        test_output_quality_presets,
        test_alpha_compositing_to_jpeg,
        test_contract_result_summary_schema,
        test_parse_confidence_thresholds,
        test_per_class_threshold_filtering,
    )
    from tests.test_whitelist import (
        test_face_embedder_basics,
        test_whitelist_cache_and_mock_storage,
        test_whitelist_reference_errors,
        test_vlogger_mode_two_persons,
        test_whitelist_cache_ttl_and_biometric_removal,
    )

if __name__ == "__main__":
    print("==================================================")
    print("🚀 BẮT ĐẦU CHẠY KIỂM THỬ ĐỘC LẬP ENGINE PROCESSORS")
    print("==================================================")
    # Milestone 1: Redaction tests
    test_redaction_styles()
    test_padding_and_preservation()
    test_pixel_invariance_outside_box()
    test_exif_removal()
    test_invalid_input_file()
    test_output_formats()
    test_output_quality_presets()
    test_alpha_compositing_to_jpeg()
    test_contract_result_summary_schema()
    test_parse_confidence_thresholds()
    test_per_class_threshold_filtering()

    # Milestone 2: Whitelisting tests
    print("==================================================")
    print("🚀 TIẾP TỤC KIỂM THỬ MILESTONE 2: FACE WHITELISTING")
    print("==================================================")
    test_face_embedder_basics()
    test_whitelist_cache_and_mock_storage()
    test_whitelist_reference_errors()
    test_vlogger_mode_two_persons()
    test_whitelist_cache_ttl_and_biometric_removal()

    print("==================================================")
    print("🎉 TẤT CẢ PROCESSORS (M1 + M2) ĐÃ ĐẠT CHUẨN 100%!")
    print("==================================================")


def test_redaction_shape_for_label():
    from src.processors.base import redaction_shape_for_label

    assert redaction_shape_for_label("face") == "oval"
    assert redaction_shape_for_label(" FACE ") == "oval"
    assert redaction_shape_for_label("plate") == "rect"
    assert redaction_shape_for_label("custom") == "rect"
    assert redaction_shape_for_label("") == "rect"
    assert redaction_shape_for_label(None) == "rect"


def test_apply_redaction_style_oval_vs_rect_blackout():
    import numpy as np
    from src.processors.base import apply_redaction_style

    roi = np.full((100, 100, 3), 200, dtype=np.uint8)

    oval_out = apply_redaction_style(roi, style="blackout", shape="oval")
    assert oval_out.shape == roi.shape
    assert oval_out.dtype == roi.dtype
    assert oval_out[50, 50].max() == 0
    for r, c in [(0, 0), (0, 99), (99, 0), (99, 99)]:
        assert np.array_equal(oval_out[r, c], roi[r, c])

    rect_out = apply_redaction_style(roi, style="blackout", shape="rect")
    assert rect_out.max() == 0


def test_apply_redaction_style_oval_blur_pixelate_and_tiny_roi():
    import numpy as np
    from src.processors.base import apply_redaction_style

    rng = np.random.default_rng(42)
    roi = rng.integers(0, 256, size=(80, 60, 3), dtype=np.uint8)

    for style in ("blur", "pixelate"):
        out = apply_redaction_style(roi, style=style, shape="oval")
        assert out.shape == roi.shape
        assert out.dtype == roi.dtype
        assert not np.array_equal(out[40, 30], roi[40, 30])
        for r, c in [(0, 0), (0, 59), (79, 0), (79, 59)]:
            assert np.array_equal(out[r, c], roi[r, c])

    tiny = np.full((10, 10, 3), 180, dtype=np.uint8)
    tiny_out = apply_redaction_style(tiny, style="blackout", shape="oval")
    assert tiny_out.shape == tiny.shape
    assert tiny_out.dtype == tiny.dtype
    assert tiny_out[5, 5].max() == 0
    assert np.array_equal(tiny_out[0, 0], tiny[0, 0])
    for r, c in [(0, 0), (0, 9), (9, 0), (9, 9)]:
        assert np.all(tiny_out[r, c] > 140)


def test_image_render_face_oval_plate_rect():
    import cv2
    import numpy as np
    from src.processors.image_render import ImageRenderProcessor

    img = np.full((200, 400, 3), 200, dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok

    processor = ImageRenderProcessor()
    out_bytes, _summary, _ctype = processor.process(
        input_bytes=buf.tobytes(),
        params={
            "redaction": {"style": "blackout", "padding": 0.0},
            "boxes": [
                {"label": "face", "box": [20, 20, 120, 120]},
                {"label": "plate", "box": [200, 20, 300, 120]},
            ],
        },
        output_key="render.png",
    )

    out_img = cv2.imdecode(np.frombuffer(out_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert out_img is not None

    # Face box [20:120, 20:120]: center redacted, corners preserved
    assert out_img[70, 70].max() == 0
    for r, c in [(20, 20), (20, 119), (119, 20), (119, 119)]:
        assert np.all(out_img[r, c] > 180)

    # Plate box [20:120, 200:300]: center and corners blacked out
    assert out_img[70, 250].max() == 0
    for r, c in [(20, 200), (20, 299), (119, 200), (119, 299)]:
        assert out_img[r, c].max() == 0


def test_track_manager_get_active_redaction_targets():
    from src.processors.video_redact import TrackManager

    tm = TrackManager(fps=30.0, orig_w=640, orig_h=480)
    tm.add_detection(1, "face", frame_idx=0, frame_ms=0, box=[10, 10, 60, 60], confidence=0.9)
    tm.add_detection(2, "plate", frame_idx=0, frame_ms=0, box=[100, 100, 200, 140], confidence=0.85)
    tm.tracks[2].redacted = True
    tm.add_detection(3, "face", frame_idx=0, frame_ms=0, box=[300, 50, 360, 120], confidence=0.95)
    tm.tracks[3].redacted = False

    targets = tm.get_active_redaction_targets(0)
    assert targets == [
        ([10, 10, 60, 60], "face"),
        ([100, 100, 200, 140], "plate"),
    ]
    assert tm.get_active_redactions(0) == [
        [10, 10, 60, 60],
        [100, 100, 200, 140],
    ]


def test_oval_mask_cached_readonly_and_uint16_blend_parity():
    import numpy as np
    from src.processors.base import _oval_mask, apply_redaction_style

    m1 = _oval_mask(80, 60)
    m2 = _oval_mask(80, 60)
    assert m1 is m2
    assert m1.dtype == np.uint16
    assert m1.flags.writeable is False

    rng = np.random.default_rng(7)
    roi = rng.integers(0, 256, size=(80, 60, 3), dtype=np.uint8)
    redacted = np.zeros_like(roi)

    actual = apply_redaction_style(roi, style="blackout", shape="oval")

    alpha = m1.astype(np.float32)[..., np.newaxis] / 255.0
    expected = np.clip(
        redacted.astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha),
        0,
        255,
    ).astype(np.uint8)

    assert np.max(np.abs(actual.astype(np.int16) - expected.astype(np.int16))) <= 1


def test_oval_mask_uncached_for_large_rois_and_uint16_safe():
    import numpy as np
    from src.processors.base import _oval_mask, apply_redaction_style

    large_a = _oval_mask(300, 300)
    large_b = _oval_mask(300, 300)
    assert large_a is not large_b
    assert np.array_equal(large_a, large_b)

    roi_u16 = np.full((80, 60, 3), 50000, dtype=np.uint16)
    out_u16 = apply_redaction_style(roi_u16, style="blackout", shape="oval")
    assert out_u16.dtype == np.uint16
    assert out_u16[40, 30].max() == 0
    for r, c in [(0, 0), (0, 59), (79, 0), (79, 59)]:
        assert np.all(out_u16[r, c] == 50000)
