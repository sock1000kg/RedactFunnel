"""Unit tests for shared ONNX Runtime provider resolution and DEVICE config."""
import os
import sys

import pytest
from pydantic import ValidationError

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import Settings
from src.processors import onnx_runtime as ort_helper
from src.processors.onnx_runtime import is_cuda_active, resolve_providers


def test_resolve_providers_cpu_always_uses_cpu():
    assert resolve_providers(
        device="cpu",
        available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    ) == ["CPUExecutionProvider"]
    assert resolve_providers(
        device="cpu",
        available_providers=["CPUExecutionProvider"],
    ) == ["CPUExecutionProvider"]
    assert is_cuda_active(
        device="cpu",
        available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    ) is False


def test_resolve_providers_auto():
    assert resolve_providers(
        device="auto",
        available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    ) == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert resolve_providers(
        device="auto",
        available_providers=["CPUExecutionProvider"],
    ) == ["CPUExecutionProvider"]
    assert is_cuda_active(
        device="auto",
        available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    ) is True
    assert is_cuda_active(
        device="auto",
        available_providers=["CPUExecutionProvider"],
    ) is False


def test_resolve_providers_gpu():
    assert resolve_providers(
        device="gpu",
        available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    ) == ["CUDAExecutionProvider", "CPUExecutionProvider"]
    assert is_cuda_active(
        device="gpu",
        available_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    ) is True

    with pytest.raises(RuntimeError, match="DEVICE=gpu"):
        resolve_providers(device="gpu", available_providers=["CPUExecutionProvider"])


def test_resolve_providers_invalid_device():
    with pytest.raises(ValueError, match="Invalid device"):
        resolve_providers(device="tpu", available_providers=["CPUExecutionProvider"])


def test_settings_device_env_normalization(monkeypatch):
    monkeypatch.setenv("DEVICE", "auto")
    assert Settings().device == "auto"

    monkeypatch.setenv("DEVICE", " GPU ")
    assert Settings().device == "gpu"

    monkeypatch.setenv("DEVICE", "CPU")
    assert Settings().device == "cpu"

    monkeypatch.setenv("DEVICE", "rocm")
    with pytest.raises(ValidationError):
        Settings()


def test_preload_gpu_dlls_called_once(monkeypatch):
    calls = []
    monkeypatch.setattr(ort_helper, "_gpu_dlls_preloaded", False)
    monkeypatch.setattr(ort_helper.ort, "preload_dlls", lambda: calls.append(1), raising=False)

    ort_helper._preload_gpu_dlls()
    ort_helper._preload_gpu_dlls()

    assert len(calls) == 1


def test_create_session_preloads_dlls_only_for_cuda(monkeypatch):
    calls = []
    monkeypatch.setattr(ort_helper, "_gpu_dlls_preloaded", False)
    monkeypatch.setattr(ort_helper.ort, "preload_dlls", lambda: calls.append(1), raising=False)

    class _DummySession:
        def __init__(self, model_path, sess_options=None, providers=None):
            self._providers = [
                p[0] if isinstance(p, tuple) else p for p in (providers or [])
            ]

        def get_providers(self):
            return self._providers

    monkeypatch.setattr(ort_helper.ort, "InferenceSession", _DummySession)

    # CPU path must not trigger preload_dlls
    monkeypatch.setattr(ort_helper.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    ort_helper.create_session("dummy.onnx", device="cpu")
    assert calls == []

    # CUDA path triggers preload_dlls once
    monkeypatch.setattr(
        ort_helper.ort,
        "get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    ort_helper.create_session("dummy.onnx", device="gpu")
    ort_helper.create_session("dummy.onnx", device="gpu")
    assert len(calls) == 1


def test_create_session_sets_cuda_heuristic_option(monkeypatch):
    captured = {}

    class _DummySession:
        def __init__(self, model_path, sess_options=None, providers=None):
            captured["providers"] = providers

        def get_providers(self):
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]

    monkeypatch.setattr(ort_helper.ort, "InferenceSession", _DummySession)
    monkeypatch.setattr(ort_helper, "_preload_gpu_dlls", lambda: None)
    monkeypatch.setattr(
        ort_helper,
        "resolve_providers",
        lambda device=None: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )

    ort_helper.create_session("dummy.onnx", device="gpu")

    assert captured["providers"] == [
        ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
        "CPUExecutionProvider",
    ]


def test_create_session_gpu_raises_on_silent_cpu_fallback(monkeypatch):
    class _CpuFallbackSession:
        def __init__(self, model_path, sess_options=None, providers=None):
            pass

        def get_providers(self):
            return ["CPUExecutionProvider"]

    monkeypatch.setattr(ort_helper.ort, "InferenceSession", _CpuFallbackSession)
    monkeypatch.setattr(ort_helper, "preload_gpu_dlls", lambda: None)
    monkeypatch.setattr(
        ort_helper,
        "resolve_providers",
        lambda device=None: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )

    with pytest.raises(RuntimeError, match="CUDAExecutionProvider failed to initialize"):
        ort_helper.create_session("dummy.onnx", device="gpu")


def _make_session_options_spy(monkeypatch):
    captured = {"config_entries": {}}

    class _SpySessionOptions:
        def __init__(self):
            self.intra_op_num_threads = None
            self.inter_op_num_threads = None
            self.graph_optimization_level = None

        def add_session_config_entry(self, key, value):
            captured["config_entries"][key] = value

    class _DummySession:
        def __init__(self, model_path, sess_options=None, providers=None):
            captured["opts"] = sess_options
            captured["providers"] = [
                p[0] if isinstance(p, tuple) else p for p in (providers or [])
            ]

        def get_providers(self):
            return captured["providers"]

    monkeypatch.setattr(ort_helper.ort, "SessionOptions", _SpySessionOptions)
    monkeypatch.setattr(ort_helper.ort, "InferenceSession", _DummySession)
    monkeypatch.setattr(ort_helper, "preload_gpu_dlls", lambda: None)
    return captured


def test_create_session_cuda_defaults_single_thread_and_disables_spinning(monkeypatch):
    captured = _make_session_options_spy(monkeypatch)
    monkeypatch.setattr(
        ort_helper,
        "resolve_providers",
        lambda device=None: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )

    ort_helper.create_session("dummy.onnx", device="gpu")

    assert captured["opts"].intra_op_num_threads == 1
    assert captured["config_entries"] == {
        "session.intra_op.allow_spinning": "0",
        "session.inter_op.allow_spinning": "0",
    }


def test_create_session_cpu_defaults_two_threads_without_disabling_spinning(monkeypatch):
    captured = _make_session_options_spy(monkeypatch)
    monkeypatch.setattr(
        ort_helper,
        "resolve_providers",
        lambda device=None: ["CPUExecutionProvider"],
    )

    ort_helper.create_session("dummy.onnx", device="cpu")

    assert captured["opts"].intra_op_num_threads == 2
    assert captured["config_entries"] == {}


@pytest.mark.parametrize(
    "providers,device",
    [
        (["CPUExecutionProvider"], "cpu"),
        (["CUDAExecutionProvider", "CPUExecutionProvider"], "gpu"),
    ],
)
def test_create_session_respects_explicit_intra_op_num_threads(monkeypatch, providers, device):
    captured = _make_session_options_spy(monkeypatch)
    monkeypatch.setattr(ort_helper, "resolve_providers", lambda device=None: providers)

    ort_helper.create_session("dummy.onnx", device=device, intra_op_num_threads=4)

    assert captured["opts"].intra_op_num_threads == 4
