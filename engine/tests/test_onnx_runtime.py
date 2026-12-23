"""Unit tests for shared ONNX Runtime provider resolution and DEVICE config."""
import os
import sys

import pytest
from pydantic import ValidationError

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import Settings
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
