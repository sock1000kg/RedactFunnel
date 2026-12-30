"""Shared ONNX Runtime session and execution-provider helpers.

Centralizes CPU/GPU device selection so all ONNX models (FaceEmbedder, YuNet,
RapidOCR, and future YOLO ONNX detectors) resolve providers consistently.
"""

from collections.abc import Sequence
import logging
import os

import onnxruntime as ort

from src.config import settings

logger = logging.getLogger(__name__)

GPU_PROVIDERS: tuple[str, ...] = ("CUDAExecutionProvider",)
_CUDA_PROVIDER_OPTIONS: dict[str, str] = {"cudnn_conv_algo_search": "HEURISTIC"}
_VALID_DEVICES: frozenset[str] = frozenset({"auto", "cpu", "gpu"})
_gpu_dlls_preloaded = False


def preload_gpu_dlls() -> None:
    """Preload pip-installed NVIDIA CUDA/cuDNN shared libraries once per process."""
    global _gpu_dlls_preloaded
    if _gpu_dlls_preloaded:
        return
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    _gpu_dlls_preloaded = True


_preload_gpu_dlls = preload_gpu_dlls


def _normalize_device(device: str | None) -> str:
    raw = settings.device if device is None else device
    normalized = str(raw).strip().lower()
    if normalized not in _VALID_DEVICES:
        raise ValueError(
            f"Invalid device '{raw}'. Expected one of: auto, cpu, gpu."
        )
    return normalized


def resolve_providers(
    device: str | None = None,
    available_providers: Sequence[str] | None = None,
) -> list[str]:
    """Resolve ordered ONNX Runtime execution providers for the requested device.

    - ``cpu``: always returns ``["CPUExecutionProvider"]``.
    - ``gpu``: returns available providers from ``GPU_PROVIDERS`` followed by
      ``"CPUExecutionProvider"``. Raises ``RuntimeError`` when no GPU provider
      is available.
    - ``auto``: returns matching ``GPU_PROVIDERS`` (if any) followed by
      ``"CPUExecutionProvider"``.
    """
    target = _normalize_device(device)
    if target == "cpu":
        return ["CPUExecutionProvider"]

    available = (
        list(ort.get_available_providers())
        if available_providers is None
        else list(available_providers)
    )
    gpu_hits = [p for p in GPU_PROVIDERS if p in available]

    if target == "gpu" and not gpu_hits:
        raise RuntimeError(
            f"DEVICE=gpu requested, but no GPU execution provider is available. "
            f"Expected one of {GPU_PROVIDERS}, found {available}."
        )

    return [*gpu_hits, "CPUExecutionProvider"]


def is_cuda_active(
    device: str | None = None,
    available_providers: Sequence[str] | None = None,
) -> bool:
    """Return True iff CUDAExecutionProvider will be used for the device."""
    return "CUDAExecutionProvider" in resolve_providers(device, available_providers)


def create_session(
    model_path: str,
    device: str | None = None,
    intra_op_num_threads: int | None = None,
    inter_op_num_threads: int = 1,
) -> ort.InferenceSession:
    """Create an optimized ONNX Runtime InferenceSession for ``model_path``."""
    providers = resolve_providers(device)
    use_cuda = "CUDAExecutionProvider" in providers

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = (
        (1 if use_cuda else 2) if intra_op_num_threads is None else intra_op_num_threads
    )
    opts.inter_op_num_threads = inter_op_num_threads
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    if use_cuda:
        if hasattr(opts, "add_session_config_entry"):
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
        preload_gpu_dlls()
    session_providers = [
        ("CUDAExecutionProvider", _CUDA_PROVIDER_OPTIONS)
        if p == "CUDAExecutionProvider"
        else p
        for p in providers
    ]
    session = ort.InferenceSession(
        model_path,
        sess_options=opts,
        providers=session_providers,
    )
    if _normalize_device(device) == "gpu" and "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError(
            f"DEVICE=gpu requested, but CUDAExecutionProvider failed to initialize for "
            f"{os.path.basename(model_path)} (active providers={session.get_providers()})."
        )
    logger.info(
        "Created ONNX Runtime session for %s with providers=%s",
        os.path.basename(model_path),
        session.get_providers(),
    )
    return session
