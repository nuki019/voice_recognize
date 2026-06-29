from __future__ import annotations

import os
from dataclasses import asdict
from dataclasses import dataclass


TRUE_VALUES = {"1", "true", "yes", "y", "on"}


@dataclass(frozen=True)
class RuntimeDevice:
    requested_device: str
    effective_device: str
    cuda_available: bool | None
    cuda_device_count: int | None
    fallback_applied: bool
    fallback_reason: str | None

    def as_report(self) -> dict[str, object]:
        return asdict(self)


def env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in TRUE_VALUES


def _cuda_index(device: str) -> int:
    if ":" not in device:
        return 0
    try:
        return int(device.split(":", 1)[1])
    except ValueError:
        return -1


def resolve_runtime_device(requested_device: str) -> RuntimeDevice:
    """Resolve a requested device without changing CUDA behavior when CUDA is usable.

    `VOICE_RECOGNIZE_FORCE_CPU_FALLBACK=1` is only for no-model smoke tests and
    should not be set for official GPU runs.
    """

    requested = (requested_device or "cpu").strip()
    normalized = requested.lower()

    if not normalized.startswith("cuda"):
        return RuntimeDevice(
            requested_device=requested,
            effective_device=requested,
            cuda_available=None,
            cuda_device_count=None,
            fallback_applied=False,
            fallback_reason=None,
        )

    if env_flag("VOICE_RECOGNIZE_FORCE_CPU_FALLBACK"):
        return RuntimeDevice(
            requested_device=requested,
            effective_device="cpu",
            cuda_available=None,
            cuda_device_count=None,
            fallback_applied=True,
            fallback_reason="forced_by_voice_recognize_force_cpu_fallback",
        )

    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        cuda_device_count = int(torch.cuda.device_count()) if cuda_available else 0
    except Exception:
        return RuntimeDevice(
            requested_device=requested,
            effective_device="cpu",
            cuda_available=False,
            cuda_device_count=None,
            fallback_applied=True,
            fallback_reason="cuda_probe_failed",
        )

    if not cuda_available:
        return RuntimeDevice(
            requested_device=requested,
            effective_device="cpu",
            cuda_available=False,
            cuda_device_count=cuda_device_count,
            fallback_applied=True,
            fallback_reason="cuda_unavailable",
        )

    requested_index = _cuda_index(normalized)
    if requested_index < 0 or requested_index >= cuda_device_count:
        return RuntimeDevice(
            requested_device=requested,
            effective_device="cpu",
            cuda_available=True,
            cuda_device_count=cuda_device_count,
            fallback_applied=True,
            fallback_reason="requested_cuda_device_unavailable",
        )

    return RuntimeDevice(
        requested_device=requested,
        effective_device=requested,
        cuda_available=True,
        cuda_device_count=cuda_device_count,
        fallback_applied=False,
        fallback_reason=None,
    )
