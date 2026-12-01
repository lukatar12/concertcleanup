"""Hardware acceleration and ffmpeg detection."""

from __future__ import annotations

import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass


@dataclass
class HardwareInfo:
    device: str  # value handed to the engines: cuda | mlx | mps | cpu
    name: str  # human readable accelerator name
    vram_gb: float | None
    torch_version: str
    ffmpeg: str | None  # version string, or None when missing
    ffprobe: bool
    notes: list[str]

    def as_dict(self) -> dict:
        return asdict(self)


def ffmpeg_version() -> str | None:
    exe = shutil.which("ffmpeg")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "-version"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    first = out.splitlines()[0] if out else ""
    parts = first.split()
    return parts[2] if len(parts) > 2 and parts[1] == "version" else (first or "unknown")


def detect(preferred: str = "auto") -> HardwareInfo:
    """Pick the best available device: NVIDIA CUDA > Apple Silicon (MLX, then MPS) > CPU.

    ``preferred`` may force ``cuda``, ``mlx``, ``mps`` or ``cpu``; an unavailable
    choice raises instead of silently running on something slower.
    """
    import torch

    notes: list[str] = []
    cuda = torch.cuda.is_available()
    mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
    mlx = False
    if apple_silicon:
        try:
            import mlx.core  # noqa: F401

            mlx = True
        except Exception:
            notes.append("mlx is not installed; using PyTorch MPS instead.")

    available = {"cuda": cuda, "mlx": mlx, "mps": mps, "cpu": True}
    if preferred == "auto":
        device = next(d for d in ("cuda", "mlx", "mps", "cpu") if available[d])
    elif preferred in available:
        if not available[preferred]:
            raise RuntimeError(f"Device '{preferred}' was requested but is not available on this machine.")
        device = preferred
    else:
        raise ValueError(f"Unknown device '{preferred}'. Use auto, cuda, mlx, mps or cpu.")

    name, vram = platform.processor() or platform.machine(), None
    if device == "cuda":
        name = torch.cuda.get_device_name(0)
        vram = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
        cap = torch.cuda.get_device_capability(0)
        arch = f"sm_{cap[0]}{cap[1]}"
        if arch not in torch.cuda.get_arch_list():
            notes.append(f"This PyTorch build has no kernels for {name} ({arch}); install a newer CUDA wheel.")
    elif device in ("mlx", "mps"):
        name = f"Apple Silicon ({device.upper()})"
    else:
        notes.append("No GPU acceleration found: separation on CPU is slow (expect several times real time).")

    ff = ffmpeg_version()
    if ff is None:
        notes.append("ffmpeg not found on PATH: only WAV/FLAC/OGG/MP3 input is supported until it is installed.")

    return HardwareInfo(
        device=device,
        name=name,
        vram_gb=vram,
        torch_version=torch.__version__,
        ffmpeg=ff,
        ffprobe=shutil.which("ffprobe") is not None,
        notes=notes,
    )
