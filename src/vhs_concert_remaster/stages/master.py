"""Stage 5 - re-balance and master: stem gains, gentle bus compression, peak target and limiter."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MasterReport:
    gain_db: float  # make-up gain applied to reach the target peak
    peak_db: float  # final sample peak
    compressed: bool
    limited: bool


def bus_compress(stereo: np.ndarray, sr: int, threshold_db: float, ratio: float) -> np.ndarray:
    """Slow, low-ratio glue compression (pedalboard), linked across both channels."""
    from pedalboard import Compressor, Pedalboard

    board = Pedalboard([Compressor(threshold_db=threshold_db, ratio=ratio, attack_ms=30.0, release_ms=300.0)])
    return board(np.ascontiguousarray(stereo, dtype=np.float32), sr, reset=True).astype(np.float32)


def limit(stereo: np.ndarray, sr: int, ceiling_db: float) -> np.ndarray:
    from pedalboard import Limiter, Pedalboard

    board = Pedalboard([Limiter(threshold_db=ceiling_db, release_ms=120.0)])
    out = board(np.ascontiguousarray(stereo, dtype=np.float32), sr, reset=True)
    return np.clip(out, -(10 ** (ceiling_db / 20)), 10 ** (ceiling_db / 20)).astype(np.float32)


def master(
    mix: np.ndarray,
    sr: int,
    compressor: bool = True,
    threshold_db: float = -16.0,
    ratio: float = 1.6,
    target_peak_db: float = -1.0,
    limiter: bool = True,
) -> tuple[np.ndarray, MasterReport]:
    """Returns the mastered mix and the make-up gain, which callers apply to the exported stems too."""
    out = mix.astype(np.float32)
    peak = float(np.max(np.abs(out))) or 1e-9
    # Bring the mix to a known level first so the compressor threshold means the same thing for
    # a quiet transfer and a hot one; dynamics are classical-friendly (peak-normalised, not loud).
    pre_gain = (10 ** (-3.0 / 20)) / peak
    out = out * pre_gain
    if compressor:
        out = bus_compress(out, sr, threshold_db, ratio)
    peak = float(np.max(np.abs(out))) or 1e-9
    post_gain = (10 ** (target_peak_db / 20)) / peak
    out = out * post_gain
    limited = False
    if limiter:
        # the gain staging above already lands on the ceiling; the limiter only catches
        # inter-stage overshoot, so it normally does nothing audible
        limited_out = limit(out, sr, target_peak_db)
        limited = bool(np.max(np.abs(limited_out - out)) > 1e-4)
        out = limited_out
    final_peak = float(np.max(np.abs(out))) or 1e-9
    return out, MasterReport(
        gain_db=round(20 * np.log10(pre_gain * post_gain), 2),
        peak_db=round(20 * np.log10(final_peak), 2),
        compressed=compressor,
        limited=limited,
    )
