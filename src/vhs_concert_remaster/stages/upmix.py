"""Stage 4 - acoustic mono-to-stereo upmix: mono-compatible decorrelation, stage panning, concert-hall convolution."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import signal


# ---- source analysis ---------------------------------------------------------------------

def stereo_correlation(audio: np.ndarray) -> float:
    """Inter-channel correlation: 1.0 for mono or dual-mono material."""
    if audio.shape[0] < 2:
        return 1.0
    left, right = audio[0].astype(np.float64), audio[1].astype(np.float64)
    denom = np.sqrt(np.sum(left**2) * np.sum(right**2))
    return float(np.sum(left * right) / denom) if denom > 0 else 1.0


def to_mono(audio: np.ndarray) -> np.ndarray:
    return audio.mean(axis=0) if audio.ndim == 2 else audio


# ---- decorrelation / widening --------------------------------------------------------------

# Level of the decorrelated side signal at full width. The side signal has the same magnitude as the
# stem at every frequency and only its phase differs, so at gain g a single frequency can be pushed
# as far as (1+g)/(1-g) towards one channel: 22 dB at the original 0.85. A held note with vibrato
# sweeps across those frequencies and audibly swings from side to side. At 0.3 the worst case is
# 5 dB, and the sense of width comes mainly from where the stems sit and from the hall.
SIDE_GAIN = 0.3


def _allpass(x: np.ndarray, d: int, g: float) -> np.ndarray:
    """Schroeder all-pass ``y[n] = -g*x[n] + x[n-d] + g*y[n-d]``, computed ``d`` samples at a time.

    The recursion only reaches back ``d`` samples, so whole blocks of length ``d`` vectorise; this is
    exact and far faster than a dense IIR filter of order ``d``.
    """
    n = x.size
    pad = (-n) % d
    xb = np.concatenate([x, np.zeros(pad)]).reshape(-1, d)
    yb = np.empty_like(xb)
    prev_x = np.zeros(d)
    prev_y = np.zeros(d)
    for k in range(xb.shape[0]):
        prev_y = -g * xb[k] + prev_x + g * prev_y
        yb[k] = prev_y
        prev_x = xb[k]
    return yb.reshape(-1)[:n]


def _allpass_chain(x: np.ndarray, sr: int, delays_ms: tuple[float, ...], g: float = 0.6) -> np.ndarray:
    """Cascade of Schroeder all-pass filters: flat magnitude, smeared phase."""
    y = x.astype(np.float64)
    for ms in delays_ms:
        y = _allpass(y, max(1, int(round(sr * ms / 1000.0))), g)
    return y


def widen(mono: np.ndarray, sr: int, width: float) -> np.ndarray:
    """Mono -> stereo with a complementary side signal: ``L = m + w*s``, ``R = m - w*s``.

    ``s`` is an all-pass/comb-decorrelated copy of the stem with its lows removed (bass stays
    centred). Because the side signal enters the two channels with opposite sign, ``L + R``
    is exactly ``2*m``: the result is 100% mono-compatible at any width.
    """
    mono = np.asarray(mono, dtype=np.float64)
    width = float(np.clip(width, 0.0, 1.0))
    if width <= 0:
        return np.stack([mono, mono]).astype(np.float32)
    side = _allpass_chain(mono, sr, (7.3, 11.9, 17.1, 23.3))
    sos = signal.butter(2, 220.0, "highpass", fs=sr, output="sos")
    side = signal.sosfilt(sos, side)
    side *= SIDE_GAIN * width
    return np.stack([mono + side, mono - side]).astype(np.float32)


class RegisterTilt:
    """Places a mono stem's registers across the stage: low notes to one side, high notes to the other.

    The stem is split into three bands with Linkwitz-Riley crossovers (250 Hz and 1 kHz) and each
    band gets its own left/right offset. It returns the recombined mono signal (flat magnitude,
    phase of the crossover) and a "tilt side" signal that is added to one channel and subtracted
    from the other, so the mono fold-down is unaffected by the amount of tilt. Works block by
    block (the live mixer) or on a whole stem in one call (the offline mix): same filters, same result.
    """

    OFFSETS = (1.0, 0.35, -0.55)  # low / mid / high, multiplied by the tilt amount

    def __init__(self, sr: int, low_hz: float = 250.0, high_hz: float = 1000.0):
        def lr4(kind: str, hz: float) -> np.ndarray:
            sos = signal.butter(2, hz, kind, fs=sr, output="sos")
            return np.vstack([sos, sos])

        self._filters = {"lp1": lr4("lowpass", low_hz), "hp1": lr4("highpass", low_hz),
                         "lp2": lr4("lowpass", high_hz), "hp2": lr4("highpass", high_hz)}  # fmt: skip
        self.reset()

    def reset(self) -> None:
        self._zi = {key: np.zeros((2 if key.endswith("2") else 1, sos.shape[0], 2)) for key, sos in self._filters.items()}

    def _run(self, key: str, x: np.ndarray, slot: int = 0) -> np.ndarray:
        y, self._zi[key][slot] = signal.sosfilt(self._filters[key], x, zi=self._zi[key][slot])
        return y

    def process(self, mono: np.ndarray, tilt: float) -> tuple[np.ndarray, np.ndarray]:
        x = mono.astype(np.float64)
        low, rest = self._run("lp1", x), self._run("hp1", x)
        mid, high = self._run("lp2", rest, 0), self._run("hp2", rest, 0)
        low = self._run("lp2", low, 1) + self._run("hp2", low, 1)  # all-pass of the upper crossover keeps the bands in phase
        o_low, o_mid, o_high = (float(np.clip(o * tilt, -1.0, 1.0)) for o in self.OFFSETS)
        return low + mid + high, o_low * low + o_mid * mid + o_high * high


class BassSplit:
    """Linkwitz-Riley split of a mono signal into (below, above) a crossover; the two sum back to an
    all-passed copy of the input. Works block by block or on a whole signal."""

    def __init__(self, sr: int, hz: float):
        low = signal.butter(2, hz, "lowpass", fs=sr, output="sos")
        high = signal.butter(2, hz, "highpass", fs=sr, output="sos")
        self._low, self._high = np.vstack([low, low]), np.vstack([high, high])
        self.reset()

    def reset(self) -> None:
        self._zl, self._zh = np.zeros((self._low.shape[0], 2)), np.zeros((self._high.shape[0], 2))

    def process(self, mono: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = mono.astype(np.float64)
        low, self._zl = signal.sosfilt(self._low, x, zi=self._zl)
        high, self._zh = signal.sosfilt(self._high, x, zi=self._zh)
        return low, high


def stage_mono(mono: np.ndarray, sr: int, width: float, tilt: float = 0.0) -> np.ndarray:
    """Mono stem -> stereo: decorrelated width plus optional register tilt (no pan or gain yet)."""
    stereo = widen(mono, sr, width).astype(np.float64)
    if tilt:
        centre, tilt_side = RegisterTilt(sr).process(np.asarray(mono), tilt)
        side = (stereo[0] - stereo[1]) * 0.5
        stereo = np.stack([centre - tilt_side + side, centre + tilt_side - side])
    return stereo.astype(np.float32)


def scale_width(stereo: np.ndarray, width: float) -> np.ndarray:
    """Mid/side width for stems that already carry a real stereo image (1.0 = unchanged)."""
    mid, side = (stereo[0] + stereo[1]) * 0.5, (stereo[0] - stereo[1]) * 0.5
    return np.stack([mid + side * width, mid - side * width]).astype(np.float32)


def pan(stereo: np.ndarray, position: float) -> np.ndarray:
    """Constant-power balance. ``position`` in [-1, 1]; 0 leaves the signal untouched."""
    position = float(np.clip(position, -1.0, 1.0))
    if position == 0:
        return stereo
    angle = (position + 1.0) * np.pi / 4.0
    gl, gr = np.cos(angle) * np.sqrt(2.0), np.sin(angle) * np.sqrt(2.0)
    return np.stack([stereo[0] * gl, stereo[1] * gr]).astype(np.float32)


# ---- concert hall ----------------------------------------------------------------------------

def generate_hall_ir(
    sr: int = 48000, rt60: float = 2.1, er_width: float = 0.8, predelay_ms: float = 22.0, seed: int = 7
) -> np.ndarray:
    """Parametric true-stereo concert hall impulse response, shape ``(4, n)``: LL, LR, RL, RR.

    Early reflections are sparse image-source-like taps whose left/right distribution is set by
    ``er_width``; the late field is exponentially decaying noise with frequency-dependent decay
    (highs die roughly twice as fast as mids, lows ring slightly longer), decorrelated between
    all four paths. There is no direct-sound tap: the IR is meant to be mixed in as the wet part.
    """
    rng = np.random.default_rng(seed)
    er_width = float(np.clip(er_width, 0.0, 1.0))
    n = int(sr * min(max(rt60, 0.3) * 1.25 + 0.2, 8.0))
    t = np.arange(n) / sr
    pre = int(sr * predelay_ms / 1000.0)
    ir = np.zeros((4, n))

    # early reflections: 20-110 ms after the pre-delay, 1/distance level law
    for input_side in (0, 1):  # 0 = left source, 1 = right source
        for _ in range(18):
            delay = pre + int(sr * rng.uniform(0.004, 0.090))
            level = 0.6 * (0.02 / (0.02 + (delay - pre) / sr)) * rng.uniform(0.6, 1.0) * rng.choice([-1.0, 1.0])
            # a reflection lands mostly on its own side at high width, in the centre at zero width
            lateral = rng.uniform(-1.0, 1.0) * er_width + (-0.35 if input_side == 0 else 0.35) * er_width
            angle = (np.clip(lateral, -1.0, 1.0) + 1.0) * np.pi / 4.0
            if delay < n:
                ir[input_side * 2 + 0, delay] += level * np.cos(angle)
                ir[input_side * 2 + 1, delay] += level * np.sin(angle)

    # late field: three bands with their own decay time, independent noise per path
    bands = [(None, 250.0, rt60 * 1.15), (250.0, 3500.0, rt60), (3500.0, None, rt60 * 0.5)]
    onset = np.clip((t - pre / sr - 0.02) / 0.06, 0.0, 1.0)  # the tail builds up after the first reflections
    for path in range(4):
        noise = rng.standard_normal(n)
        tail = np.zeros(n)
        for lo, hi, decay in bands:
            if lo is None:
                sos = signal.butter(2, hi, "lowpass", fs=sr, output="sos")
            elif hi is None:
                sos = signal.butter(2, lo, "highpass", fs=sr, output="sos")
            else:
                sos = signal.butter(2, [lo, hi], "bandpass", fs=sr, output="sos")
            tail += signal.sosfilt(sos, noise) * np.exp(-6.908 * t / decay)  # -60 dB at t = decay
        cross = path in (1, 2)  # LR / RL paths carry less energy than the same-side paths
        ir[path] += tail * onset * (0.55 if cross else 0.8) * 0.05
    ir[:, -int(0.05 * sr) :] *= np.linspace(1.0, 0.0, int(0.05 * sr))
    # normalise so that convolving a mono-compatible signal keeps roughly unity energy
    energy = np.sqrt(np.sum(ir[0] ** 2 + ir[1] ** 2 + ir[2] ** 2 + ir[3] ** 2) / 2.0)
    return (ir / energy).astype(np.float32)


def load_ir(path: str | Path, sr: int) -> np.ndarray:
    """Load a custom impulse response as true-stereo ``(4, n)``.

    Mono IR: same response on both sides. Stereo IR: L and R responses used as LL / RR (no
    cross feed). Four channels: LL, LR, RL, RR. The file is resampled to ``sr`` and
    energy-normalised like the built-in hall.
    """
    import soundfile as sf
    import soxr

    data, ir_sr = sf.read(str(path), dtype="float64", always_2d=True)
    if ir_sr != sr:
        data = soxr.resample(data, ir_sr, sr, quality="VHQ")
    data = data.T
    zeros = np.zeros_like(data[0])
    if data.shape[0] == 1:
        ir = np.stack([data[0], zeros, zeros, data[0]])
    elif data.shape[0] == 2:
        ir = np.stack([data[0], zeros, zeros, data[1]])
    elif data.shape[0] == 4:
        ir = data
    else:
        raise ValueError(f"Impulse response must have 1, 2 or 4 channels, got {data.shape[0]}")
    energy = np.sqrt(np.sum(ir**2) / 2.0)
    if energy <= 0:
        raise ValueError("Impulse response is silent")
    return (ir / energy).astype(np.float32)


def convolve_hall(stereo: np.ndarray, ir: np.ndarray) -> np.ndarray:
    """True-stereo convolution (partitioned FFT overlap-add); output keeps the input length."""
    n = stereo.shape[1]
    left = signal.oaconvolve(stereo[0], ir[0])[:n] + signal.oaconvolve(stereo[1], ir[2])[:n]
    right = signal.oaconvolve(stereo[0], ir[1])[:n] + signal.oaconvolve(stereo[1], ir[3])[:n]
    return np.stack([left, right]).astype(np.float32)
