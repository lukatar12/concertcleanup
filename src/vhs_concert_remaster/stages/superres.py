"""Stage 3 - per-stem bandwidth extension with AudioSR, chunked with crossfades to bound VRAM."""

from __future__ import annotations

import contextlib
import io
from typing import Callable

import numpy as np
from scipy import signal

from ..chunking import overlap_add_batched


def detect_cutoff(mono: np.ndarray, sr: int, percentile: float = 0.985) -> float:
    """Frequency below which ``percentile`` of the spectral magnitude lies (AudioSR's own heuristic)."""
    if not np.any(mono):
        return sr / 2
    freqs, _, spec = signal.stft(mono, sr, nperseg=2048, noverlap=1024)
    mag = np.abs(spec).mean(axis=1)
    cumulative = np.cumsum(mag) / (np.sum(mag) + 1e-12)
    return float(freqs[min(np.searchsorted(cumulative, percentile), len(freqs) - 1)])


def programme_bandwidth(mono: np.ndarray, sr: int, band_hz: float = 500.0, min_dynamic_db: float = 6.0) -> float:
    """Highest frequency of the recording that still carries music.

    A 500 Hz band counts as music when its level moves with the performance (95th minus 20th
    percentile of its frame energies); stationary tape hiss barely moves, so a band-limited tape
    with hiss up to 20 kHz is still measured at its real bandwidth. The spectral-energy percentile
    used by :func:`detect_cutoff` cannot tell a dark but full-band recording from a band-limited one.
    """
    limit = sr * 300
    if mono.size > limit:  # five minutes from the middle
        start = (mono.size - limit) // 2
        mono = mono[start : start + limit]
    if not np.any(mono):
        return sr / 2
    freqs, _, spec = signal.stft(mono, sr, nperseg=2048, noverlap=1024)
    power = np.abs(spec) ** 2
    top, misses = 1000.0, 0
    for low in np.arange(1000.0, sr / 2, band_hz):
        band = (freqs >= low) & (freqs < low + band_hz)
        if not band.any():
            break
        energy = 10 * np.log10(power[band].mean(axis=0) + 1e-20)
        loud = np.percentile(energy, 95)
        if loud - np.percentile(energy, 20) >= min_dynamic_db and loud > -110:
            top, misses = low + band_hz, 0
        else:
            misses += 1
            if misses >= 2:
                break
    return float(min(top, plateau_bandwidth(mono, sr) or top, cliff_bandwidth(mono, sr) or top, sr / 2))


def cliff_bandwidth(mono: np.ndarray, sr: int, drop_db: float = 11.0, depth_db: float = 30.0) -> float | None:
    """Where the spectrum falls off a cliff, or None if it never does.

    A low-bitrate codec or a telephone-grade channel leaves a sharp edge: within a third of an
    octave the level drops by ``drop_db`` or more, to at least ``depth_db`` below the 500-1500 Hz
    region, and what lies beyond is codec noise that still pulses with the music. Natural spectra
    roll off gradually and never trigger this.
    """
    limit = sr * 300
    if mono.size > limit:  # five minutes from the middle: no applause, no lead-in
        start = (mono.size - limit) // 2
        mono = mono[start : start + limit]
    freqs, psd = signal.welch(mono.astype(np.float64), sr, nperseg=8192)
    if not np.any(psd > 0):
        return None
    centres = 1000.0 * 2.0 ** (np.arange(0, 28) / 6.0)  # sixth-octave steps from 1 kHz
    centres = centres[centres * 2 ** (1 / 12) < sr / 2]
    level = np.array([10 * np.log10(psd[(freqs >= c / 2 ** (1 / 12)) & (freqs < c * 2 ** (1 / 12))].mean() + 1e-30) for c in centres])
    reference = 10 * np.log10(psd[(freqs >= 500.0) & (freqs < 1500.0)].mean() + 1e-30)
    for k in range(len(centres) - 2):
        if level[k + 2] < level[k] - drop_db and level[k + 2] < reference - depth_db and level[k] > reference - depth_db:
            return float(centres[k] * 2 ** (1 / 12))
    return None


def plateau_bandwidth(mono: np.ndarray, sr: int, margin_db: float = 6.0) -> float | None:
    """Where the music sinks into a flat noise floor, or None if the spectrum has no such floor.

    Music falls off with frequency; hiss and codec noise do not. If the top octave of the
    recording's spectrum is flat (within 4 dB per octave), that level is a noise plateau, and the
    music effectively ends where the spectrum last stands ``margin_db`` above it. Noise that is
    modulated by the music (MP3 artefacts, gain riding) passes the "moves with the performance"
    test of :func:`programme_bandwidth`, so this second look is needed for such recordings.
    """
    freqs, psd = signal.welch(mono.astype(np.float64), sr, nperseg=8192)
    level = 10 * np.log10(psd + 1e-30)
    alive = np.nonzero(level > level.max() - 75.0)[0]  # ignore the empty band above a low source sample rate
    if alive.size < 50:
        return None
    top = freqs[alive[-1]] * 0.95
    if top < 3000.0:
        return None
    octave = (freqs >= top / 2) & (freqs <= top)
    slope = np.polyfit(np.log2(freqs[octave]), level[octave], 1)[0]
    if slope < -4.0:  # still falling: that is music (or a filter skirt), not a floor
        return None
    plateau = float(np.median(level[octave]))
    smooth = np.convolve(level, np.ones(25) / 25, mode="same")
    above = np.nonzero((smooth > plateau + margin_db) & (freqs < top / 2) & (freqs > 200.0))[0]
    return float(freqs[above[-1]]) if above.size else None


def stem_bandwidth(mono: np.ndarray, sr: int, limit_hz: float, drop_db: float = 45.0) -> float:
    """Where a separated stem effectively stops: the highest 1/3-octave band that is still within
    ``drop_db`` of the stem's 200-800 Hz level, never above ``limit_hz`` (the recording's bandwidth).

    A separator hands out the weak upper bands of a dull recording unevenly, so a stem can be almost
    empty well below the recording's own bandwidth; that hollow region is what AudioSR should fill.
    """
    if not np.any(mono):
        return float(limit_hz)
    freqs, psd = signal.welch(mono, sr, nperseg=16384)
    centres = 1000.0 * 2.0 ** (np.arange(-7, 14) / 3.0)
    centres = centres[centres <= limit_hz]
    level = np.array([10 * np.log10(psd[(freqs >= c / 2 ** (1 / 6)) & (freqs < c * 2 ** (1 / 6))].sum() + 1e-30) for c in centres])
    anchor = level[(centres > 200.0) & (centres < 800.0)].mean()
    alive = np.nonzero(level >= anchor - drop_db)[0]
    if alive.size and alive[-1] == len(centres) - 1:
        return float(limit_hz)  # still going at the recording's own limit
    top = centres[alive[-1]] * 2 ** (1 / 6) if alive.size else 2000.0
    return float(np.clip(top, 2000.0, limit_hz))


def natural_high_gain(dry: np.ndarray, generated_high: np.ndarray, sr: int, crossover_hz: float, margin_db: float = 1.0) -> float:
    """Gain (<= 1) that keeps a generated high band from being brighter than the music below it implies.

    AudioSR tends to write its new band too loud. The level of the real octave just below the
    crossover and the reference orchestral tilt say how loud the octave above should be; if the
    generated octave exceeds that (plus ``margin_db``) it is turned down to it. It is never boosted.
    """
    from .cleanup import REFERENCE_TILT

    freqs, below = signal.welch(dry.astype(np.float64), sr, nperseg=8192)
    _, above = signal.welch(generated_high.astype(np.float64), sr, nperseg=8192)
    lo, hi = crossover_hz / 2.0, min(crossover_hz * 2.0, sr / 2 * 0.95)
    level_below = 10 * np.log10(below[(freqs >= lo) & (freqs < crossover_hz)].sum() + 1e-30)
    level_above = 10 * np.log10(above[(freqs >= crossover_hz) & (freqs < hi)].sum() + 1e-30)
    ref_f, ref_db = np.array(REFERENCE_TILT).T
    tilt = lambda f: float(np.interp(np.log2(f), np.log2(ref_f), ref_db))  # noqa: E731
    expected = level_below + tilt(np.sqrt(crossover_hz * hi)) - tilt(np.sqrt(lo * crossover_hz))
    return float(10 ** (min(0.0, expected + margin_db - level_above) / 20.0))


def even_high_gain(
    dry: np.ndarray, generated_high: np.ndarray, sr: int, crossover_hz: float, margin_db: float = 1.0,
    window_s: float = 1.0, floor_db: float = -30.0,
) -> np.ndarray:  # fmt: skip
    """Per-sample gain (<= 1) that keeps the generated band in step with the music under it, moment by moment.

    AudioSR works on ten-second chunks and decides afresh in each how much to write, so one passage
    comes out brilliant and the next dull, and a quiet passage can get as much "air" as a loud one.
    Here the level of the real octave just below the crossover is followed through the recording
    (``window_s`` averages); the generated octave above may be as loud as the reference tilt implies
    for that moment, plus ``margin_db``, and is turned down wherever it exceeds it. It is never boosted.
    """
    from scipy import ndimage

    from .cleanup import REFERENCE_TILT

    lo, hi = crossover_hz / 2.0, min(crossover_hz * 2.0, sr / 2 * 0.95)
    if hi <= crossover_hz * 1.05 or dry.size < sr // 2:
        return np.ones(dry.size)
    hop = 1024
    frames = -(-dry.size // hop)

    def band_power(x: np.ndarray, f1: float, f2: float) -> np.ndarray:
        sos = signal.butter(4, [f1, f2], "bandpass", fs=sr, output="sos")
        y = signal.sosfilt(sos, x.astype(np.float64)) ** 2
        y = np.pad(y, (0, frames * hop - y.size)).reshape(frames, hop).mean(axis=1)
        # the running mean can round to just below zero in digital silence, and the logarithm of that is not a number
        return np.maximum(ndimage.uniform_filter1d(y, max(1, int(round(window_s * sr / hop))), mode="nearest"), 0.0)

    below, above = band_power(dry, lo, crossover_hz), band_power(generated_high, crossover_hz, hi)
    ref_f, ref_db = np.array(REFERENCE_TILT).T
    tilt = lambda f: float(np.interp(np.log2(f), np.log2(ref_f), ref_db))  # noqa: E731
    expected = 10 * np.log10(below + 1e-30) + tilt(np.sqrt(crossover_hz * hi)) - tilt(np.sqrt(lo * crossover_hz))
    gain_db = np.clip(expected + margin_db - 10 * np.log10(above + 1e-30), floor_db, 0.0)
    gain_db[above < 1e-14] = 0.0  # nothing was generated there
    gain_db = ndimage.gaussian_filter1d(gain_db, max(0.25 * sr / hop, 1.0), mode="nearest")  # no audible gain steps
    centres = (np.arange(frames) + 0.5) * hop
    return 10 ** (np.interp(np.arange(dry.size), centres, np.nan_to_num(gain_db, nan=0.0)) / 20.0)


def splice_bands(
    dry: np.ndarray, wet: np.ndarray, sr: int, crossover_hz: float, tame: bool = False, ceiling_hz: float | None = None,
) -> np.ndarray:  # fmt: skip
    """Keep the original recording below ``crossover_hz`` and take only the generated band above it.

    A linear-phase FIR low-pass and its exact complement are used, so the two bands sum back to
    the input when ``wet == dry`` and the real recording is never replaced by generated audio.
    ``tame`` holds the generated band to the level the music below implies, for the recording as a
    whole and moment by moment. ``ceiling_hz`` stops the generated band there (nothing new above it).
    """
    crossover_hz = float(np.clip(crossover_hz, 500.0, sr / 2 - 1000.0))
    taps = signal.firwin(1023, crossover_hz, fs=sr)
    low_dry = signal.oaconvolve(dry.astype(np.float64), taps, mode="same")
    high_wet = wet.astype(np.float64) - signal.oaconvolve(wet.astype(np.float64), taps, mode="same")
    if ceiling_hz and ceiling_hz < sr / 2 - 1000.0:
        if ceiling_hz <= crossover_hz + 200.0:
            high_wet[:] = 0.0  # the ceiling is at or below where the recording ends: nothing to add
        else:
            high_wet = signal.oaconvolve(high_wet, signal.firwin(1023, float(ceiling_hz), fs=sr), mode="same")
    if tame:
        high_wet *= even_high_gain(dry, high_wet, sr, crossover_hz)  # moment by moment first
        high_wet *= natural_high_gain(dry, high_wet, sr, crossover_hz)  # then whatever is still too bright overall
    return (low_dry + high_wet).astype(np.float32)


class SuperResolver:
    """AudioSR (latent diffusion, 48 kHz output). Loads ~6 GB of weights on first use."""

    def __init__(self, device: str = "auto", steps: int = 50, guidance: float = 3.5, seed: int = 42, batch: int = 2):
        import torch

        self._torch = torch
        self.steps, self.guidance, self.seed = steps, guidance, seed
        # Chunks diffused together. One chunk at a time leaves the GPU half idle (the sampler's Python
        # overhead dominates); a batch keeps it busy. Halved automatically if the GPU runs out of memory.
        self.batch = max(1, int(batch))
        # On Windows the driver does not fail when VRAM is full: it silently spills into shared system
        # memory, which is many times slower. So the batch is sized to stay inside the card instead.
        # Measured on a 16 GB card: 8.2 GB reserved with one chunk, 10.5 GB with two (1.7x faster),
        # 16.9 GB with four (spills, slower than one).
        self.vram_budget = None
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            self.vram_budget = 0.82 * total
            if free < 11.5 * 2**30:  # something else is using the card: two chunks would not fit
                self.batch = 1
        torch_device = {"auto": "auto", "mlx": "mps"}.get(device, device)
        # AudioSR's checkpoint is a full training checkpoint; PyTorch >= 2.6 refuses those unless
        # weights_only is disabled. The file comes from the author's Hugging Face repository.
        original_load = torch.load

        def trusted_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return original_load(*args, **kwargs)

        torch.load = trusted_load
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                import audiosr

                self._audiosr = audiosr
                self.model = audiosr.build_model(model_name="basic", device=torch_device)
        finally:
            torch.load = original_load
        self._model_bytes = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0

    def _prepare(self, chunk: np.ndarray):
        """AudioSR's input features for one chunk, or None when it cannot process the chunk.

        AudioSR "gives up" on a chunk with almost no spectral content by setting its cutoff to the
        Nyquist frequency, and its own low-pass filter design then raises. Such a chunk has nothing
        to extend anyway, so it is passed through unchanged.
        """
        from audiosr.pipeline import make_batch_for_super_resolution

        sink = io.StringIO()
        try:
            with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink), self._torch.no_grad():
                return make_batch_for_super_resolution(None, waveform=chunk.astype(np.float32))
        except (ValueError, AssertionError, FloatingPointError):
            return None

    def _generate(self, batches: list) -> list[np.ndarray]:
        """One diffusion run over several prepared chunks; returns raw model output per chunk."""
        torch = self._torch
        chunks = batches
        sink = io.StringIO()  # AudioSR prints per-chunk progress bars; the pipeline reports progress itself
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink), torch.no_grad():
            batch, duration = dict(batches[0][0]), batches[0][1]
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    batch[key] = torch.cat([b[0][key] for b in batches], dim=0)
            out = self.model.generate_batch(
                batch, unconditional_guidance_scale=self.guidance, ddim_steps=self.steps, duration=duration
            )
        out = np.asarray(out.cpu() if hasattr(out, "cpu") else out, dtype=np.float32)
        return [out[k].reshape(-1) for k in range(len(chunks))]

    def _chunks(self, chunks: list[np.ndarray]) -> list[np.ndarray]:
        """Super-resolve mono chunks ``(1, n)`` at 48 kHz together; each result is level-matched to its input."""
        results: list[np.ndarray | None] = [None] * len(chunks)
        active, prepared = [], {}
        for k, chunk in enumerate(chunks):
            rms = float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2)))
            if rms < 1e-4 or chunk.shape[-1] < 4800:  # silence, or too short for the model's feature extraction
                results[k] = chunk
                continue
            prepared[k] = self._prepare(chunk)
            if prepared[k] is None:
                results[k] = chunk
            else:
                active.append(k)
        position = 0
        while position < len(active):
            group = active[position : position + self.batch]
            try:
                if self.vram_budget:
                    self._torch.cuda.reset_peak_memory_stats()
                outputs = self._generate([prepared[k] for k in group])
                if self.vram_budget and self.batch > 1 and len(group) == self.batch:
                    # per-chunk cost measured on this run decides how many chunks fit from now on
                    base = self._model_bytes
                    per_chunk = max(self._torch.cuda.max_memory_reserved() - base, 1) / len(group)
                    fits = int((self.vram_budget - base) // per_chunk)
                    self.batch = max(1, min(self.batch, fits))
            except RuntimeError as exc:
                # out of GPU memory: halve the batch and retry (the setting sticks for the rest of the run)
                if "out of memory" not in str(exc).lower() or self.batch == 1:
                    raise
                self.batch = max(1, self.batch // 2)
                if self._torch.cuda.is_available():
                    self._torch.cuda.empty_cache()
                continue
            for k, out in zip(group, outputs):
                chunk = chunks[k]
                n = chunk.shape[-1]
                out = out[:n] if out.size >= n else np.pad(out, (0, n - out.size))
                if not np.all(np.isfinite(out)):
                    results[k] = chunk
                    continue
                # AudioSR normalises its input, so restore the level by least squares against the input
                gain = float(np.dot(out, chunk[0]) / (np.dot(out, out) + 1e-12))
                if gain <= 0:  # no usable correlation: fall back to RMS matching
                    rms_in = float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2)))
                    gain = rms_in / (float(np.sqrt(np.mean(out.astype(np.float64) ** 2))) + 1e-12)
                results[k] = (out * gain)[None, :]
            position += len(group)
        return results

    def enhance(
        self,
        mono: np.ndarray,
        sr: int = 48000,
        chunk_s: float = 10.24,
        overlap_s: float = 0.64,
        cutoff_hz: float | None = None,
        progress: Callable[[float], None] | None = None,
        ceiling_hz: float | None = None,
    ) -> np.ndarray:
        """Fully-wet super-resolved version of ``mono`` (n,), with the original kept below its cutoff."""
        if sr != 48000:
            raise ValueError("AudioSR works at 48 kHz")
        # Seed like audiosr.seed_everything, but without its cudnn.benchmark=True: with benchmarking on,
        # cuDNN re-tunes the large VAE/vocoder convolutions on every chunk (about 30 s each here).
        import random

        torch = self._torch
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(self.seed)
        benchmark = torch.backends.cudnn.benchmark
        torch.backends.cudnn.benchmark = False
        try:
            wet = overlap_add_batched(
                mono[None, :], self._chunks, int(chunk_s * sr), int(overlap_s * sr), self.batch, progress
            )[0]
        finally:
            torch.backends.cudnn.benchmark = benchmark
        cutoff = cutoff_hz or programme_bandwidth(mono, sr)
        return splice_bands(mono, wet, sr, cutoff, tame=True, ceiling_hz=ceiling_hz)

    def close(self) -> None:
        self.model = None
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


def blend(dry: np.ndarray, wet: np.ndarray, amount: float) -> np.ndarray:
    """Per-stem wet/dry: 0 = untouched stem, 1 = fully super-resolved."""
    amount = float(np.clip(amount, 0.0, 1.0))
    return (dry * (1.0 - amount) + wet * amount).astype(np.float32)
