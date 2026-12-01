"""Reference recording: fit a clean recording of the same music to a damaged performance.

When a clean recording of (part of) the same piece exists, typically the orchestral accompaniment
on its own, it can stand in for what the damaged recording lost, the way a reference photograph
guides the restoration of an old print. It was played at another tempo and tuned to another pitch,
so it is

1. aligned to the performance by dynamic time warping of pitch content (rests matched to rests),
   then nudged window by window so note onsets coincide,
2. time-warped along that alignment and re-tuned (Rubber Band, through pedalboard), and
3. level-matched to what it replaces.

Everything here is conventional signal processing: nothing is generated.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

_SR, _HOP = 22050, 1024


@dataclass
class Fit:
    ref_times: np.ndarray  # monotonic anchors: time in the reference recording ...
    target_times: np.ndarray  # ... and the time in the performance where the same music sounds
    confidence: float  # mean similarity of pitch content along the alignment, 0..1
    tempo_ratio: float  # performance duration / reference duration over the aligned span
    cents: float  # how far the reference must be re-tuned to match the performance

    def to_ref(self, target_t: np.ndarray) -> np.ndarray:
        return np.interp(target_t, self.target_times, self.ref_times)


def _features(audio: np.ndarray, fps_hop: int) -> tuple[np.ndarray, np.ndarray]:
    """13-dimensional frames: pitch-class profile scaled by activity, plus a "silence" dimension."""
    import librosa

    chroma = librosa.feature.chroma_stft(y=audio, sr=_SR, n_fft=8192, hop_length=fps_hop, norm=None)
    fps = _SR / fps_hop
    width = max(3, int(round(0.25 * fps)) | 1)
    smooth = signal.convolve(chroma, np.ones((1, width)) / width, mode="same")
    smooth = np.log1p(10.0 * smooth / (smooth.max() + 1e-12))
    norm = np.linalg.norm(smooth, axis=0, keepdims=True)
    unit = np.divide(smooth, norm, out=np.zeros_like(smooth), where=norm > 1e-9)
    energy = signal.convolve(chroma.sum(axis=0), np.ones(5) / 5, mode="same")
    active = np.clip(energy / (0.1 * np.percentile(energy, 90) + 1e-12), 0.0, 1.0)[None, :]
    return np.concatenate([unit * active, np.sqrt(1.0 - active**2)], axis=0), energy


def tuning_cents(audio: np.ndarray, sr: int) -> float:
    """Deviation of the recording's tuning from A = 440 Hz, in cents."""
    import librosa

    y = librosa.resample(np.asarray(audio, dtype=np.float32), orig_sr=sr, target_sr=_SR) if sr != _SR else audio
    return float(100.0 * librosa.estimate_tuning(y=y[: _SR * 400], sr=_SR))


def align(reference: np.ndarray, target: np.ndarray, sr_ref: int, sr_target: int, span: tuple[float, float] | None = None) -> Fit:
    """Align a mono ``reference`` recording to the mono ``target`` (the performance, ideally with
    whatever the reference does not contain removed). ``span`` limits the target to its music."""
    import librosa

    ref = librosa.resample(np.asarray(reference, dtype=np.float32), orig_sr=sr_ref, target_sr=_SR)
    tgt = librosa.resample(np.asarray(target, dtype=np.float32), orig_sr=sr_target, target_sr=_SR)
    start_s, end_s = span if span else (0.0, tgt.size / _SR)
    hop = _HOP
    while ((end_s - start_s) * _SR / hop) * (ref.size / hop) > 9e7:
        hop *= 2
    fps = _SR / hop
    r, _ = _features(ref, hop)
    t_all, _ = _features(tgt, hop)
    a0, a1 = int(start_s * fps), min(int(np.ceil(end_s * fps)), t_all.shape[1])
    t = t_all[:, a0:a1]
    steps = np.array([[1, 1], [1, 2], [2, 1]])
    _, path = librosa.sequence.dtw(C=1.0 - (r.T @ t), step_sizes_sigma=steps, weights_mul=np.array([2.0, 3.0, 3.0]))
    path = path[::-1]  # (reference frame, target frame)
    confidence = float(np.mean(np.sum(r[:, path[:, 0]] * t[:, path[:, 1]], axis=0)))
    ref_frames = np.unique(path[:, 0])
    tgt_frames = np.maximum.accumulate(np.array([np.median(path[path[:, 0] == f, 1]) for f in ref_frames], dtype=np.float64))
    ref_times, target_times = ref_frames / fps, (tgt_frames + a0) / fps
    target_times = _refine(ref, tgt, ref_times, target_times)
    ratio = (target_times[-1] - target_times[0]) / max(ref_times[-1] - ref_times[0], 1e-6)
    cents = tuning_cents(tgt, _SR) - tuning_cents(ref, _SR)
    return Fit(ref_times, target_times, confidence, float(ratio), float(cents))


_ENV_FPS = 200.0


def _loudness_contour(audio: np.ndarray) -> np.ndarray:
    """Band-limited loudness contour (150-2500 Hz, 30 ms smoothing) at 200 frames per second.

    On a badly degraded recording this follows the phrasing far more dependably than note-onset
    strength does: noise and codec artefacts blur individual attacks but not the rise and fall of
    the playing.
    """
    from scipy import ndimage

    band = signal.sosfilt(signal.butter(2, [150.0, 2500.0], "bandpass", fs=_SR, output="sos"), audio)
    env = ndimage.uniform_filter1d(np.abs(band), int(0.03 * _SR))
    return env[:: int(_SR / _ENV_FPS)]


def _refine(
    ref: np.ndarray, tgt: np.ndarray, ref_times: np.ndarray, target_times: np.ndarray,
    window_s: float = 10.0, search_s: float = 0.4, passes: int = 2,
) -> np.ndarray:  # fmt: skip
    """Shift the coarse alignment, window by window, to where the two loudness contours coincide."""
    fps = _SR / int(_SR / _ENV_FPS)
    env_ref, env_tgt = _loudness_contour(ref), _loudness_contour(tgt)
    grid = np.arange(env_tgt.size) / fps
    lag_max = int(search_s * fps)
    for _ in range(passes):
        warped = np.interp(np.interp(grid, target_times, ref_times, left=-1.0, right=-1.0) * fps, np.arange(env_ref.size), env_ref, left=0.0, right=0.0)
        centres = np.arange(target_times[0], target_times[-1] + window_s, window_s / 2)
        best = np.full(len(centres), np.nan)
        for i, centre in enumerate(centres):
            lo, hi = int(max(centre - window_s, 0) * fps), int(min(centre + window_s, grid[-1]) * fps)
            if hi - lo < 4 * lag_max:
                continue
            a, b = env_tgt[lo:hi] - env_tgt[lo:hi].mean(), warped[lo:hi] - warped[lo:hi].mean()
            if np.std(a) < 1e-7 or np.std(b) < 1e-7:
                continue
            scores = np.array([np.dot(a[max(k, 0) : len(a) + min(k, 0)], b[max(-k, 0) : len(b) + min(-k, 0)]) for k in range(-lag_max, lag_max + 1)])
            scores /= np.linalg.norm(a) * np.linalg.norm(b) + 1e-12
            k = int(np.argmax(scores))
            if scores[k] > 0.5 and abs(k - lag_max) < lag_max:  # a confident peak that is not pinned to the search limit
                best[i] = (k - lag_max) / fps  # the warped reference must move later by this much
        if np.all(np.isnan(best)):
            break
        filled = np.interp(np.arange(len(best)), np.nonzero(~np.isnan(best))[0], best[~np.isnan(best)])
        padded = np.pad(filled, 1, mode="edge")
        smooth = np.array([np.median(padded[k : k + 3]) for k in range(len(filled))])
        target_times = np.maximum.accumulate(target_times + np.interp(target_times, centres, smooth))
    return target_times


def warp(audio: np.ndarray, sr: int, fit: Fit, target_frames: int, segment_s: float = 6.0) -> np.ndarray:
    """Time-warp ``audio`` (channels, samples) onto the performance's timeline and re-tune it.

    The recording is cut where the music allows (every few seconds), each piece is stretched by its
    own constant factor to land exactly where the alignment says, and the pieces are crossfaded.
    Output has ``target_frames`` samples at ``sr``; it is silent outside the aligned span.
    """
    from pedalboard import time_stretch

    out = np.zeros((audio.shape[0], target_frames), dtype=np.float32)
    weight = np.zeros(target_frames, dtype=np.float32)
    fade = int(0.03 * sr)
    if len(fit.target_times) < 0.5 * (fit.target_times[-1] - fit.target_times[0]):
        edges = fit.target_times  # a steady map (see `steady`): one uniform stretch between each pair of anchors
    else:
        edges = np.arange(fit.target_times[0], fit.target_times[-1], segment_s)
        edges = np.append(edges, fit.target_times[-1])
    semitones = fit.cents / 100.0
    for t0, t1 in zip(edges[:-1], edges[1:]):
        r0, r1 = fit.to_ref(np.array([t0, t1]))
        a, b = int(r0 * sr) - fade, int(r1 * sr) + fade
        piece = audio[:, max(a, 0) : min(b, audio.shape[1])]
        want = int(round((t1 - t0) * sr)) + 2 * fade
        if piece.shape[1] < 64 or want < 64:
            continue
        if not np.any(piece):
            continue  # silence stays silence
        factor = piece.shape[1] / want  # > 1 plays the reference faster
        stretched = time_stretch(np.ascontiguousarray(piece, dtype=np.float32), float(sr), stretch_factor=float(factor),
                                 pitch_shift_in_semitones=float(semitones), high_quality=True)  # fmt: skip
        if stretched.shape[1] >= want:
            stretched = stretched[:, :want]
        else:
            stretched = np.pad(stretched, ((0, 0), (0, want - stretched.shape[1])))
        window = np.ones(want, dtype=np.float32)
        ramp = (0.5 - 0.5 * np.cos(np.pi * (np.arange(2 * fade) + 0.5) / (2 * fade))).astype(np.float32)
        window[: 2 * fade], window[-2 * fade :] = ramp, ramp[::-1]
        start = int(round(t0 * sr)) - fade
        lo, hi = max(start, 0), min(start + want, target_frames)
        if hi <= lo:
            continue
        out[:, lo:hi] += stretched[:, lo - start : hi - start] * window[lo - start : hi - start]
        weight[lo:hi] += window[lo - start : hi - start]
    return out / np.maximum(weight, 1.0)[None, :]


def match_level(reference: np.ndarray, target: np.ndarray, sr: int, lo: float = 150.0, hi: float = 2500.0) -> float:
    """Gain that brings the warped reference to the level of what it replaces, judged where both play."""
    sos = signal.butter(4, [lo, hi], "bandpass", fs=sr, output="sos")
    r = signal.sosfilt(sos, reference.mean(axis=0) if reference.ndim == 2 else reference)
    t = signal.sosfilt(sos, target.mean(axis=0) if target.ndim == 2 else target)
    n = int(0.5 * sr)
    k = min(len(r), len(t)) // n
    er = np.sqrt((r[: k * n] ** 2).reshape(k, n).mean(axis=1))
    et = np.sqrt((t[: k * n] ** 2).reshape(k, n).mean(axis=1))
    both = (er > 0.1 * np.percentile(er, 90)) & (et > 0.1 * np.percentile(et, 90))
    if both.sum() < 10:
        return 1.0
    return float(np.median(et[both] / (er[both] + 1e-12)))


def local_match(warped: np.ndarray, target: np.ndarray, sr: int, window_s: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """Per window: (centre time, similarity of pitch content between the warped reference and the target).

    Windows in which the reference is silent get NaN: there is nothing to judge, and nothing to add.
    """
    import librosa

    hop = 2048
    def chroma(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        y = librosa.resample(np.asarray(y, dtype=np.float32), orig_sr=sr, target_sr=_SR)
        c = librosa.feature.chroma_stft(y=y, sr=_SR, n_fft=8192, hop_length=hop, norm=None)
        return c / (np.linalg.norm(c, axis=0, keepdims=True) + 1e-9), c.sum(axis=0)

    cw, ew = chroma(warped)
    ct, _ = chroma(target)
    n = min(cw.shape[1], ct.shape[1])
    sim = np.sum(cw[:, :n] * ct[:, :n], axis=0)
    playing = ew[:n] > 0.05 * np.percentile(ew, 90)
    fps = _SR / hop
    step = int(window_s * fps)
    centres, values = [], []
    for a in range(0, n, step):
        sel = playing[a : a + step]
        centres.append((a + step / 2) / fps)
        values.append(float(np.median(sim[a : a + step][sel])) if sel.sum() > step // 6 else np.nan)
    return np.array(centres), np.array(values)


def gate(centres: np.ndarray, match: np.ndarray, frames: int, sr: int, threshold: float = 0.65, ramp_s: float = 1.0) -> tuple[np.ndarray, float]:
    """Gain curve (0..1 per sample) that lets the reference through only where it matches, plus the
    share of its playing time that passed. Transitions are ``ramp_s`` long so nothing switches abruptly."""
    ok = np.where(np.isnan(match), 1.0, (match >= threshold).astype(float))  # silent windows cost nothing either way
    judged = ~np.isnan(match)
    share = float(np.mean(match[judged] >= threshold)) if judged.any() else 0.0
    t = np.arange(frames) / sr
    idx = np.clip(np.searchsorted(centres, t, side="left"), 0, len(centres) - 1)
    nearest = np.where(np.abs(centres[np.clip(idx - 1, 0, None)] - t) < np.abs(centres[idx] - t), np.clip(idx - 1, 0, None), idx)
    curve = ok[nearest]
    width = max(int(ramp_s * sr), 1)
    kernel = np.hanning(width + 2)[1:-1]
    # FFT-based: a direct convolution of a whole recording with a one-second kernel takes many minutes
    smooth = signal.oaconvolve(curve, kernel / kernel.sum(), mode="same")
    return np.clip(smooth, 0.0, 1.0).astype(np.float32), share


def steady(fit: Fit, reference: np.ndarray, sr: int, smooth_s: float = 2.5, step_s: float = 2.0, min_gap_s: float = 1.0) -> Fit:
    """Turn a frame-by-frame alignment into a smooth tempo map.

    Following every wiggle of an alignment makes the warped recording audibly lurch: its speed
    changed by 12% on average from one stretch to the next. Two performances do differ in tempo,
    though, so a single fixed tempo leaves them out of step. Here the reference is divided into
    phrases (stretches of playing separated by silence); within a phrase the alignment's deviation
    from the overall tempo is smoothed with a Gaussian of ``smooth_s`` seconds, so the tempo can
    only drift over several seconds, the way a player's does. Phrases too short for that get the
    overall tempo. Timing may jump between phrases, where the reference is silent anyway.
    The result has an anchor every ``step_s`` seconds; :func:`warp` stretches uniformly between anchors.
    """
    import librosa
    from scipy import ndimage

    ref = librosa.resample(np.asarray(reference, dtype=np.float32), orig_sr=sr, target_sr=_SR) if sr != _SR else reference
    env = _loudness_contour(ref)
    fps = _SR / int(_SR / _ENV_FPS)
    idx = np.flatnonzero(env > 0.03 * np.percentile(env, 90))
    if idx.size == 0:
        return fit
    breaks = np.flatnonzero(np.diff(idx) > int(min_gap_s * fps))  # shorter gaps (a breath) do not split a phrase
    starts = np.concatenate([[idx[0]], idx[breaks + 1]]) / fps
    ends = np.concatenate([idx[breaks], [idx[-1]]]) / fps
    phrases = [(a, b) for a, b in zip(starts, ends) if b - a >= 0.5 and ((fit.ref_times >= a) & (fit.ref_times <= b)).sum() >= 4]
    if not phrases:
        return fit
    # overall tempo (performance seconds per reference second), from the phrases long enough to tell
    slopes, lengths = [], []
    for a, b in phrases:
        sel = (fit.ref_times >= a) & (fit.ref_times <= b)
        if b - a >= 8.0:
            slopes.append(np.polyfit(fit.ref_times[sel], fit.target_times[sel], 1)[0])
            lengths.append(b - a)
    tempo = float(np.average(slopes, weights=lengths)) if slopes else fit.tempo_ratio
    grid_step = 0.1
    knots_r: list[float] = []
    knots_t: list[float] = []
    for a, b in phrases:
        sel = (fit.ref_times >= a) & (fit.ref_times <= b)
        r, t = fit.ref_times[sel], fit.target_times[sel]
        knots = np.linspace(a, b, max(2, int(np.ceil((b - a) / step_s)) + 1))
        if b - a < 3.0 * smooth_s:
            values = tempo * knots + np.median(t - tempo * r)  # too short to hear a tempo of its own
        else:
            grid = np.arange(a, b + grid_step, grid_step)
            deviation = np.interp(grid, r, t - tempo * r)
            deviation = ndimage.gaussian_filter1d(deviation, smooth_s / grid_step, mode="nearest")
            values = tempo * knots + np.interp(knots, grid, deviation)
        # no stretch may run more than 30% off the overall tempo: such extremes are alignment
        # errors, not playing, and they are what makes a warped recording sound seasick
        slopes = np.clip(np.diff(values) / np.diff(knots), tempo / 1.3, tempo * 1.3)
        rebuilt = values[0] + np.concatenate([[0.0], np.cumsum(slopes * np.diff(knots))])
        values = rebuilt + np.median(values - rebuilt)
        if knots_t and values[0] <= knots_t[-1]:  # never let a phrase start before the previous one ended
            values = values + (knots_t[-1] - values[0] + 1e-3)
        knots_r.extend(knots.tolist())
        knots_t.extend(values.tolist())
    r, t = np.array(knots_r), np.array(knots_t)
    return Fit(r, t, fit.confidence, float((t[-1] - t[0]) / max(r[-1] - r[0], 1e-6)), fit.cents)
