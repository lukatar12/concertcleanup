"""Score-informed separation: use the written notes to decide which instrument a sound belongs to.

A neural separator hears timbre. It cannot tell the violas from the violins of the same section, so
it hands most of a string section to one stem. The score can: at every moment it says which pitches
each instrument plays. This module

1. reads a score (a MIDI file, one track per instrument),
2. aligns it to the recording (a performance never keeps the score's tempo) by dynamic time warping
   of pitch-class profiles, and
3. turns each instrument's aligned notes into a time-frequency mask (fundamental + harmonics), which
   is used to divide a section stem among its instruments.

The section stem itself still comes from the separator; the score only decides how it is shared out.
Whatever the score does not account for stays in the section's remainder, so nothing is lost.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import signal

# General MIDI program -> stem name (programs are 0-based).
_GM_PROGRAMS = {
    **dict.fromkeys(range(0, 8), "piano"), 40: "violins", 41: "violas", 42: "cellos", 43: "basses",
    44: "strings", 45: "strings", 48: "strings", 49: "strings", 50: "strings", 51: "strings",
    46: "harp", 47: "timpani", 56: "trumpets", 57: "trombones", 58: "tuba", 59: "trumpets",
    60: "horns", 61: "trumpets", 68: "oboes", 69: "oboes", 70: "bassoons", 71: "clarinets",
    72: "flutes", 73: "flutes",
}  # fmt: skip
# Track-name patterns (checked before the program number: names are more reliable in exported scores).
_NAME_PATTERNS = (
    (r"viol(a|e)\b|viola|bratsche", "violas"), (r"violonc|cello|\bvc\b|\bvlc\b", "cellos"),
    (r"contrab|double ?bass|kontrab|\bcb\b|\bdb\b|bass(es)?\b(?! ?clar| ?drum|oon| ?tromb)", "basses"),
    (r"\b(2nd|second|ii|zweite)\s+viol(in|ino)", "violins2"), (r"\b(1st|first|i|erste)\s+viol(in|ino)", "violins1"),
    (r"(violin|violino|geige|\bvln?)\w*[\s._-]*(ii|2|second[oa]?|zweite)\b", "violins2"),
    (r"(violin|violino|geige|\bvln?)\w*[\s._-]*(i|1|first|prim[oa]|erste)\b", "violins1"),
    (r"violin|violino|geige|\bvln?\b", "violins"), (r"piccolo|flut|flöte|flaut", "flutes"), (r"oboe|hautb|cor anglais|english horn", "oboes"),
    (r"clarinet|klarinett", "clarinets"), (r"bassoon|fagott|basson", "bassoons"), (r"horn|corno|cor\b", "horns"),
    (r"trumpet|tromba|trompet", "trumpets"), (r"trombone|posaune", "trombones"), (r"tuba", "tuba"),
    (r"timpani|pauken|kettle", "timpani"), (r"harp|arpa|harfe", "harp"),
    (r"piano|klavier|cembalo|harpsichord|clavier|pianoforte", "piano"),
)  # fmt: skip


@dataclass
class Part:
    name: str
    stem: str | None  # stem of the preset this part feeds, None when it could not be identified
    notes: np.ndarray  # (n, 3): start s, end s, MIDI pitch - in score time


@dataclass
class Score:
    path: Path
    parts: list[Part]
    duration: float

    def stems(self) -> dict[str, np.ndarray]:
        """Notes per stem (several parts can feed one stem, e.g. Violin I and II)."""
        out: dict[str, list[np.ndarray]] = {}
        for part in self.parts:
            if part.stem and len(part.notes):
                out.setdefault(part.stem, []).append(part.notes)
        return {stem: np.concatenate(chunks) for stem, chunks in out.items()}


def stem_for(name: str, program: int, is_drum: bool = False) -> str | None:
    if is_drum:
        return None
    lowered = name.lower()
    for pattern, stem in _NAME_PATTERNS:
        if re.search(pattern, lowered):
            return stem
    return _GM_PROGRAMS.get(int(program))


def load_score(path: str | Path) -> Score:
    """Read a MIDI score. Each track becomes a part; its instrument is taken from the track name, then the program."""
    import pretty_midi

    path = Path(path)
    if path.suffix.lower() not in (".mid", ".midi"):
        raise ValueError(
            f"{path.name}: the score must be a MIDI file (.mid). Notation programs such as MuseScore export one "
            "from MusicXML or their own format; a PDF or a scan has to be converted to notation first."
        )
    try:
        midi = pretty_midi.PrettyMIDI(str(path))
    except Exception as exc:
        raise ValueError(f"Could not read the score {path.name}: {exc}") from exc
    parts = []
    for instrument in midi.instruments:
        notes = np.array([(n.start, n.end, n.pitch) for n in instrument.notes], dtype=np.float64).reshape(-1, 3)
        parts.append(Part(instrument.name.strip() or pretty_midi.program_to_instrument_name(instrument.program),
                          stem_for(instrument.name, instrument.program, instrument.is_drum), notes))  # fmt: skip
    if not any(len(p.notes) for p in parts):
        raise ValueError(f"{path.name} contains no notes.")
    return Score(path, parts, float(midi.get_end_time()))


# ---- alignment -------------------------------------------------------------------------------

_ALIGN_SR, _ALIGN_HOP = 22050, 1024  # about 21.5 frames per second (halved for long recordings)


def _score_chroma(score: Score, frames: int, fps: float) -> np.ndarray:
    chroma = np.zeros((12, frames))
    for part in score.parts:
        for start, end, pitch in part.notes:
            a, b = int(start * fps), max(int(end * fps), int(start * fps) + 1)
            chroma[int(pitch) % 12, a : min(b, frames)] += 1.0
    return chroma


@dataclass
class Alignment:
    score_times: np.ndarray  # monotonic anchors: score time ...
    audio_times: np.ndarray  # ... and the audio time where it is played
    confidence: float  # mean similarity of score and audio pitch content along the alignment, 0..1
    tempo_ratio: float  # audio duration / score duration over the aligned span
    score_span: tuple[float, float] = (0.0, float("inf"))  # the part of the score that the recording plays

    def to_audio(self, t: np.ndarray) -> np.ndarray:
        return np.interp(t, self.score_times, self.audio_times)


def music_span(audio: np.ndarray, sr: int, min_noise_s: float = 8.0) -> tuple[float, float]:
    """Start and end (seconds) of the music in a recording, leaving out applause at either end.

    Applause is noise: inside narrow frequency bands its spectrum is flat, while music is made of
    partials. The measure is the spectral flatness within 150 Hz sub-bands (about 0 for tones, 0.59
    for noise), median-smoothed over five seconds. Only a noise-like stretch of at least
    ``min_noise_s`` at the very start or end is cut off. Measure this on the raw recording: noise
    reduction leaves residue that no longer looks like noise.
    """
    total = audio.size / sr
    if total < 30.0:
        return 0.0, total
    n = 4096
    freqs, _, spec = signal.stft(audio, sr, nperseg=n, noverlap=n - 1024)
    power = np.abs(spec) ** 2
    flat = []
    for low in np.arange(300.0, 2500.0, 150.0):
        band = power[(freqs >= low) & (freqs < low + 150.0)] + 1e-20
        flat.append(np.exp(np.mean(np.log(band), axis=0)) / np.mean(band, axis=0))
    flat = np.mean(flat, axis=0)[::4]
    fps = sr / 1024.0 / 4.0
    width = max(3, int(5 * fps) | 1)
    padded = np.pad(flat, width // 2, mode="edge")
    smooth = np.array([np.median(padded[k : k + width]) for k in range(len(flat))])
    musical = np.nonzero(smooth < 0.45)[0]
    if musical.size < 5:
        return 0.0, total
    start, end = musical[0] / fps, (musical[-1] + 1) / fps + 1.0
    start = start if start >= min_noise_s else 0.0
    end = end if total - end >= min_noise_s else total
    return float(start), float(min(end, total))


def align(mono: np.ndarray, sr: int, score: Score, span: tuple[float, float] | None = None) -> Alignment:
    """Dynamic time warping of the score's pitch classes against the recording's.

    ``mono`` should contain what the score describes: if the score has no part for the soloist,
    pass the recording with the soloist's stem removed. ``span`` is the part of the recording that is
    music (see :func:`music_span`); by default the whole recording.
    """
    import librosa

    audio = librosa.resample(np.asarray(mono, dtype=np.float32), orig_sr=sr, target_sr=_ALIGN_SR) if sr != _ALIGN_SR else mono
    audio = np.asarray(audio, dtype=np.float32)
    start_s, end_s = span if span is not None else (0.0, audio.size / _ALIGN_SR)
    hop = _ALIGN_HOP
    # keep the cost matrix (audio frames x score frames) affordable for long recordings and long scores
    while ((end_s - start_s) * _ALIGN_SR / hop) * (score.duration * _ALIGN_SR / hop) > 9e7:
        hop *= 2
    fps = _ALIGN_SR / hop
    audio_chroma = librosa.feature.chroma_stft(y=audio, sr=_ALIGN_SR, n_fft=8192, hop_length=hop, norm=None)
    score_chroma = _score_chroma(score, int(np.ceil(score.duration * fps)) + 1, fps)

    def prepare(c: np.ndarray, level: np.ndarray) -> np.ndarray:
        """13 dimensions per frame: the pitch-class profile scaled by how much is sounding, plus a
        "nothing is playing" dimension. A rest in the score then matches a pause in the recording and
        is expensive against sound, so the long stretches where the described instruments are silent
        (the soloist alone) help to anchor the alignment instead of leaving it adrift."""
        width = max(3, int(round(0.25 * fps)) | 1)  # ~0.25 s smoothing: robust to ornaments and smear
        c = signal.convolve(c, np.ones((1, width)) / width, mode="same")
        c = np.log1p(10.0 * c / (c.max() + 1e-12))
        norm = np.linalg.norm(c, axis=0, keepdims=True)
        c = np.divide(c, norm, out=np.zeros_like(c), where=norm > 1e-9)
        active = np.clip(level, 0.0, 1.0)[None, :]
        return np.concatenate([c * active, np.sqrt(1.0 - active**2)], axis=0)

    a0, a1 = int(start_s * fps), min(int(np.ceil(end_s * fps)), audio_chroma.shape[1])
    played = np.nonzero(score_chroma.sum(axis=0) > 0)[0]
    s0, s1 = int(played[0]), int(played[-1]) + 1
    energy = signal.convolve(audio_chroma[:, a0:a1].sum(axis=0), np.ones(5) / 5, mode="same")
    # leading and trailing silence of the recording is trimmed; a rest at the start of the score is
    # only kept when the recording also begins with (near) silence for the described instruments,
    # i.e. the soloist opens alone
    loud = np.nonzero(energy > 0.02 * np.percentile(energy, 95))[0]
    if loud.size:
        lead_quiet = np.mean(energy[: max(int(2 * fps), 1)]) < 0.1 * np.percentile(energy, 90)
        if span is None and not lead_quiet:
            a0, a1 = a0 + int(loud[0]), a0 + int(loud[-1]) + 1
        elif span is None:
            a1 = a0 + int(loud[-1]) + 1
        if lead_quiet and s0 * 1.0 / fps > 3.0:
            s0 = 0  # the score also starts with a rest: let the two silences match
        energy = signal.convolve(audio_chroma[:, a0:a1].sum(axis=0), np.ones(5) / 5, mode="same")
    audio_level = energy / (0.1 * np.percentile(energy, 90) + 1e-12)  # below a tenth of "loud" counts as (partly) silent
    score_level = (signal.convolve(score_chroma[:, s0:s1].sum(axis=0), np.ones(5) / 5, mode="same") > 0).astype(float)
    a, s = prepare(audio_chroma[:, a0:a1], audio_level), prepare(score_chroma[:, s0:s1], score_level)
    steps = np.array([[1, 1], [1, 2], [2, 1]])
    # Each step is charged for the frames it consumes. Without that, a path gets cheaper simply by
    # taking double steps, and a partial match is pulled towards the shortest stretch of the other
    # sequence instead of the right one.
    by_first = np.array([1.0, 1.0, 2.0])  # frames of the first sequence (the one matched in full)
    ratio = s.shape[1] / max(a.shape[1], 1)
    if ratio > 1.3:
        # the score is much longer than the recording (a whole work, one movement recorded): find the
        # stretch of the score that the recording plays
        _, path = librosa.sequence.dtw(C=1.0 - (a.T @ s), step_sizes_sigma=steps, weights_mul=by_first, subseq=True)
        path = path[::-1][:, ::-1]
    elif ratio < 1 / 1.3:
        # the recording is much longer than the score (other music before or after): find the score in it
        _, path = librosa.sequence.dtw(C=1.0 - (s.T @ a), step_sizes_sigma=steps, weights_mul=by_first, subseq=True)
        path = path[::-1]
    else:
        _, path = librosa.sequence.dtw(C=1.0 - (s.T @ a), step_sizes_sigma=steps, weights_mul=np.array([2.0, 3.0, 3.0]))
        path = path[::-1]  # (score frame, audio frame), increasing
    similarity = float(np.mean(np.sum(s[:, path[:, 0]] * a[:, path[:, 1]], axis=0)))
    # one anchor per score frame (the median audio frame it was matched to), forced to be non-decreasing
    score_frames = np.unique(path[:, 0])
    audio_frames = np.maximum.accumulate(np.array([np.median(path[path[:, 0] == f, 1]) for f in score_frames], dtype=np.float64))
    score_times, audio_times = (score_frames + s0) / fps, (audio_frames + a0) / fps
    span = (audio_times[-1] - audio_times[0]) / max(score_times[-1] - score_times[0], 1e-6)
    alignment = Alignment(score_times, audio_times, similarity, float(span), (float(score_times[0]), float(score_times[-1])))
    return _refine(alignment, audio, score)


def _refine(alignment: Alignment, audio: np.ndarray, score: Score, window_s: float = 20.0, search_s: float = 0.3) -> Alignment:
    """Second pass: nudge the coarse alignment so that written note onsets land on real ones.

    Pitch-class warping is accurate to a frame or two (about 0.1 s) and tends to run slightly late.
    Here the recording's per-pitch onset strength (a constant-Q spectrogram's rise over time) is
    compared with the aligned notes, window by window, over a range of small time shifts; the best
    shift per window, median-smoothed so one odd passage cannot pull its neighbours, is applied.
    """
    import librosa

    hop = 256
    fps = _ALIGN_SR / hop
    low_pitch, bins = 24, 84
    cqt = np.abs(librosa.cqt(audio, sr=_ALIGN_SR, hop_length=hop, fmin=librosa.midi_to_hz(low_pitch), n_bins=bins, bins_per_octave=12))
    cqt = np.log1p(20.0 * cqt / (cqt.max() + 1e-12))
    rise = np.maximum(np.diff(cqt, axis=1, prepend=cqt[:, :1]), 0.0)
    frames = rise.shape[1]
    notes = np.concatenate([p.notes for p in score.parts if len(p.notes)])
    lo, hi = alignment.score_span
    notes = notes[(notes[:, 0] >= lo) & (notes[:, 0] <= hi)]
    onsets, pitches = alignment.to_audio(notes[:, 0]), notes[:, 2].astype(int) - low_pitch
    keep = (pitches >= 0) & (pitches < bins)
    onsets, pitches = onsets[keep], pitches[keep]
    shifts = np.arange(-search_s, search_s + 1e-9, 0.02)
    centres = np.arange(alignment.audio_times[0], alignment.audio_times[-1] + window_s, window_s)
    best = np.zeros(len(centres))
    for i, centre in enumerate(centres):
        inside = np.abs(onsets - centre) <= window_s  # windows overlap by half
        if inside.sum() < 20:
            best[i] = np.nan
            continue
        scores = []
        for shift in shifts:
            f = np.round((onsets[inside] + shift) * fps).astype(int)
            ok = (f >= 0) & (f < frames)
            scores.append(rise[pitches[inside][ok], f[ok]].sum())
        scores = np.array(scores)
        # only trust a clear winner; otherwise leave this window to its neighbours
        best[i] = shifts[int(np.argmax(scores))] if scores.max() > 1.08 * np.median(scores) else np.nan
    if np.all(np.isnan(best)):
        return alignment
    filled = np.interp(np.arange(len(best)), np.nonzero(~np.isnan(best))[0], best[~np.isnan(best)])
    padded = np.pad(filled, 2, mode="edge")
    smooth = np.array([np.median(padded[k : k + 5]) for k in range(len(filled))])
    audio_times = alignment.audio_times + np.interp(alignment.audio_times, centres, smooth)
    audio_times = np.maximum.accumulate(audio_times)
    return Alignment(alignment.score_times, audio_times, alignment.confidence, alignment.tempo_ratio, alignment.score_span)


# ---- masks -----------------------------------------------------------------------------------

def harmonic_templates(n_fft: int, sr: int, harmonics: int = 16, width_semitones: float = 0.55) -> np.ndarray:
    """``(bins, 128)``: spectral footprint of each MIDI pitch (fundamental and overtones, 1/sqrt(h) roll-off)."""
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    logf = np.log2(np.maximum(freqs, 1.0))
    out = np.zeros((freqs.size, 128), dtype=np.float32)
    sigma = width_semitones / 12.0
    for pitch in range(128):
        f0 = 440.0 * 2.0 ** ((pitch - 69) / 12.0)
        for h in range(1, harmonics + 1):
            if f0 * h >= sr / 2:
                break
            out[:, pitch] = np.maximum(out[:, pitch], np.exp(-0.5 * ((logf - np.log2(f0 * h)) / sigma) ** 2) / np.sqrt(h))
    return out


def note_masks(
    stem_notes: dict[str, np.ndarray], alignment: Alignment, frames: int, hop: int, n_fft: int, sr: int,
    tolerance_s: float = 0.12, release_s: float = 0.25,
) -> dict[str, np.ndarray]:  # fmt: skip
    """Per stem, a ``(bins, frames)`` map of where the score expects that instrument's energy.

    Notes are widened by ``tolerance_s`` on both sides (alignment error) and held ``release_s``
    past their written end (the sound rings on).
    """
    templates = harmonic_templates(n_fft, sr)
    fps = sr / hop
    masks = {}
    for stem, notes in stem_notes.items():
        roll = np.zeros((128, frames), dtype=np.float32)
        lo, hi = alignment.score_span  # notes of movements that are not in this recording are left out
        notes = notes[(notes[:, 0] < hi) & (notes[:, 1] > lo)]
        starts = alignment.to_audio(notes[:, 0]) - tolerance_s
        ends = alignment.to_audio(notes[:, 1]) + tolerance_s + release_s
        for start, end, pitch in zip(starts, ends, notes[:, 2].astype(int)):
            a, b = max(int(start * fps), 0), min(int(np.ceil(end * fps)), frames)
            if b > a and 0 <= pitch < 128:
                roll[pitch, a:b] = 1.0
        masks[stem] = templates @ roll
    return masks


def split_by_score(
    section: np.ndarray, masks: dict[str, np.ndarray], n_fft: int, hop: int, sharpness: float = 2.0, floor: float = 0.08,
    priors: dict[str, np.ndarray] | None = None, prior_power: float = 1.0,
) -> tuple[dict[str, np.ndarray], np.ndarray]:  # fmt: skip
    """Divide a section stem ``(channels, samples)`` among instruments according to their score masks.

    Each time-frequency bin goes to the instruments in proportion to ``mask ** sharpness``; a bin the
    score expects nobody in (below ``floor``) stays in the remainder. Returns ``(stems, remainder)``
    with ``sum(stems) + remainder == section``.
    """
    import torch

    window = torch.hann_window(n_fft)
    spec = torch.stft(torch.from_numpy(np.ascontiguousarray(section, dtype=np.float32)), n_fft, hop, window=window, return_complex=True)
    frames = spec.shape[-1]
    names = list(masks)
    weights = torch.stack([torch.from_numpy(masks[n][:, :frames].astype(np.float32)) ** sharpness for n in names])
    if weights.shape[-1] < frames:
        weights = torch.nn.functional.pad(weights, (0, frames - weights.shape[-1]))
    if priors:
        # The separator's own estimate of each instrument says what the score cannot: where two parts
        # play the same notes an octave apart (cellos and basses) their overtones coincide, but the
        # separator still hears which register the sound is in. Its share of each bin, smoothed and
        # floored so the score can overrule it, scales the score's weights.
        mags = torch.stack([
            torch.stft(torch.from_numpy(np.ascontiguousarray(priors[n], dtype=np.float32)), n_fft, hop, window=window, return_complex=True)
            .abs().mean(dim=0) if n in priors else torch.zeros(spec.shape[-2:]) for n in names
        ])  # fmt: skip
        mags = torch.nn.functional.avg_pool2d(mags.unsqueeze(1), kernel_size=(5, 9), stride=1, padding=(2, 4)).squeeze(1)
        prior_share = mags / (mags.sum(dim=0, keepdim=True) + 1e-9)
        weights = weights * (prior_share + 0.5 / len(names)) ** prior_power
    share = weights / (weights.sum(dim=0, keepdim=True) + floor**sharpness)
    out = {}
    total = np.zeros_like(section, dtype=np.float32)
    for index, name in enumerate(names):
        audio = torch.istft(spec * share[index], n_fft, hop, window=window, length=section.shape[-1]).numpy().astype(np.float32)
        out[name] = audio
        total += audio
    return out, (section - total).astype(np.float32)


@dataclass
class ScoreGuide:
    """A loaded and aligned score, ready to split section stems."""

    score: Score
    alignment: Alignment
    sr: int
    n_fft: int = 4096
    hop: int = 1024
    report: dict = field(default_factory=dict)

    @classmethod
    def build(cls, path: str | Path, mono: np.ndarray, sr: int, span: tuple[float, float] | None = None) -> "ScoreGuide":
        score = load_score(path)
        alignment = align(mono, sr, score, span)
        guide = cls(score, alignment, sr)
        guide.report = {
            "file": Path(path).name,
            "parts": {p.name: p.stem for p in score.parts if len(p.notes)},
            "unrecognised_parts": [p.name for p in score.parts if len(p.notes) and p.stem is None],
            "confidence": round(alignment.confidence, 3),
            "tempo_ratio": round(alignment.tempo_ratio, 3),
            "score_span_s": [round(alignment.score_span[0], 1), round(alignment.score_span[1], 1)],
            "audio_span_s": [round(float(alignment.audio_times[0]), 1), round(float(alignment.audio_times[-1]), 1)],
            "score_minutes": round(score.duration / 60.0, 2),
        }
        return guide

    def notes_for(self, available: list[str]) -> dict[str, np.ndarray]:
        """Notes per stem. First and second violins stay separate only when both stems are available;
        otherwise their notes are pooled into the single Violins stem."""
        notes = self.score.stems()
        if not all(k in notes and k in available for k in ("violins1", "violins2")):
            pooled = [notes.pop(k) for k in ("violins", "violins1", "violins2") if k in notes]
            if pooled:
                notes["violins"] = np.concatenate(pooled)
        return notes

    def split(
        self, section: np.ndarray, children: list[str], priors: dict[str, np.ndarray] | None = None
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Split ``section`` among those ``children`` the score has parts for.

        ``priors`` are the separator's own stems for those instruments; they break ties the score
        cannot (parts doubling each other at the octave)."""
        notes = {stem: n for stem, n in self.notes_for(children).items() if stem in children}
        if not notes:
            return {}, section
        frames = section.shape[-1] // self.hop + 1
        masks = note_masks(notes, self.alignment, frames, self.hop, self.n_fft, self.sr)
        return split_by_score(section, masks, self.n_fft, self.hop, priors=priors)
