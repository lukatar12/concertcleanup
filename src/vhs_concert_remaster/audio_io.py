"""Audio I/O. Arrays are float32, channel-major ``(channels, samples)``.

Video containers (.mp4/.mkv/.avi/...) and anything libsndfile cannot read are decoded
through ffmpeg, which also extracts the first audio track from VHS captures.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TARGET_SR = 48000  # delivery rate, and the native rate of DeepFilterNet 3 and AudioSR
MODEL_SR = 44100  # MVSep Mega 53 runs at 44.1 kHz

VIDEO_SUFFIXES = {".mp4", ".mkv", ".avi", ".mov", ".mpg", ".mpeg", ".m2ts", ".ts", ".webm", ".wmv", ".vob", ".dv"}
LIBSNDFILE_SUFFIXES = {".wav", ".flac", ".aif", ".aiff", ".w64", ".caf", ".au"}  # decoded exactly; everything else via ffmpeg
AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".aif", ".aiff", ".wma", ".mka", ".ac3",
                  ".ape", ".wv", ".tta", ".mpc", ".alac", ".dsf", ".w64", ".caf"}  # fmt: skip
CUE_SUFFIX = ".cue"


@dataclass
class SourceInfo:
    path: Path
    sample_rate: int
    channels: int
    frames: int
    codec: str
    from_video: bool

    @property
    def duration(self) -> float:
        return self.frames / self.sample_rate


def _probe(path: Path) -> dict:
    exe = shutil.which("ffprobe")
    if not exe:
        return {}
    cmd = [exe, "-v", "error", "-select_streams", "a:0", "-show_entries",
           "stream=codec_name,sample_rate,channels", "-of", "json", str(path)]  # fmt: skip
    try:
        streams = json.loads(subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout).get("streams")
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}
    return streams[0] if streams else {}


def _load_ffmpeg(path: Path) -> tuple[np.ndarray, SourceInfo]:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError(f"ffmpeg is required to read {path.name} but was not found on PATH.")
    meta = _probe(path)
    if not meta:
        raise RuntimeError(f"{path.name} has no readable audio track.")
    sr, src_ch = int(meta["sample_rate"]), int(meta["channels"])
    ch = min(src_ch, 2)
    cmd = [exe, "-v", "error", "-nostdin", "-i", str(path), "-vn", "-map", "a:0", "-ac", str(ch),
           "-f", "f32le", "-acodec", "pcm_f32le", "-"]  # fmt: skip
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(f"ffmpeg could not decode {path.name}: {proc.stderr.decode(errors='replace')[-400:]}")
    audio = np.frombuffer(proc.stdout, dtype="<f4").reshape(-1, ch).T.copy()
    info = SourceInfo(path, sr, ch, audio.shape[1], meta.get("codec_name", "?"), path.suffix.lower() in VIDEO_SUFFIXES)
    return audio, info


def load(path: str | Path) -> tuple[np.ndarray, SourceInfo]:
    """Decode an audio or video file to float32 ``(1 or 2, samples)`` at its native sample rate."""
    import soundfile as sf

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    # Only uncompressed and lossless files go through libsndfile. Its MP3 decoder cannot be trusted:
    # on a variable-bitrate MP3 without a length header it silently returned 4.2 of 9.5 minutes, with
    # frames missing throughout. ffmpeg decodes those correctly, so every compressed format uses it.
    if path.suffix.lower() not in LIBSNDFILE_SUFFIXES and shutil.which("ffmpeg"):
        return _load_ffmpeg(path)
    try:
        meta = sf.info(str(path))
    except Exception:
        return _load_ffmpeg(path)
    if meta.channels > 2:
        return _load_ffmpeg(path)
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return np.ascontiguousarray(data.T), SourceInfo(path, sr, meta.channels, data.shape[0], f"{meta.format}/{meta.subtype}", False)


def read(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a work file written by :func:`save`."""
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return np.ascontiguousarray(data.T), sr


def save(path: str | Path, audio: np.ndarray, sample_rate: int = TARGET_SR, subtype: str = "PCM_24") -> None:
    """Write WAV or FLAC (by suffix). Integer formats are clipped to [-1, 1]."""
    import soundfile as sf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.atleast_2d(audio).T
    if subtype != "FLOAT":
        data = np.clip(data, -1.0, 1.0)
    sf.write(str(path), data, sample_rate, subtype=subtype, format=path.suffix.lstrip(".").upper())


def resample(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return audio
    import soxr

    return np.ascontiguousarray(soxr.resample(audio.T, sr_in, sr_out, quality="VHQ").T.astype(np.float32))


def fit_length(audio: np.ndarray, frames: int) -> np.ndarray:
    n = audio.shape[-1]
    if n == frames:
        return audio
    if n > frames:
        return audio[..., :frames]
    return np.pad(audio, [(0, 0)] * (audio.ndim - 1) + [(0, frames - n)])


def db(x: float) -> float:
    """dB -> linear gain."""
    return float(10.0 ** (x / 20.0))


def export_mp3(source: str | Path, target: str | Path, bitrate_kbps: int = 320, title: str | None = None, artist: str | None = None) -> Path:
    """Encode an audio file to MP3 (LAME, constant bitrate, joint stereo). The sample rate is kept."""
    source, target = Path(source), Path(target)
    if not 64 <= int(bitrate_kbps) <= 320:
        raise ValueError("MP3 bitrate must be between 64 and 320 kbps")
    target.parent.mkdir(parents=True, exist_ok=True)
    exe = shutil.which("ffmpeg")
    if exe:
        cmd = [exe, "-v", "error", "-nostdin", "-y", "-i", str(source), "-map", "a:0", "-codec:a", "libmp3lame",
               "-b:a", f"{int(bitrate_kbps)}k", "-id3v2_version", "3"]  # fmt: skip
        if title:
            cmd += ["-metadata", f"title={title}"]
        if artist:
            cmd += ["-metadata", f"artist={artist}"]
        partial = target.with_name(target.stem + ".part.mp3")
        proc = subprocess.run([*cmd, str(partial)], capture_output=True)
        if proc.returncode == 0 and partial.is_file() and partial.stat().st_size > 1000:
            partial.replace(target)
            return target
        partial.unlink(missing_ok=True)
    # no ffmpeg, or it has no MP3 encoder: pedalboard carries its own LAME
    from pedalboard.io import AudioFile

    audio, sr = read(source)
    with AudioFile(str(target), "w", samplerate=sr, num_channels=audio.shape[0], quality=int(bitrate_kbps)) as f:
        f.write(np.clip(audio, -1.0, 1.0))
    return target
