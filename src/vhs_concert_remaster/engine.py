"""Real-time mix engine for the desktop GUI.

Plays a prepared job (the ``work/`` files of stages 1-3) through the same DSP as the offline mix:
enhancement blend -> mono-compatible widening -> pan -> gain -> hall send -> true-stereo convolution.
Everything is computed block by block from the files on disk, so memory use does not grow with the
length of the recording and every mixer change is heard within a fraction of a second. Bus
compression and limiting are the only parts of the master that the live mix leaves out.

The mixing itself (:meth:`LiveMixer.render`) has no audio-device dependency and is unit-tested
against the offline pipeline; :class:`Player` adds the transport and the sound card.
"""

from __future__ import annotations

import json
import queue
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import fft as sfft
from scipy import signal

from .audio_io import TARGET_SR, db
from .presets import RemasterConfig
from .stages import upmix

BLOCK = 4096  # 85 ms at 48 kHz
RESIDUAL = "residual"
_ALLPASS_MS = (7.3, 11.9, 17.1, 23.3)  # must match stages.upmix.widen


class _Allpass:
    """Streaming Schroeder all-pass with the same recursion as ``upmix._allpass``."""

    def __init__(self, delay: int, g: float = 0.6):
        self.d, self.g = delay, g
        self.reset()

    def reset(self) -> None:
        self.x_tail, self.y_tail = np.zeros(self.d), np.zeros(self.d)

    def process(self, x: np.ndarray) -> np.ndarray:
        out = np.empty_like(x)
        i, n, d = 0, x.size, self.d
        while i < n:
            m = min(d, n - i)
            chunk = x[i : i + m]
            y = -self.g * chunk + self.x_tail[:m] + self.g * self.y_tail[:m]
            out[i : i + m] = y
            self.x_tail = np.concatenate([self.x_tail[m:], chunk])
            self.y_tail = np.concatenate([self.y_tail[m:], y])
            i += m
        return out


class _Widener:
    """Streaming version of ``upmix.widen``: returns the side signal for a mono block."""

    def __init__(self, sr: int):
        self.filters = [_Allpass(max(1, int(round(sr * ms / 1000.0)))) for ms in _ALLPASS_MS]
        self.sos = signal.butter(2, 220.0, "highpass", fs=sr, output="sos")
        self.reset()

    def reset(self) -> None:
        for f in self.filters:
            f.reset()
        self.zi = np.zeros((self.sos.shape[0], 2))

    def side(self, mono: np.ndarray) -> np.ndarray:
        y = mono.astype(np.float64)
        for f in self.filters:
            y = f.process(y)
        y, self.zi = signal.sosfilt(self.sos, y, zi=self.zi)
        return y * upmix.SIDE_GAIN


class _Convolver:
    """Streaming true-stereo convolution (frequency-domain overlap-add with a tail buffer)."""

    def __init__(self, ir: np.ndarray, block: int = BLOCK):
        self.block = block
        self.set_ir(ir)

    def set_ir(self, ir: np.ndarray) -> None:
        length = ir.shape[1]
        nfft = sfft.next_fast_len(self.block + length - 1, real=True)
        spectrum = sfft.rfft(ir.astype(np.float64), nfft, axis=1)
        # swap everything in one assignment so the audio thread never sees a half-updated state
        self._state = (nfft, spectrum, np.zeros((2, nfft)))

    def reset(self) -> None:
        nfft, spectrum, _ = self._state
        self._state = (nfft, spectrum, np.zeros((2, nfft)))

    def process(self, stereo: np.ndarray) -> np.ndarray:
        nfft, h, tail = self._state
        n = stereo.shape[1]
        x = sfft.rfft(stereo.astype(np.float64), nfft, axis=1)
        y = sfft.irfft(np.stack([x[0] * h[0] + x[1] * h[2], x[0] * h[1] + x[1] * h[3]]), nfft, axis=1)
        tail = tail + y
        out = tail[:, :n].copy()
        tail = np.concatenate([tail[:, n:], np.zeros((2, n))], axis=1)
        self._state = (nfft, h, tail)
        return out


class _Track:
    """A work file read block by block (zero-padded past the end)."""

    def __init__(self, path: Path):
        import soundfile as sf

        self.file = sf.SoundFile(str(path))
        self.frames, self.channels = self.file.frames, self.file.channels
        self.pos = 0

    def read(self, start: int, n: int) -> np.ndarray:
        """``(channels, n)`` float32 starting at ``start``."""
        if start != self.pos:
            self.file.seek(min(max(start, 0), self.frames))
        data = self.file.read(n, dtype="float32", always_2d=True)
        self.pos = start + data.shape[0]
        if data.shape[0] < n:
            data = np.concatenate([data, np.zeros((n - data.shape[0], self.channels), dtype=np.float32)])
        return data.T

    def close(self) -> None:
        self.file.close()


@dataclass
class LiveState:
    """Mixer controls that exist only in the live mix (everything else lives in ``RemasterConfig``)."""

    mode: str = "master"  # original | master | live
    solo: set[str] = field(default_factory=set)
    hall_solo: bool = False
    hall_mute: bool = False
    match_loudness: bool = True


class LiveMixer:
    """Renders any block of a prepared job in one of three modes: original, master, live mix."""

    def __init__(self, job_dir: str | Path, cfg: RemasterConfig):
        self.job_dir = Path(job_dir)
        self.cfg = cfg
        self.live = LiveState()
        work = self.job_dir / "work"
        self.state = json.loads((work / "state.json").read_text("utf-8"))
        self.frames = int(self.state["frames"])
        self.mono_source = bool(self.state.get("mono_source", True))
        self.name = self.state.get("name") or self.job_dir.name
        self.report: dict = {}
        self.dry: dict[str, _Track] = {}
        self.wet: dict[str, _Track] = {}
        for stem in cfg.stems:
            if (work / "dry" / f"{stem}.flac").is_file():
                self.dry[stem] = _Track(work / "dry" / f"{stem}.flac")
                if (work / "sr" / f"{stem}.flac").is_file():
                    self.wet[stem] = _Track(work / "sr" / f"{stem}.flac")
        self.residual = _Track(work / "dry" / f"{RESIDUAL}.flac") if (work / "dry" / f"{RESIDUAL}.flac").is_file() else None
        self.original = _Track(work / "original.flac")
        self.master: _Track | None = None
        self.wideners = {name: _Widener(TARGET_SR) for name in [*self.dry, RESIDUAL]}
        self.tilts = {name: upmix.RegisterTilt(TARGET_SR) for name in self.dry}
        bass_hz = float(getattr(cfg, "residual_bass_hz", 0.0))
        self.bass_split = upmix.BassSplit(TARGET_SR, bass_hz) if bass_hz > 0 else None
        self._ir_key: tuple | None = None
        self.convolver = _Convolver(self._make_ir())
        self.reload_master()

    # -- files / impulse response -----------------------------------------------------------
    def reload_master(self) -> None:
        """Pick up the master and report written by the latest render."""
        path = self.job_dir / f"{self.name}_remaster.flac"
        old, self.master = self.master, (_Track(path) if path.is_file() else None)
        if old:
            old.close()
        try:
            self.report = json.loads((self.job_dir / "report.json").read_text("utf-8"))
        except (OSError, ValueError):
            self.report = {}

    def _make_ir(self) -> np.ndarray:
        cfg = self.cfg
        self._ir_key = (cfg.hall_ir, cfg.hall_rt60, cfg.hall_er_width, cfg.hall_predelay_ms)
        if cfg.hall_ir:
            return upmix.load_ir(cfg.hall_ir, TARGET_SR)
        return upmix.generate_hall_ir(TARGET_SR, cfg.hall_rt60, cfg.hall_er_width, cfg.hall_predelay_ms)

    def refresh_ir(self) -> None:
        """Call after changing the hall's RT60 / early-reflection width / IR file."""
        cfg = self.cfg
        if self._ir_key != (cfg.hall_ir, cfg.hall_rt60, cfg.hall_er_width, cfg.hall_predelay_ms):
            self.convolver.set_ir(self._make_ir())

    def reset(self) -> None:
        """Clear filter and reverb memory (after a seek)."""
        for w in [*self.wideners.values(), *self.tilts.values()]:
            w.reset()
        if self.bass_split is not None:
            self.bass_split.reset()
        self.convolver.reset()

    # -- rendering ----------------------------------------------------------------------------
    @property
    def makeup(self) -> float:
        """The master's make-up gain, so the live mix plays at about the level of the rendered master."""
        return db(float(self.report.get("master", {}).get("gain_db", 0.0)))

    def _stage(self, name: str, mono: np.ndarray, width: float, position: float, tilt: float = 0.0) -> np.ndarray:
        side = self.wideners[name].side(mono) * float(np.clip(width, 0.0, 1.0))
        centre = mono
        if name in self.tilts:
            # always run the filters so their memory is right when the tilt is switched on mid-playback
            tilted, tilt_side = self.tilts[name].process(mono, tilt)
            if tilt:
                centre, side = tilted, side - tilt_side
        return upmix.pan(np.stack([centre + side, centre - side]), position).astype(np.float64)

    def render(self, start: int, n: int) -> np.ndarray:
        """``(2, n)`` float32 for the current mode. Blocks must be requested in order between resets."""
        mode = self.live.mode
        if mode == "original" or (mode == "master" and self.master is None):
            audio = self.original.read(start, n)
            if audio.shape[0] == 1:
                audio = np.repeat(audio, 2, axis=0)
            loud = self.report.get("loudness")
            if loud and self.live.match_loudness:
                audio = audio * db(float(np.clip(loud["master_rms_db"] - loud["original_rms_db"], 0.0, 30.0)))
            return np.clip(audio, -1.0, 1.0).astype(np.float32)
        if mode == "master":
            audio = self.master.read(start, n)
            return (np.repeat(audio, 2, axis=0) if audio.shape[0] == 1 else audio).astype(np.float32)
        return self._render_live(start, n)

    def _render_live(self, start: int, n: int) -> np.ndarray:
        cfg, live = self.cfg, self.live
        stem_solo = bool(live.solo & set(self.dry))
        mix = np.zeros((2, n))
        send = np.zeros((2, n))
        for name, track in self.dry.items():
            stem = cfg.stems[name]
            audio = track.read(start, n)
            if name in self.wet and stem.enhance and cfg.superres:
                amount = float(np.clip(stem.enhance, 0.0, 1.0))
                audio = audio * (1.0 - amount) + self.wet[name].read(start, n) * amount
            if getattr(stem, "keep_stereo", False) and audio.shape[0] == 2:
                staged = upmix.pan(audio, stem.pan).astype(np.float64)
            elif self.mono_source or audio.shape[0] == 1:
                staged = self._stage(name, audio.mean(axis=0), stem.width * cfg.stereo_width, stem.pan, getattr(stem, "tilt", 0.0))
            else:
                width = float(np.clip(stem.width * cfg.stereo_width, 0.0, 1.0))
                staged = upmix.pan(upmix.scale_width(audio, 0.5 + width), stem.pan).astype(np.float64)
            staged = staged * db(stem.gain_db)
            # Soloing stems keeps their own hall send; soloing the hall keeps every send but no direct sound.
            direct = not stem.mute and ((name in live.solo) if stem_solo else not live.hall_solo)
            sending = not stem.mute and ((name in live.solo) if stem_solo else True)
            if direct:
                mix += staged
            if sending:
                send += staged * stem.hall_send
        if self.residual is not None:
            rest, bass = self.residual.read(start, n).mean(axis=0), None
            if self.bass_split is not None:
                bass, rest = self.bass_split.process(rest)
            rest = self._stage(RESIDUAL, rest, 0.3 * cfg.stereo_width, 0.0)  # always run, so the filters stay in step
            if not stem_solo and not live.hall_solo:
                if cfg.residual_db > -90:
                    mix += rest * db(cfg.residual_db)
                if bass is not None:
                    mix += bass
        wet = self.convolver.process(send)  # always fed, so the tail is right when the hall is unmuted
        if cfg.hall_reverb > 0 and not live.hall_mute:
            mix += wet * float(cfg.hall_reverb)
        return np.clip(mix * self.makeup, -1.0, 1.0).astype(np.float32)

    def close(self) -> None:
        for track in [*self.dry.values(), *self.wet.values(), self.original, self.residual, self.master]:
            if track is not None:
                track.close()


class Player:
    """Transport for a :class:`LiveMixer`: a feeder thread renders ahead, the sound card pulls blocks."""

    def __init__(self, mixer: LiveMixer):
        self.mixer = mixer
        self.position = 0  # frames already handed to the sound card
        self.playing = False
        self.error: str | None = None
        self._queue: queue.Queue = queue.Queue(maxsize=3)
        self._lock = threading.Lock()
        self._generation = 0
        self._render_pos = 0
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._leftover = np.zeros((0, 2), dtype=np.float32)
        self._stream = None
        self._resampler = None
        self._thread = threading.Thread(target=self._feed, daemon=True, name="mix-feeder")
        self._thread.start()

    # -- device -------------------------------------------------------------------------------
    def _open(self) -> None:
        import sounddevice as sd

        try:
            self._stream = sd.OutputStream(samplerate=TARGET_SR, channels=2, dtype="float32", callback=self._callback)
        except Exception:
            # the device refuses 48 kHz (for example exclusive-rate WASAPI): convert to its own rate
            import soxr

            rate = int(sd.query_devices(kind="output")["default_samplerate"])
            self._resampler = soxr.ResampleStream(TARGET_SR, rate, 2, dtype="float32", quality="HQ")
            self._stream = sd.OutputStream(samplerate=rate, channels=2, dtype="float32", callback=self._callback)

    def _callback(self, out, frames, time_info, status) -> None:
        filled = 0
        while filled < frames:
            if self._leftover.shape[0] == 0:
                try:
                    generation, start, block, source_frames = self._queue.get_nowait()
                except queue.Empty:
                    break
                if generation != self._generation:
                    continue  # rendered before the last seek
                self._leftover = block
                self.position = min(start + source_frames, self.mixer.frames)
            take = min(frames - filled, self._leftover.shape[0])
            out[filled : filled + take] = self._leftover[:take]
            self._leftover = self._leftover[take:]
            filled += take
        out[filled:] = 0.0
        self._wake.set()

    # -- feeder -------------------------------------------------------------------------------
    def _feed(self) -> None:
        while not self._stop.is_set():
            if not self.playing or self._queue.full():
                self._wake.wait(0.05)
                self._wake.clear()
                continue
            with self._lock:
                generation, start = self._generation, self._render_pos
                if start >= self.mixer.frames:
                    self.playing = False
                    continue
                try:
                    block = self.mixer.render(start, BLOCK).T
                except Exception as exc:  # never let the audio thread die silently
                    self.error, self.playing = str(exc) or type(exc).__name__, False
                    continue
                self._render_pos = start + BLOCK
            if self._resampler is not None:
                block = self._resampler.resample_chunk(np.ascontiguousarray(block))
            try:
                self._queue.put((generation, start, np.ascontiguousarray(block, dtype=np.float32), BLOCK), timeout=0.5)
            except queue.Full:
                with self._lock:  # nobody is pulling: render this block again later
                    if generation == self._generation:
                        self._render_pos = start
                        self.mixer.reset()

    # -- transport ----------------------------------------------------------------------------
    @property
    def finished(self) -> bool:
        return self._render_pos >= self.mixer.frames and self._queue.empty()

    def play(self) -> None:
        if self._stream is None:
            self._open()
        if self.position >= self.mixer.frames:
            self.seek(0)
        self.playing = True
        self._stream.start()
        self._wake.set()

    def pause(self) -> None:
        self.playing = False
        if self._stream is not None:
            self._stream.stop()
        self.seek(self.position)  # drop what was rendered ahead so resuming continues exactly here

    def seek(self, frame: int) -> None:
        frame = int(min(max(frame, 0), self.mixer.frames))
        with self._lock:
            self._generation += 1
            self._render_pos = self.position = frame
            self.mixer.reset()
            if self._resampler is not None:
                self._resampler.clear()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._leftover = np.zeros((0, 2), dtype=np.float32)
        self._wake.set()

    def flush(self) -> None:
        """Re-render from the current position (after switching A/B so the change is immediate)."""
        self.seek(self.position)

    def swap_master(self) -> None:
        """Reload the master after a render, without racing the feeder thread."""
        with self._lock:
            self.mixer.reload_master()
        self.flush()

    def close(self) -> None:
        self.playing = False
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=2)
        if self._stream is not None:
            self._stream.close()
        self.mixer.close()
