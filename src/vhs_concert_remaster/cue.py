"""CUE sheets: an album stored as one long audio file (FLAC, APE, WavPack, WAV, ...) plus a text index.

A sheet lists one or more ``FILE`` entries, each followed by ``TRACK`` entries with a start position
(``INDEX 01 mm:ss:ff``, 75 frames per second). A track ends where the next one in the same file
begins, or at the end of the file. This module reads the sheet and cuts a track out, losslessly, so
the rest of the app can treat it as an ordinary recording. Any format ffmpeg decodes will do.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

_AUDIO_GUESSES = (".flac", ".ape", ".wv", ".wav", ".tta", ".m4a", ".mp3", ".ogg", ".aiff", ".aif")


@dataclass
class CueTrack:
    number: int
    title: str
    performer: str
    file: Path  # the audio file this track lives in
    start: float  # seconds
    end: float | None  # seconds; None = to the end of the file

    @property
    def label(self) -> str:
        length = "" if self.end is None else f"  ({int(self.end - self.start) // 60}:{int(self.end - self.start) % 60:02d})"
        who = f" — {self.performer}" if self.performer else ""
        return f"{self.number:02d}. {self.title or 'Track ' + str(self.number)}{who}{length}"

    @property
    def filename(self) -> str:
        name = f"{self.number:02d} - {self.title}" if self.title else f"Track {self.number:02d}"
        return re.sub(r'[\\/:*?"<>|]+', "_", name).strip(" .")


def _read_text(path: Path) -> str:
    """Decode a sheet of unknown encoding: UTF-8 (with or without BOM), UTF-16 with BOM, else a
    Windows code page. Old sheets are rarely UTF-8; Cyrillic and Western ones are told apart by
    whether the non-ASCII bytes come in runs (words in another alphabet) or singly (accents)."""
    data = path.read_bytes()
    if data[:2] in (bytes([0xFF, 0xFE]), bytes([0xFE, 0xFF])):  # UTF-16 byte-order marks
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeError:
        pass
    high = [i for i, byte in enumerate(data) if byte >= 0xC0]
    in_runs = sum(1 for i in high if (i > 0 and data[i - 1] >= 0xC0) or (i + 1 < len(data) and data[i + 1] >= 0xC0))
    encoding = "cp1251" if high and in_runs / len(high) > 0.6 else "cp1252"
    return data.decode(encoding, errors="replace")


def _time(stamp: str) -> float:
    minutes, seconds, frames = (int(x) for x in stamp.split(":"))
    return minutes * 60 + seconds + frames / 75.0


def _unquote(text: str) -> str:
    text = text.strip()
    return text[1:-1] if len(text) >= 2 and text[0] == text[-1] == '"' else text


def _resolve(sheet: Path, name: str) -> Path:
    """The audio file named in the sheet; sheets are often left pointing at a .wav that was later compressed."""
    candidate = sheet.parent / name
    if candidate.is_file():
        return candidate
    for suffix in _AUDIO_GUESSES:
        other = candidate.with_suffix(suffix)
        if other.is_file():
            return other
    same_stem = [p for p in sheet.parent.glob(sheet.stem + ".*") if p.suffix.lower() in _AUDIO_GUESSES]
    if len(same_stem) == 1:
        return same_stem[0]
    raise ValueError(f'{sheet.name} refers to "{name}", which is not in {sheet.parent}')


def parse(path: str | Path) -> list[CueTrack]:
    """Read a CUE sheet and return its tracks in order."""
    path = Path(path)
    album_performer, current_file = "", None
    tracks: list[dict] = []
    for raw in _read_text(path).splitlines():
        line = raw.strip()
        key, _, rest = line.partition(" ")
        key = key.upper()
        if key == "FILE":
            name = rest.rsplit(" ", 1)[0] if rest.rstrip().rsplit(" ", 1)[-1].upper() in ("WAVE", "MP3", "AIFF", "BINARY", "FLAC") else rest
            current_file = _resolve(path, _unquote(name))
        elif key == "TRACK":
            if current_file is None:
                raise ValueError(f"{path.name}: TRACK before any FILE")
            number = int(rest.split()[0])
            tracks.append({"number": number, "title": "", "performer": "", "file": current_file, "start": None, "pregap": None})
        elif key == "TITLE" and tracks:
            tracks[-1]["title"] = _unquote(rest)
        elif key == "PERFORMER":
            if tracks:
                tracks[-1]["performer"] = _unquote(rest)
            else:
                album_performer = _unquote(rest)
        elif key == "INDEX" and tracks:
            index, stamp = rest.split()[:2]
            if int(index) == 1:
                tracks[-1]["start"] = _time(stamp)
                tracks[-1]["file"] = current_file  # INDEX 01 after a new FILE line: the track lives in that file
            elif int(index) == 0:
                tracks[-1]["pregap"] = _time(stamp)
    tracks = [t for t in tracks if t["start"] is not None]
    if not tracks:
        raise ValueError(f"{path.name} contains no tracks")
    out = []
    for i, t in enumerate(tracks):
        end = None
        if i + 1 < len(tracks) and tracks[i + 1]["file"] == t["file"]:
            nxt = tracks[i + 1]
            end = nxt["pregap"] if nxt["pregap"] is not None and nxt["pregap"] > t["start"] else nxt["start"]
        out.append(CueTrack(t["number"], t["title"], t["performer"] or album_performer, t["file"], t["start"], end))
    return out


def extract(track: CueTrack, out_dir: str | Path) -> Path:
    """Cut one track out of its album file into ``out_dir`` as FLAC (lossless; sample rate and bit depth kept).

    Returns the existing file if this track was already extracted from the same source.
    """
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg is required to read tracks from a CUE sheet but was not found on PATH.")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{track.filename}.flac"
    if target.is_file() and target.stat().st_mtime >= track.file.stat().st_mtime and target.stat().st_size > 1000:
        return target
    cmd = [exe, "-v", "error", "-nostdin", "-y", "-i", str(track.file), "-ss", f"{track.start:.6f}"]
    if track.end is not None:
        cmd += ["-to", f"{track.end:.6f}"]
    cmd += ["-map", "a:0", "-c:a", "flac", "-compression_level", "5"]
    if track.title:
        cmd += ["-metadata", f"title={track.title}"]
    if track.performer:
        cmd += ["-metadata", f"artist={track.performer}"]
    partial = target.with_suffix(".part.flac")
    proc = subprocess.run([*cmd, str(partial)], capture_output=True)
    if proc.returncode != 0 or not partial.is_file() or partial.stat().st_size < 1000:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"Could not read track {track.number} from {track.file.name}: {proc.stderr.decode(errors='replace')[-300:]}")
    partial.replace(target)
    return target
