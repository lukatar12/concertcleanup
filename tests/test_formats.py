"""CUE sheets and MP3 export (needs ffmpeg, no models)."""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from vhs_concert_remaster import audio_io, cue
from vhs_concert_remaster.cli import main

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is required")
SR = 44100
TONES = (220.0, 330.0, 440.0)  # one tone per track, so a track is recognised by its pitch
STARTS = (0.0, 4.0, 9.5)  # seconds; the album is 14 s long
TOTAL = 14.0


def _album(tmp_path, suffix: str = ".flac", bits: str = "PCM_24"):
    t = np.arange(int(TOTAL * SR)) / SR
    audio = np.zeros_like(t)
    for start, end, freq in zip(STARTS, (*STARTS[1:], TOTAL), TONES):
        sel = (t >= start) & (t < end)
        audio[sel] = 0.3 * np.sin(2 * np.pi * freq * t[sel])
    wav = tmp_path / "album.wav"
    sf.write(wav, np.stack([audio, audio * 0.5], axis=1), SR, subtype=bits)
    target = tmp_path / f"album{suffix}"
    if suffix != ".wav":
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), str(target)], check=True)
        wav.unlink()
    return target


def _sheet(tmp_path, file_line: str, encoding: str = "utf-8") -> "cue.Path":
    text = f'''REM GENRE Classical
PERFORMER "Orchestre de l'Opéra"
TITLE "Trois pièces"
FILE "{file_line}" WAVE
  TRACK 01 AUDIO
    TITLE "Prélude"
    INDEX 01 00:00:00
  TRACK 02 AUDIO
    TITLE "Menuet: très lent"
    PERFORMER "Soloist"
    INDEX 00 00:03:37
    INDEX 01 00:04:00
  TRACK 03 AUDIO
    TITLE "Finale"
    INDEX 01 00:09:37
'''
    path = tmp_path / "album.cue"
    path.write_bytes(text.encode(encoding))
    return path


def _pitch(path) -> float:
    audio, sr = audio_io.read(path)
    spectrum = np.abs(np.fft.rfft(audio[0, sr // 2 : -sr // 2] if audio.shape[1] > 2 * sr else audio[0]))
    return float(np.fft.rfftfreq(audio[0, sr // 2 : -sr // 2].size if audio.shape[1] > 2 * sr else audio.shape[1], 1 / sr)[np.argmax(spectrum)])


@pytest.mark.parametrize("suffix,encoding", [(".flac", "utf-8"), (".wv", "cp1252"), (".wav", "utf-8-sig")])
def test_cue_tracks_are_read_from_one_album_file(tmp_path, suffix, encoding):
    album = _album(tmp_path, suffix)
    # the sheet still names the original .wav, as sheets written before compression do
    tracks = cue.parse(_sheet(tmp_path, "album.wav", encoding))
    assert [t.number for t in tracks] == [1, 2, 3]
    assert tracks[0].title == "Prélude" and tracks[1].title == "Menuet: très lent"
    assert tracks[0].performer == "Orchestre de l'Opéra" and tracks[1].performer == "Soloist"
    assert all(t.file == album for t in tracks)
    assert tracks[1].start == pytest.approx(4.0) and tracks[2].start == pytest.approx(9.0 + 37 / 75)
    assert tracks[0].end == pytest.approx(3.0 + 37 / 75)  # ends at the next track's pre-gap
    assert tracks[1].end == pytest.approx(9.0 + 37 / 75) and tracks[2].end is None
    assert "Menuet_ très lent" in tracks[1].filename  # no characters a file name cannot have

    for track, tone, length in zip(tracks, TONES, (3.49, 5.49, 4.51)):
        out = cue.extract(track, tmp_path / "cut")
        info = sf.info(out)
        assert info.samplerate == SR and info.channels == 2 and info.subtype == "PCM_24"  # lossless, depth kept
        assert info.frames / SR == pytest.approx(length, abs=0.05)
        assert _pitch(out) == pytest.approx(tone, abs=2.0)  # the right music, not the neighbour's
    again = cue.extract(tracks[0], tmp_path / "cut")
    assert again.stat().st_mtime == (tmp_path / "cut" / f"{tracks[0].filename}.flac").stat().st_mtime  # reused, not redone


def test_cue_errors_are_explained(tmp_path):
    with pytest.raises(ValueError, match="not in"):
        cue.parse(_sheet(tmp_path, "missing.ape"))
    empty = tmp_path / "empty.cue"
    empty.write_text('FILE "x.wav" WAVE\n', "utf-8")
    _album(tmp_path, ".flac").rename(tmp_path / "x.flac")
    with pytest.raises(ValueError, match="no tracks"):
        cue.parse(empty)


def test_cli_lists_cue_tracks(tmp_path, capsys):
    _album(tmp_path, ".flac")
    sheet = _sheet(tmp_path, "album.flac")
    assert main([str(sheet)]) == 0
    listed = capsys.readouterr().out
    assert "3 tracks" in listed and "02. Menuet" in listed and "--track" in listed
    with pytest.raises(SystemExit, match="no track"):
        main([str(sheet), "--track", "9", "-o", str(tmp_path / "out")])


def test_mp3_export(tmp_path):
    t = np.arange(SR * 3) / SR
    source = tmp_path / "master.wav"
    sf.write(source, np.stack([0.3 * np.sin(2 * np.pi * 440 * t), 0.2 * np.sin(2 * np.pi * 660 * t)], axis=1), 48000, subtype="PCM_24")
    target = audio_io.export_mp3(source, tmp_path / "out" / "master.mp3", 320, title="Rondo", artist="Me")
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,sample_rate,channels,bit_rate:format_tags=title,artist",
                            "-of", "default=nw=1", str(target)], capture_output=True, text=True).stdout  # fmt: skip
    assert "codec_name=mp3" in probe and "sample_rate=48000" in probe and "channels=2" in probe and "bit_rate=320000" in probe
    assert "TAG:title=Rondo" in probe and "TAG:artist=Me" in probe
    decoded, info = audio_io.load(target)
    assert info.duration == pytest.approx(3.0 * SR / 48000, abs=0.1) and decoded.shape[0] == 2
    with pytest.raises(ValueError):
        audio_io.export_mp3(source, tmp_path / "bad.mp3", 999)


def test_cue_text_encodings(tmp_path):
    _album(tmp_path, ".flac")
    for encoding, title in (("cp1251", "Времена года"), ("utf-16", "Прелюдия"), ("cp1252", "Élégie"), ("utf-8", "ქართული")):
        sheet = tmp_path / "album.cue"
        lines = ['FILE "album.flac" WAVE', "  TRACK 01 AUDIO", f'    TITLE "{title}"', "    INDEX 01 00:00:00", ""]
        sheet.write_bytes(chr(10).join(lines).encode(encoding))
        assert cue.parse(sheet)[0].title == title, encoding
