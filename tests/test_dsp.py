"""Fast tests for the DSP stages and plumbing (no model downloads, no GPU)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
import synth  # noqa: E402

from vhs_concert_remaster import audio_io  # noqa: E402
from vhs_concert_remaster.chunking import overlap_add  # noqa: E402
from vhs_concert_remaster.cli import _parser, build_config  # noqa: E402
from vhs_concert_remaster.pipeline import orchestra_remaster as pipeline  # noqa: E402
from vhs_concert_remaster.presets import RemasterConfig, get_preset  # noqa: E402
from vhs_concert_remaster.stages import cleanup, master, separation, superres, upmix  # noqa: E402

SR = 48000


def rms_db(x) -> float:
    return float(20 * np.log10(np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2)) + 1e-12))


def tone_db(x, sr, freq) -> float:
    t = np.arange(x.size) / sr
    return float(20 * np.log10(2 * abs(np.mean(x * np.exp(-2j * np.pi * freq * t))) + 1e-12))


@pytest.mark.parametrize("total,chunk,overlap", [(100_000, 30_000, 3_000), (29_999, 30_000, 3_000), (61_234, 20_000, 10_000)])
def test_overlap_add_is_transparent(total, chunk, overlap):
    x = np.random.default_rng(0).standard_normal((2, total)).astype(np.float32)
    assert np.allclose(overlap_add(x, lambda c: c, chunk, overlap), x, atol=1e-6)


def test_highpass_removes_rumble_keeps_music():
    t = np.arange(SR * 4) / SR
    x = (0.3 * np.sin(2 * np.pi * 14 * t) + 0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)[None]
    y = cleanup.highpass(x, SR, 30.0)[0]
    assert tone_db(y, SR, 14) < tone_db(x[0], SR, 14) - 40
    assert abs(tone_db(y, SR, 440) - tone_db(x[0], SR, 440)) < 0.1


@pytest.mark.parametrize("mains", [50.2, 59.8])
def test_hum_is_found_and_notched(mains):
    rng = np.random.default_rng(1)
    t = np.arange(SR * 30) / SR
    x = 0.02 * rng.standard_normal(t.size) + 0.2 * np.sin(2 * np.pi * 440 * t) * (np.sin(2 * np.pi * 0.3 * t) > 0)
    x += 0.03 * np.sin(2 * np.pi * mains * t) + 0.02 * np.sin(2 * np.pi * 3 * mains * t)
    x = x.astype(np.float32)[None]
    report = cleanup.detect_hum(x, SR)
    assert report.fundamental == pytest.approx(mains, abs=0.3)
    assert len(report.notched) >= 2
    y = cleanup.notch(x, SR, report.notched)[0]
    assert tone_db(y, SR, mains) < tone_db(x[0], SR, mains) - 20
    assert tone_db(y, SR, 3 * mains) < tone_db(x[0], SR, 3 * mains) - 20


def test_no_hum_means_no_notches():
    x = synth.make_concert(20.0, SR, degrade=False)[None]
    x = x + 0.005 * np.random.default_rng(2).standard_normal(x.shape).astype(np.float32)
    assert cleanup.detect_hum(x, SR).notched == []


def test_spectral_denoise_lowers_hiss_not_music():
    rng = np.random.default_rng(3)
    t = np.arange(SR * 12) / SR
    music = 0.25 * np.sin(2 * np.pi * 440 * t) * (t > 4)  # four seconds of bare tape, then a note
    x = (music + 0.01 * rng.standard_normal(t.size)).astype(np.float32)[None]
    profile = cleanup.estimate_noise_profile(x, SR)
    y = cleanup.spectral_denoise(x, SR, 14.0, profile)[0]
    assert rms_db(y[SR : 3 * SR]) < rms_db(x[0, SR : 3 * SR]) - 10  # hiss down by close to the limit
    assert abs(tone_db(y[5 * SR :], SR, 440) - tone_db(x[0, 5 * SR :], SR, 440)) < 0.5  # the note is untouched


def test_widening_is_exactly_mono_compatible():
    m = np.random.default_rng(4).standard_normal(SR * 2).astype(np.float32) * 0.1
    for width in (0.0, 0.4, 1.0):
        stereo = upmix.widen(m, SR, width)
        assert np.allclose((stereo[0] + stereo[1]) / 2, m, atol=1e-6)
    assert 0.7 < upmix.stereo_correlation(upmix.widen(m, SR, 1.0)) < upmix.stereo_correlation(upmix.widen(m, SR, 0.2)) < 1.0


def test_widening_cannot_throw_a_single_tone_to_one_side():
    """A held note is one frequency. Whatever its pitch, full width may lean it only a few dB left or
    right; otherwise vibrato makes it swing across the stage (heard as the sound circling)."""
    t = np.arange(SR) / SR
    worst = 0.0
    for freq in np.geomspace(250, 6000, 60):
        stereo = upmix.widen(np.sin(2 * np.pi * freq * t).astype(np.float32) * 0.1, SR, 1.0)[:, SR // 2 :]
        worst = max(worst, abs(rms_db(stereo[0]) - rms_db(stereo[1])))
    assert worst < 6.0


def test_pan_moves_the_image():
    m = np.ones((2, 100), dtype=np.float32)
    right = upmix.pan(m, 0.15)
    assert right[1, 0] > right[0, 0]
    assert np.allclose(upmix.pan(m, 0.0), m)
    assert np.allclose(np.sum(right[:, 0] ** 2), 2.0, atol=1e-5)  # constant power


def test_hall_ir_decay_and_true_stereo():
    for rt60 in (1.5, 2.5):
        ir = upmix.generate_hall_ir(SR, rt60, 0.8)
        assert ir.shape[0] == 4
        energy = ir[0].astype(np.float64) ** 2 + ir[3].astype(np.float64) ** 2
        edc = 10 * np.log10(np.cumsum(energy[::-1])[::-1] / energy.sum() + 1e-12)
        measured = 2 * (np.argmax(edc < -35) - np.argmax(edc < -5)) / SR
        assert measured == pytest.approx(rt60, rel=0.2)
        assert abs(np.corrcoef(ir[0], ir[3])[0, 1]) < 0.2  # left and right fields are decorrelated


def test_custom_ir_layouts(tmp_path):
    for channels in (1, 2, 4):
        path = tmp_path / f"ir{channels}.wav"
        sf.write(path, np.random.default_rng(5).standard_normal((4410, channels)) * 0.1, 44100)
        assert upmix.load_ir(path, SR).shape == (4, 4800)
    out = upmix.convolve_hall(np.ones((2, 1000), dtype=np.float32), upmix.load_ir(path, SR))
    assert out.shape == (2, 1000)


def test_master_hits_target_peak():
    x = np.random.default_rng(6).standard_normal((2, SR * 2)).astype(np.float32) * 0.01
    out, report = master.master(x, SR, target_peak_db=-1.0)
    assert np.max(np.abs(out)) <= 10 ** (-1.0 / 20) + 1e-4
    assert report.peak_db == pytest.approx(-1.0, abs=0.3)


def test_max_fft_grouping_does_not_double_shared_content():
    a = np.random.default_rng(7).standard_normal((1, SR)).astype(np.float32) * 0.1
    assert rms_db(separation.combine_max_fft([a, a])) == pytest.approx(rms_db(a), abs=0.2)


def test_band_splice_keeps_the_original_low_band():
    rng = np.random.default_rng(8)
    dry = rng.standard_normal(SR * 2).astype(np.float32) * 0.1
    assert np.allclose(superres.splice_bands(dry, dry, SR, 8000), dry, atol=1e-4)
    wet = rng.standard_normal(SR * 2).astype(np.float32) * 0.1  # unrelated "generated" audio
    out = superres.splice_bands(dry, wet, SR, 8000)
    from scipy import signal

    low = signal.sosfiltfilt(signal.butter(8, 6000, fs=SR, output="sos"), out - dry)
    assert rms_db(low) < rms_db(dry) - 40


def test_cli_flags_reach_the_config():
    args = _parser().parse_args(
        ["x.wav", "--preset", "orchestra-piano", "--stereo-width", "0.6", "--hall-reverb", "0.3", "--piano-boost", "3.5",
         "--pan", "strings=-0.2", "--enhance", "piano=0.25", "--no-superres", "--vocals"]
    )  # fmt: skip
    cfg = build_config(args)
    assert (cfg.stereo_width, cfg.hall_reverb, cfg.superres) == (0.6, 0.3, False)
    assert cfg.stems["piano"].gain_db == 3.5 and cfg.stems["piano"].enhance == 0.25
    assert cfg.stems["strings"].pan == -0.2 and "vocals" in cfg.stems
    assert RemasterConfig.from_dict(json.loads(json.dumps(cfg.to_dict()))).to_dict() == cfg.to_dict()


def _fake_work(job: Path, seconds: float = 3.0) -> RemasterConfig:
    """Work files as stages 1-3 would leave them, so stages 4-5 can be tested without any model."""
    cfg = get_preset("orchestra-piano")
    n = int(seconds * SR)
    rng = np.random.default_rng(9)
    for name in [*cfg.stems, pipeline.RESIDUAL]:
        audio_io.save(job / "work" / "dry" / f"{name}.flac", rng.standard_normal((1, n)).astype(np.float32) * 0.05)
    for name in ("piano", "strings", "winds_brass"):
        audio_io.save(job / "work" / "sr" / f"{name}.flac", rng.standard_normal((1, n)).astype(np.float32) * 0.05)
    audio_io.save(job / "work" / "original.flac", rng.standard_normal((1, n)).astype(np.float32) * 0.05)
    (job / "work" / "state.json").write_text(json.dumps({"frames": n, "mono_source": True, "name": "t"}), "utf-8")
    return cfg


def test_remix_writes_24bit_48k_stereo_and_mono_compatible_stems(tmp_path):
    cfg = _fake_work(tmp_path)
    result = pipeline.remix(tmp_path, cfg, "t")
    for path in (result.master_wav, result.master_flac):
        info = sf.info(path)
        assert (info.samplerate, info.channels, info.subtype) == (48000, 2, "PCM_24")
    assert set(result.stems) == {*cfg.stems, pipeline.RESIDUAL, pipeline.HALL}
    for path in result.stems.values():
        info = sf.info(path)
        assert (info.samplerate, info.channels, info.frames) == (48000, 2, int(3.0 * SR))
    # the piano preset sits left of centre, winds/brass right of centre
    piano, _ = audio_io.read(result.stems["piano"])
    winds, _ = audio_io.read(result.stems["winds_brass"])
    assert rms_db(piano[0]) > rms_db(piano[1]) and rms_db(winds[1]) > rms_db(winds[0])


def test_remix_respects_gain_mute_and_residual(tmp_path):
    cfg = _fake_work(tmp_path)
    cfg.bus_compressor = cfg.limiter = cfg.superres = False
    cfg.hall_reverb = 0.0
    cfg.residual_db, cfg.residual_bass_hz = -24.0, 0.0
    base = pipeline.remix(tmp_path, cfg, "t")
    assert pipeline.HALL not in base.stems
    residual, _ = audio_io.read(base.stems[pipeline.RESIDUAL])
    strings, _ = audio_io.read(base.stems["strings"])
    # compare the mono fold-downs: widening adds side energy but never changes the mono sum
    assert rms_db(residual.mean(axis=0)) == pytest.approx(rms_db(strings.mean(axis=0)) - 24.0, abs=0.5)
    cfg.stems["strings"].mute = True
    cfg.residual_db = -120.0
    muted = pipeline.remix(tmp_path, cfg, "t")
    assert "strings" not in muted.stems and pipeline.RESIDUAL not in muted.stems


def test_live_engine_matches_the_offline_mix(tmp_path):
    from vhs_concert_remaster.engine import BLOCK, LiveMixer

    cfg = _fake_work(tmp_path)
    cfg.bus_compressor = cfg.limiter = False  # then master == staged mix x make-up gain, which is what the engine plays
    result = pipeline.remix(tmp_path, cfg, "t")
    master, _ = audio_io.read(result.master_wav)
    mixer = LiveMixer(tmp_path, cfg)
    mixer.live.mode = "live"
    live = np.concatenate([mixer.render(s, BLOCK) for s in range(0, mixer.frames, BLOCK)], axis=1)[:, : mixer.frames]
    assert rms_db(live - master) < rms_db(master) - 50

    mixer.live.mode = "master"  # B plays the rendered file sample for sample
    assert np.allclose(mixer.render(4800, BLOCK), master[:, 4800 : 4800 + BLOCK], atol=1e-6)

    mixer.live.mode = "live"  # solo one stem with the hall muted: only that stem is left
    mixer.reset()
    mixer.live.solo, mixer.live.hall_mute = {"piano"}, True
    solo = np.concatenate([mixer.render(s, BLOCK) for s in range(0, mixer.frames, BLOCK)], axis=1)[:, : mixer.frames]
    piano, _ = audio_io.read(result.stems["piano"])
    assert rms_db(solo - piano) < rms_db(piano) - 50
    mixer.close()


def test_gui_opens_a_result_and_edits_reach_the_config(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from vhs_concert_remaster.gui import LabeledSlider, MainWindow

    cfg = _fake_work(tmp_path)
    pipeline.remix(tmp_path, cfg, "t")
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "models", tmp_path / "out", "cpu")
    window.open_job(tmp_path)  # config comes back from report.json
    assert window.mix_box.isEnabled() and window.player.mixer.live.mode == "master"
    assert list(window.player.mixer.dry) == list(cfg.stems)
    sliders = window.mix_box.findChildren(LabeledSlider)
    sliders[0].slider.setValue(sliders[0].slider.value() + 2)  # piano volume +1 dB
    assert window.cfg.stems["piano"].gain_db == pytest.approx(cfg.stems["piano"].gain_db + 1.0)
    assert window._stale
    window.mode_buttons["live"].click()
    assert window.player.mixer.live.mode == "live"
    window.close()
    app.processEvents()


def test_section_remainder_keeps_the_family_total(monkeypatch):
    rng = np.random.default_rng(11)
    raw = {name: rng.standard_normal((1, 4096)).astype(np.float32) * 0.1 for name in ("bowed_strings", "violin", "cello", "piano")}
    monkeypatch.setattr(separation, "_run_model", lambda spec, manager, mix, stems, *a, **k: {s: raw[s] for s in stems})
    mix = (raw["bowed_strings"] + raw["piano"] + 0.01).astype(np.float32)
    groups = {"violins": ("violin",), "cellos": ("cello",), "strings": ("bowed_strings",), "piano": ("piano",)}
    stems, residual, parents = separation.separate_groups(mix, groups, None, subtract={"strings": ("violins", "cellos")})
    assert np.allclose(stems["violins"] + stems["cellos"] + stems["strings"], raw["bowed_strings"], atol=1e-6)
    assert np.allclose(parents["strings"], raw["bowed_strings"]) and set(parents) == {"strings"}
    assert np.allclose(residual, 0.01, atol=1e-5)  # nothing is counted twice


def test_register_tilt_moves_lows_right_and_keeps_the_mono_sum():
    from scipy import signal

    mono = np.random.default_rng(12).standard_normal(SR * 3) * 0.1
    plain = upmix.stage_mono(mono, SR, 0.5, 0.0)
    assert np.allclose((plain[0] + plain[1]) / 2, mono, atol=1e-6)  # no tilt: exactly the input
    tilted = upmix.stage_mono(mono, SR, 0.5, 0.4)

    def right_minus_left(lo, hi):
        sos = signal.butter(4, [lo, hi], "bandpass", fs=SR, output="sos")
        return rms_db(signal.sosfilt(sos, tilted[1])) - rms_db(signal.sosfilt(sos, tilted[0]))

    assert right_minus_left(60, 200) > 3 and right_minus_left(2000, 8000) < -2
    impulse = np.zeros(SR)
    impulse[0] = 1.0
    centre, _ = upmix.RegisterTilt(SR).process(impulse, 0.4)
    response = 20 * np.log10(np.abs(np.fft.rfft(centre))[20:20000])
    assert np.max(np.abs(response)) < 0.01  # the mono fold-down has a flat frequency response


def test_seated_preset_is_consistent_and_live_matches_offline(tmp_path):
    from vhs_concert_remaster.engine import BLOCK, LiveMixer

    cfg = get_preset("orchestra-seated")
    for name, stem in cfg.stems.items():
        assert all(child in cfg.stems and not cfg.stems[child].subtract for child in stem.subtract), name
        assert -1 <= stem.pan <= 1 and stem.family in ("strings", "woodwind", "brass", "percussion", "keys")
    n = SR * 2
    rng = np.random.default_rng(13)
    for name in [*cfg.stems, pipeline.RESIDUAL]:
        audio_io.save(tmp_path / "work" / "dry" / f"{name}.flac", rng.standard_normal((1, n)).astype(np.float32) * 0.02)
    audio_io.save(tmp_path / "work" / "original.flac", rng.standard_normal((1, n)).astype(np.float32) * 0.05)
    (tmp_path / "work" / "state.json").write_text(json.dumps({"frames": n, "mono_source": True, "name": "t"}), "utf-8")
    cfg.bus_compressor = cfg.limiter = False
    result = pipeline.remix(tmp_path, cfg, "t")
    violins, _ = audio_io.read(result.stems["violins"])
    basses, _ = audio_io.read(result.stems["basses"])
    assert rms_db(violins[0]) > rms_db(violins[1]) and rms_db(basses[1]) > rms_db(basses[0])  # violins left, basses right
    master, _ = audio_io.read(result.master_wav)
    mixer = LiveMixer(tmp_path, cfg)
    mixer.live.mode = "live"
    live = np.concatenate([mixer.render(s, BLOCK) for s in range(0, mixer.frames, BLOCK)], axis=1)[:, : mixer.frames]
    assert rms_db(live - master) < rms_db(master) - 50  # tilt included
    mixer.close()


def test_stage_view_drag_sets_pan_and_depth(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from vhs_concert_remaster.gui import SEND_BACK, StageView

    app = QApplication.instance() or QApplication([])
    cfg = get_preset("orchestra-seated")
    view = StageView()
    view.resize(900, 320)
    view.set_stems(cfg.stems, set())
    view.show()
    moved = []
    view.moved.connect(moved.append)
    start = view._point(cfg.stems["harp"]).toPoint()
    area = view._area()
    target = QPointF(area.right(), area.top()).toPoint()  # far right, back wall
    QTest.mousePress(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start)
    QTest.mouseMove(view, target)
    QTest.mouseRelease(view, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, target)
    app.processEvents()
    assert moved and moved[-1] == "harp"
    assert cfg.stems["harp"].pan == pytest.approx(1.0, abs=0.02) and cfg.stems["harp"].hall_send == pytest.approx(SEND_BACK, abs=0.03)
    view.close()


def test_select_stems_keeps_only_the_chosen_instruments():
    from vhs_concert_remaster.presets import select_stems

    cfg = select_stems(get_preset("orchestra-seated"), ["piano", "violins", "cellos", "strings"])
    assert list(cfg.stems) == ["violins", "cellos", "strings", "piano"]  # preset order
    assert cfg.stems["strings"].subtract == ("violins", "cellos")  # unchosen instruments are no longer subtracted
    with pytest.raises(ValueError):
        select_stems(get_preset("solo-piano"), ["violins"])
    args = _parser().parse_args(["x.wav", "--preset", "piano-strings", "--stems", "piano", "violins"])
    assert list(build_config(args).stems) == ["piano", "violins"]


def test_empty_stems_get_no_file_and_stay_in_the_residual(tmp_path, monkeypatch):
    rng = np.random.default_rng(21)
    n = audio_io.MODEL_SR * 2
    from scipy import signal

    sos = signal.butter(8, 12000, fs=audio_io.MODEL_SR, output="sos")  # keep clear of the resampler's transition band

    def noise(level):
        return (signal.sosfiltfilt(sos, rng.standard_normal((1, n))) * level).astype(np.float32)

    piano, violins = noise(0.1), noise(0.05)
    leak = noise(0.0005)  # 46 dB below the piano: "not in the recording"
    mix = piano + violins + leak
    source = tmp_path / "in.wav"
    sf.write(source, mix.T, audio_io.MODEL_SR, subtype="FLOAT")
    raw = {"piano": piano, "violin": violins, "viola": leak, "cello": leak * 0.5, "double-bass": leak * 0.1, "bowed_strings": violins + leak}
    monkeypatch.setattr(separation, "_run_model", lambda spec, manager, m, stems, *a, **k: {x: raw[x][:, : m.shape[1]] for x in stems})
    cfg = get_preset("piano-strings")
    cfg.highpass_hz, cfg.hum, cfg.denoise, cfg.superres, cfg.tone = 0.0, "off", False, False, "off"
    state = pipeline.prepare(source, cfg, tmp_path / "job", tmp_path / "models", "cpu")
    assert state["stems"] == ["piano", "violins"]
    # too faint to be real, plus the score-only first / second violins (no score was given)
    assert set(state["dropped_stems"]) == {"violas", "cellos", "basses", "strings", "violins1", "violins2"}
    assert sorted(p.stem for p in (tmp_path / "job" / "work" / "dry").glob("*.flac")) == ["piano", "residual", "violins"]
    total = sum(audio_io.read(p)[0] for p in (tmp_path / "job" / "work" / "dry").glob("*.flac"))
    reference = audio_io.resample(mix, audio_io.MODEL_SR, SR)
    assert rms_db(total[:, : reference.shape[1]] - reference[:, : total.shape[1]]) < rms_db(reference) - 40  # nothing lost
    result = pipeline.remix(tmp_path / "job", cfg, "in")
    assert set(result.stems) == {"piano", "violins", pipeline.RESIDUAL, pipeline.HALL}


def test_programme_bandwidth_sees_through_hiss():
    from scipy import signal

    rng = np.random.default_rng(22)
    t = np.arange(SR * 20) / SR
    # full-band "music": noise bursts whose level follows a phrase-like envelope
    music = rng.standard_normal(t.size) * 0.1 * np.clip(np.sin(2 * np.pi * 0.7 * t), 0, 1) ** 2
    hiss = 0.003 * rng.standard_normal(music.size)
    full = superres.programme_bandwidth(music + 1e-5 * rng.standard_normal(music.size), SR)
    limited = signal.sosfiltfilt(signal.butter(10, 7000, fs=SR, output="sos"), music) + hiss  # tape: 7 kHz + hiss to 24 kHz
    measured = superres.programme_bandwidth(limited, SR)
    assert 5000 <= measured <= 8500
    assert full > measured + 3000


def test_residual_bass_is_kept_whatever_the_residual_level(tmp_path):
    from scipy import signal

    cfg = _fake_work(tmp_path)
    t = np.arange(int(3.0 * SR)) / SR
    bass_and_air = (0.05 * np.sin(2 * np.pi * 50 * t) + 0.05 * np.sin(2 * np.pi * 3000 * t)).astype(np.float32)[None]
    audio_io.save(tmp_path / "work" / "dry" / f"{pipeline.RESIDUAL}.flac", bass_and_air)
    cfg.bus_compressor = cfg.limiter = False
    cfg.hall_reverb, cfg.residual_db = 0.0, -120.0  # residual "off": only its bass foundation remains
    result = pipeline.remix(tmp_path, cfg, "t")
    residual, _ = audio_io.read(result.stems[pipeline.RESIDUAL])
    gain = 10 ** (result.report["master"]["gain_db"] / 20)
    mono = residual.mean(axis=0)[SR:] / gain
    assert tone_db(mono, SR, 50) == pytest.approx(20 * np.log10(0.05), abs=0.5)  # 50 Hz untouched
    assert tone_db(mono, SR, 3000) < 20 * np.log10(0.05) - 60  # the rest is gone
    assert get_preset("piano-strings").residual_db == -6.0


def test_clean_full_band_recording_is_not_denoised(tmp_path, monkeypatch):
    rng = np.random.default_rng(31)
    t = np.arange(audio_io.MODEL_SR * 12) / audio_io.MODEL_SR
    music = (rng.standard_normal(t.size) * 0.1 * np.clip(np.sin(2 * np.pi * 0.7 * t), 0.02, 1) ** 2).astype(np.float32)
    source = tmp_path / "clean.wav"
    sf.write(source, music, audio_io.MODEL_SR, subtype="FLOAT")
    monkeypatch.setattr(separation, "_run_model", lambda spec, manager, m, stems, *a, **k: {x: m * 0.5 for x in stems})
    cfg = get_preset("solo-piano")
    cfg.superres, cfg.tone = False, "off"  # this test is about the hiss reducer only
    state = pipeline.prepare(source, cfg, tmp_path / "job", tmp_path / "models", "cpu")
    assert state["denoise"]["engine"] == "off" and "full-band" in state["denoise"]["reason"]
    original, _ = audio_io.read(tmp_path / "job" / "work" / "original.flac")
    cleaned, _ = audio_io.read(tmp_path / "job" / "work" / "cleaned.flac")
    quiet = slice(int(0.65 * SR), int(0.75 * SR))  # the envelope's quiet part: must not be pulled down
    assert rms_db(cleaned[0, quiet]) == pytest.approx(rms_db(original[0, quiet]), abs=0.5)


def test_mix_settings_round_trip_and_reuse_on_another_recording(tmp_path, monkeypatch):
    from vhs_concert_remaster import presets

    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    cfg = presets.select_stems(get_preset("orchestra-seated"), ["violins", "cellos", "strings", "piano"])
    cfg.stems["violins"].pan, cfg.stems["violins"].hall_send, cfg.stems["cellos"].gain_db = -0.62, 1.4, 3.5
    cfg.stems["piano"].mute, cfg.hall_reverb, cfg.residual_db, cfg.stereo_width = True, 0.31, -3.0, 0.55
    path = presets.save_mix(cfg, "Bach concertos")
    assert path == tmp_path / ".concert-remaster" / "mixes" / "Bach concertos.json"
    assert presets.list_mixes() == ["Bach concertos"]
    assert "source" not in json.loads(path.read_text("utf-8"))  # nothing about a particular recording

    # another recording, more instruments chosen: matching ones take the saved values, the rest are reported
    other = presets.select_stems(get_preset("orchestra-seated"), ["violins", "violas", "cellos", "strings", "piano"])
    untouched = presets.apply_mix(other, presets.load_mix("Bach concertos"))
    assert untouched == ["violas"]
    assert (other.stems["violins"].pan, other.stems["violins"].hall_send, other.stems["cellos"].gain_db) == (-0.62, 1.4, 3.5)
    assert other.stems["piano"].mute and (other.hall_reverb, other.residual_db, other.stereo_width) == (0.31, -3.0, 0.55)
    assert other.stems["violas"].pan == get_preset("orchestra-seated").stems["violas"].pan

    rebuilt = presets.config_from_mix(presets.load_mix(path))  # preset and instrument choice come back too
    assert rebuilt.preset == "orchestra-seated" and list(rebuilt.stems) == ["violins", "cellos", "strings", "piano"]
    with pytest.raises(ValueError):
        presets.load_mix("no such mix")

    args = _parser().parse_args(["x.wav", "--mix", "Bach concertos", "--hall-reverb", "0.1"])
    built = build_config(args)
    assert built.preset == "orchestra-seated" and list(built.stems) == ["violins", "cellos", "strings", "piano"]
    assert built.stems["violins"].pan == -0.62 and built.hall_reverb == 0.1  # explicit flags still win


def test_gui_saves_and_loads_mix_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    from PySide6.QtWidgets import QApplication, QInputDialog

    from vhs_concert_remaster import presets
    from vhs_concert_remaster.gui import MainWindow

    cfg = _fake_work(tmp_path)
    pipeline.remix(tmp_path, cfg, "t")
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "models", tmp_path / "out", "cpu")
    window.open_job(tmp_path)
    window.strip_controls["strings"]["pan"].slider.setValue(10)  # far left
    saved_pan = window.cfg.stems["strings"].pan
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("concerto mix", True))
    window.save_mix_button.click()
    assert presets.list_mixes() == ["concerto mix"] and window.mix_combo.findData("concerto mix") > 0

    window.strip_controls["strings"]["pan"].slider.setValue(190)  # move it away again...
    assert window.cfg.stems["strings"].pan != saved_pan
    monkeypatch.setattr(QInputDialog, "getItem", lambda *a, **k: ("concerto mix", True))
    window.load_mix_button.click()  # ...and load: config, slider and stage view come back
    assert window.cfg.stems["strings"].pan == saved_pan
    assert window.strip_controls["strings"]["pan"].value() == pytest.approx(saved_pan, abs=0.006)
    assert window._stale

    window.mix_combo.setCurrentIndex(window.mix_combo.findData("concerto mix"))  # for a new recording
    assert window.preset.currentText() == "orchestra-piano"
    assert all(check.isChecked() for check in window.stem_checks.values())
    window.close()
    app.processEvents()


def test_tone_restoration_lifts_a_dull_recording_towards_the_reference():
    from scipy import signal

    rng = np.random.default_rng(41)
    n = SR * 30
    # "well recorded" noise shaped like the reference, then dulled: -12 dB shelf above 3 kHz, brick wall at 9 kHz
    ref_f, ref_db = np.array(cleanup.REFERENCE_TILT).T
    # the reference is given per 1/3-octave band, whose width grows with frequency: a matching noise is
    # the reference tilt on top of pink noise (-3 dB per octave in power per Hz)
    grid = np.geomspace(20.0, SR / 2 - 1, 200)
    amp = 10 ** (np.interp(np.log2(grid), np.log2(ref_f), ref_db) / 20) / np.sqrt(grid / 500.0)
    shaped = signal.oaconvolve(rng.standard_normal(n), signal.firwin2(8191, np.r_[0, grid, SR / 2], np.r_[amp[0], amp, amp[-1]], fs=SR), "same")
    shaped /= np.std(shaped)
    shelf = signal.firwin2(2047, [0, 2000, 4000, 9000, 9500, SR / 2], [1, 1, 0.25, 0.25, 0, 0], fs=SR)
    dull = (signal.oaconvolve(shaped, shelf, "same") * 0.1).astype(np.float32)[None]
    centres, gain = cleanup.tone_curve(dull, SR, 9000.0, amount=1.0)
    assert 7 < gain[np.argmin(abs(centres - 5000))] < 14  # most of the 12 dB shelf comes back
    assert abs(gain[np.argmin(abs(centres - 400))]) < 2  # the mid-range anchor does not move
    restored = cleanup.apply_tone(dull, SR, centres, gain)

    def band(x, lo, hi):
        f, p = signal.welch(x[0], SR, nperseg=8192)
        return 10 * np.log10(p[(f >= lo) & (f < hi)].sum())

    assert band(restored, 4000, 7000) - band(dull, 4000, 7000) > 7
    assert abs(band(restored, 300, 700) - band(dull, 300, 700)) < 1.5
    assert band(restored, 12000, 20000) < band(restored, 300, 700) - 60  # nothing invented above the bandwidth

    flat, flat_gain = cleanup.tone_curve((shaped * 0.1).astype(np.float32)[None], SR, 20000.0, amount=1.0)
    assert np.max(np.abs(flat_gain)) < 3  # a recording that already matches is left alone


def test_stem_bandwidth_finds_where_a_stem_runs_out():
    from scipy import signal

    rng = np.random.default_rng(42)
    noise = rng.standard_normal(SR * 10)
    hollow = signal.sosfiltfilt(signal.butter(10, 4000, fs=SR, output="sos"), noise) + 1e-4 * noise  # empty above 4 kHz
    assert 3500 <= superres.stem_bandwidth(hollow, SR, 10000.0) <= 5700  # the band edge just above the 4 kHz roll-off
    assert superres.stem_bandwidth(noise, SR, 10000.0) == 10000.0  # never above the recording's own bandwidth


def test_generated_band_is_held_to_the_natural_slope():
    from scipy import signal

    rng = np.random.default_rng(51)
    n = SR * 6
    dry = signal.sosfiltfilt(signal.butter(10, 6000, fs=SR, output="sos"), rng.standard_normal(n)) * 0.05
    bright = dry + signal.sosfiltfilt(signal.butter(10, 6000, "highpass", fs=SR, output="sos"), rng.standard_normal(n)) * 0.05
    plain = superres.splice_bands(dry, bright, SR, 6000.0)
    tamed = superres.splice_bands(dry, bright, SR, 6000.0, tame=True)

    def band(x, lo, hi):
        f, p = signal.welch(x, SR, nperseg=8192)
        return 10 * np.log10(p[(f >= lo) & (f < hi)].sum())

    assert band(tamed, 7000, 12000) < band(plain, 7000, 12000) - 6  # as loud as the band below it: far too bright
    assert abs(band(tamed, 1000, 5000) - band(plain, 1000, 5000)) < 0.1  # the real band is untouched
    quiet = dry + (bright - dry) * 0.01  # already darker than the slope: left alone, never boosted
    assert np.allclose(superres.splice_bands(dry, quiet, SR, 6000.0, tame=True), superres.splice_bands(dry, quiet, SR, 6000.0), atol=1e-6)


def test_bandwidth_stops_at_a_codec_cliff_but_not_on_a_natural_roll_off():
    from scipy import signal

    rng = np.random.default_rng(61)
    t = np.arange(SR * 20) / SR
    music = rng.standard_normal(t.size) * np.clip(np.sin(2 * np.pi * 0.7 * t), 0.05, 1) ** 2  # level moves like music
    natural = signal.sosfiltfilt(signal.butter(1, 1500, fs=SR, output="sos"), music) * 0.2  # gentle 6 dB / octave
    assert superres.cliff_bandwidth(natural, SR) is None
    assert superres.programme_bandwidth(natural, SR) > 12000
    # "MP3 at a low bitrate": a brick wall at 3.2 kHz, with weak codec noise that follows the music up to 10 kHz
    wall = signal.sosfiltfilt(signal.butter(12, 3200, fs=SR, output="sos"), natural)
    codec = signal.sosfiltfilt(signal.butter(8, [3400, 10000], "bandpass", fs=SR, output="sos"), music) * 0.0004
    degraded = wall + codec
    assert 2600 <= superres.cliff_bandwidth(degraded, SR) <= 3700
    assert 2600 <= superres.programme_bandwidth(degraded, SR) <= 3700  # not fooled by the pulsing codec noise


def test_declip_rebuilds_chopped_peaks():
    t = np.arange(SR) / SR
    clean = (0.9 * np.sin(2 * np.pi * 220 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)
    clipped = np.clip(clean, -0.6, 0.6)[None]
    repaired, runs = cleanup.declip(clipped)
    assert runs > 50
    scale = np.dot(repaired[0], clean) / np.dot(repaired[0], repaired[0])  # declip rescales to keep headroom
    assert rms_db(repaired[0] * scale - clean) < rms_db(clipped[0] - clean) - 10  # much closer to the real waveform
    assert np.max(np.abs(repaired)) <= 0.971
    music_like = (np.random.default_rng(71).standard_normal(SR * 4) * 0.1).astype(np.float32)[None]
    untouched, none = cleanup.declip(music_like)  # peaks are rare, nothing piles up at the top: left alone
    assert none == 0 and np.array_equal(untouched, music_like)


def test_every_preset_only_asks_for_stems_the_model_has():
    from vhs_concert_remaster.models import MEGA_STEMS
    from vhs_concert_remaster.presets import PRESETS

    for name, cfg in PRESETS.items():
        for key, stem in cfg.stems.items():
            assert stem.sources and all(src in MEGA_STEMS for src in stem.sources), (name, key)
            assert all(child in cfg.stems and child != key for child in stem.subtract), (name, key)
            assert -1 <= stem.pan <= 1 and 0 <= stem.width <= 1 and 0.3 <= stem.hall_send <= 2.0, (name, key)
    jazz = get_preset("jazz-band", vocals=True)
    assert {"drums", "bass", "piano", "guitar", "saxophone", "trumpet", "trombone", "brass", "violin", "vocals"} <= set(jazz.stems)
    assert jazz.hall_rt60 < get_preset("orchestra-seated").hall_rt60  # a club, not a concert hall
    assert jazz.stems["piano"].pan < 0 < jazz.stems["guitar"].pan and jazz.stems["bass"].width == 0.0


def test_jazz_preset_mixes_and_places_the_band(tmp_path):
    cfg = get_preset("jazz-band")
    n = SR * 2
    rng = np.random.default_rng(81)
    for name in [*cfg.stems, pipeline.RESIDUAL]:
        audio_io.save(tmp_path / "work" / "dry" / f"{name}.flac", rng.standard_normal((1, n)).astype(np.float32) * 0.02)
    audio_io.save(tmp_path / "work" / "original.flac", rng.standard_normal((1, n)).astype(np.float32) * 0.05)
    (tmp_path / "work" / "state.json").write_text(json.dumps({"frames": n, "mono_source": True, "name": "t"}), "utf-8")
    result = pipeline.remix(tmp_path, cfg, "t")
    side = lambda stem: (lambda x: rms_db(x[1]) - rms_db(x[0]))(audio_io.read(result.stems[stem])[0])  # noqa: E731  right minus left
    assert side("piano") < -1 and side("guitar") > 1 and side("violin") < -1 and abs(side("drums")) < 1.5
    bass, _ = audio_io.read(result.stems["bass"])
    assert np.corrcoef(bass[0], bass[1])[0, 1] > 0.99  # the bass stays a point source


def test_separation_effort_sets_overlap_and_augmentation(tmp_path, monkeypatch):
    import sys
    import types

    seen = {}

    class FakeSeparator:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        def separate(self, mix, pbar=False, stems=None):
            for done in range(1, 7):
                seen["progress_callback"](done, 6)
            return {stem: np.zeros((mix.shape[-1], 2), dtype=np.float32) for stem in stems}

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "pymss", types.SimpleNamespace(MSSeparator=FakeSeparator))
    config = tmp_path / "model.yaml"
    config.write_text("audio:\n  chunk_size: 441000\n  n_fft: 2048\ninference:\n  chunk_size: 882000\n  num_overlap: 2\n", "utf-8")
    manager = types.SimpleNamespace(ensure=lambda spec, progress=None: (tmp_path / "w.ckpt", config))
    mix = np.zeros((2, 1000), dtype=np.float32)
    expected = {"fast": (220500, False), "normal": (None, False), "high": (661500, False), "best": (661500, True)}
    for effort, (overlap, augment) in expected.items():
        seen.clear()
        steps = []
        separation.separate_groups(mix, {"piano": ("piano",)}, manager, effort=effort, progress=lambda f, m: steps.append(f))
        assert seen["inference_params"].get("overlap_size") == overlap and seen["use_tta"] is augment, effort
        assert steps == sorted(steps) and steps[-1] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="effort"):
        separation.separate_groups(mix, {"piano": ("piano",)}, manager, effort="extreme")
    cfg = get_preset("orchestra")
    normal = cfg.cache_key(2)
    cfg.separation_effort = "high"
    assert "separation_effort" not in normal and cfg.cache_key(2) != normal and cfg.cache_key(1) == get_preset("orchestra").cache_key(1)


def test_piano_register_spread_puts_bass_left_and_treble_right():
    from scipy import signal

    piano = get_preset("solo-piano").stems["piano"]
    assert piano.tilt < 0 and get_preset("jazz-band").stems["piano"].tilt < 0
    mono = np.random.default_rng(14).standard_normal(SR * 3) * 0.1
    stereo = upmix.stage_mono(mono, SR, piano.width, piano.tilt)
    assert np.allclose((stereo[0] + stereo[1]) / 2, upmix.RegisterTilt(SR).process(mono, piano.tilt)[0], atol=1e-5)  # mono sum untouched

    def left_minus_right(lo, hi):
        sos = signal.butter(4, [lo, hi], "bandpass", fs=SR, output="sos")
        return rms_db(signal.sosfilt(sos, stereo[0])) - rms_db(signal.sosfilt(sos, stereo[1]))

    assert left_minus_right(60, 200) > 4 and left_minus_right(2000, 8000) < -2


def test_waveform_peaks_are_computed_and_cached(tmp_path):
    from vhs_concert_remaster.views import compute_peaks, load_peaks

    n = SR * 4
    audio = np.zeros((1, n), dtype=np.float32)
    audio[0, n // 2 :] = 0.5 * np.sin(np.arange(n - n // 2) * 0.05)  # silent first half, tone in the second
    audio_io.save(tmp_path / "a.flac", audio)
    peaks = compute_peaks(tmp_path / "a.flac", 100)
    assert peaks.shape == (100, 2) and np.abs(peaks[:49]).max() < 1e-4
    assert peaks[51:, 1].min() > 0.45 and peaks[51:, 0].max() < -0.45
    assert compute_peaks(tmp_path / "a.flac", 100, cancelled=lambda: True) is None
    cache = tmp_path / "peaks" / "a.npy"
    assert np.array_equal(load_peaks(tmp_path / "a.flac", cache, 100), peaks) and cache.is_file()
    np.save(cache, peaks * 0 + 0.25)  # a newer cache is trusted, an older one is not
    assert load_peaks(tmp_path / "a.flac", cache, 100)[0, 1] == pytest.approx(0.25)
    os.utime(cache, (0, 0))
    assert np.array_equal(load_peaks(tmp_path / "a.flac", cache, 100), peaks)


def test_gui_views_stay_in_step_with_the_mixer(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    import time

    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from vhs_concert_remaster.gui import MainWindow
    from vhs_concert_remaster.views import icon_for

    cfg = _fake_work(tmp_path)
    pipeline.remix(tmp_path, cfg, "t")
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "models", tmp_path / "out", "cpu")
    window.resize(1200, 900)
    window.open_job(tmp_path)
    window.show()
    tracks, stage, names = window.tracks, window.stage, list(window.player.mixer.dry)
    deadline = time.time() + 20
    while len(tracks.peaks) < len(names) and time.time() < deadline:
        app.processEvents()
    assert set(tracks.peaks) == set(names) and (tmp_path / "work" / "peaks" / f"{names[0]}.npy").is_file()
    assert tracks.height() == tracks.RULER + tracks.ROW * len(names) + 2
    assert not tracks.grab().isNull() and not stage.grab().isNull()  # both paint without error
    assert all(icon_for(name, window.cfg.stems[name])[0] for name in names)

    # click in the waveforms: the player seeks there
    wave = tracks._wave_rect()
    QTest.mouseClick(tracks, Qt.MouseButton.LeftButton, pos=QPoint(int(wave.left() + wave.width() * 0.5), int(wave.top() + 5)))
    assert window.player.position == pytest.approx(window.player.mixer.frames * 0.5, rel=0.02)

    # S and M in a track header drive the strip's own buttons, and so the engine and the config
    first = names[0]
    solo, mute = tracks._buttons(0)
    QTest.mouseClick(tracks, Qt.MouseButton.LeftButton, pos=solo.center().toPoint())
    assert window.strip_controls[first]["solo"].isChecked() and first in window.player.mixer.live.solo
    QTest.mouseClick(tracks, Qt.MouseButton.LeftButton, pos=mute.center().toPoint())
    assert window.cfg.stems[first].mute and window.strip_controls[first]["mute"].isChecked()
    QTest.mouseClick(tracks, Qt.MouseButton.LeftButton, pos=QPoint(60, int(tracks.RULER + tracks.ROW * 1.5)))
    assert tracks.current == names[1] and stage.current == names[1]  # a header click selects the instrument everywhere

    # the mouse wheel over an instrument on the stage changes its width; the strip's slider follows
    stem = window.cfg.stems[names[1]]
    before, point = stem.width, stage._point(stem)
    wheel = QWheelEvent(QPointF(point), QPointF(stage.mapToGlobal(point.toPoint())), QPoint(0, 0), QPoint(0, 120), Qt.MouseButton.NoButton,
                        Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)  # fmt: skip
    app.sendEvent(stage, wheel)
    changed = round(min(before + 0.05, 1.0), 2) if before < 1.0 else 1.0
    assert stem.width == pytest.approx(changed) and window.strip_controls[names[1]]["width"].value() == pytest.approx(stem.width)

    # the separation effort chosen in the window is what a new job would use
    window.effort.setCurrentIndex(window.effort.findData("high"))
    assert window.effort.currentData() == "high"
    window.view_buttons["tracks"].click()
    assert not tracks.isVisible() and stage.isVisible()
    window.close()
    app.processEvents()


def test_generated_highs_are_kept_even_and_under_a_ceiling():
    from scipy import signal

    rng = np.random.default_rng(21)
    n = SR * 20
    t = np.arange(n) / SR
    low = signal.sosfilt(signal.butter(6, 6000, "lowpass", fs=SR, output="sos"), rng.standard_normal(n)) * 0.1
    loudness = np.where(t < 10, 1.0, 0.1)  # a loud half, then a quiet half
    dry = low * loudness
    air = signal.sosfilt(signal.butter(6, 6500, "highpass", fs=SR, output="sos"), rng.standard_normal(n)) * 0.02
    air[SR * 2 : SR * 6] *= 6.0  # one stretch where the model overdid it
    wet = dry + air  # the same amount of new "air" over loud and quiet music alike

    def band_db(x, a, b, lo=6500, hi=11000):
        sos = signal.butter(4, [lo, hi], "bandpass", fs=SR, output="sos")
        return rms_db(signal.sosfilt(sos, x)[int(a * SR) : int(b * SR)])

    plain = superres.splice_bands(dry, wet, SR, 6000.0)
    even = superres.splice_bands(dry, wet, SR, 6000.0, tame=True)
    assert band_db(plain, 3, 5) - band_db(plain, 7.5, 9) > 10  # the overdone stretch stands out
    assert band_db(even, 3, 5) - band_db(even, 7.5, 9) < 1.5  # evened out
    assert band_db(plain, 12, 19) - band_db(plain, 7.5, 9) > -5  # as much air over the quiet half
    assert band_db(even, 12, 19) - band_db(even, 7.5, 9) < -12  # now it follows the music down
    assert np.all(np.abs(even) <= np.abs(plain).max() + 1e-6) and band_db(even, 0, 20) <= band_db(plain, 0, 20)  # only ever reduced
    assert band_db(even - dry, 0, 20, 100, 2000) < band_db(dry, 0, 20, 100, 2000) - 50  # the original is untouched

    gap = dry.copy()
    gap[: SR * 5] = 0.0  # digital silence, as between the tracks of an album
    assert np.all(np.isfinite(superres.splice_bands(gap, np.where(np.arange(n) < SR * 5, 0.0, wet), SR, 6000.0, tame=True)))
    capped = superres.splice_bands(dry, wet, SR, 6000.0, ceiling_hz=9000.0)
    assert band_db(capped, 0, 20, 7000, 8500) == pytest.approx(band_db(plain, 0, 20, 7000, 8500), abs=0.5)
    assert band_db(capped, 0, 20, 10500, 15000) < band_db(plain, 0, 20, 10500, 15000) - 20
    nothing = superres.splice_bands(dry, wet, SR, 6000.0, ceiling_hz=5000.0)
    assert band_db(nothing, 0, 20, 8000, 11000) < band_db(plain, 0, 20, 8000, 11000) - 20
    cfg = get_preset("orchestra")
    key = cfg.cache_key(1)
    cfg.sr_ceiling_hz = 12000.0
    assert cfg.cache_key(1) != key


def test_stems_are_added_one_at_a_time_and_mono_recordings_keep_mono_stems(monkeypatch):
    import sys
    import types

    rng = np.random.default_rng(31)
    parts = [rng.standard_normal((2, 1000)).astype(np.float32) for _ in range(5)]
    keep = [p.copy() for p in parts]
    assert np.allclose(separation.total(parts), np.sum(parts, axis=0), atol=1e-5)
    assert all(np.array_equal(a, b) for a, b in zip(parts, keep))  # the inputs are not modified
    assert separation.total([parts[0][:1], parts[1]]).shape == (2, 1000)  # mono + stereo still adds up

    class FakeSeparator:
        def __init__(self, **kwargs):
            pass

        def separate(self, mix, pbar=False, stems=None):
            mono = np.asarray(mix).reshape(-1)
            return {stem: np.stack([mono, mono], axis=1) * 0.25 for stem in stems}  # the model always answers in stereo

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "pymss", types.SimpleNamespace(MSSeparator=FakeSeparator))
    manager = types.SimpleNamespace(ensure=lambda spec, progress=None: ("w.ckpt", "missing.yaml"))
    mix = rng.standard_normal((1, 2000)).astype(np.float32)
    stems, residual, _ = separation.separate_groups(mix, {"piano": ("piano",), "violin": ("violin",)}, manager)
    assert all(a.shape == (1, 2000) for a in stems.values()) and residual.shape == (1, 2000)
    assert np.allclose(stems["piano"] + stems["violin"] + residual, mix, atol=1e-6)
