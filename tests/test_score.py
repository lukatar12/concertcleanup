"""Score-informed splitting, tested without any model: a synthetic string section whose instruments have the
same timbre (so no separator could tell them apart) played with rubato against a strict-tempo MIDI score."""

from __future__ import annotations

import numpy as np
import pytest

from vhs_concert_remaster.stages import score as sc

SR = 44100


def _tone(pitch: int, seconds: float, rng) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    f0 = 440.0 * 2 ** ((pitch - 69) / 12)
    vibrato = 0.004 * np.sin(2 * np.pi * 5.5 * t + rng.uniform(0, 6))
    wave = sum(np.sin(2 * np.pi * f0 * h * t * (1 + vibrato)) / h for h in range(1, 12) if f0 * h < 9000)
    env = np.minimum(1, t / 0.04) * np.minimum(1, (seconds - t) / 0.08)
    return 0.1 * wave * env


# four voices of a string section: (track name, GM program, melody as MIDI pitches)
VOICES = {
    "Violin": (40, [76, 79, 81, 79, 77, 76, 74, 72, 74, 76, 77, 79, 81, 83, 84, 81]),
    "Viola": (41, [64, 62, 60, 62, 64, 65, 67, 65, 64, 62, 60, 59, 60, 62, 64, 60]),
    "Violoncello": (42, [48, 50, 52, 53, 55, 53, 52, 50, 48, 47, 45, 47, 48, 52, 55, 48]),
    "Contrabass": (43, [36, 36, 41, 41, 43, 43, 36, 36, 33, 33, 38, 38, 43, 43, 36, 36]),
}
BEAT = 0.5  # seconds per note in the score


def make_case(tmp_path, rubato: bool = True):
    """Returns (midi path, mix, {stem: audio}) where the performance wanders around the score tempo."""
    import pretty_midi

    rng = np.random.default_rng(5)
    midi = pretty_midi.PrettyMIDI()
    n_notes = len(next(iter(VOICES.values()))[1])
    # performed note boundaries: tempo drifts between 0.75x and 1.3x of the score, same for all players
    stretch = 1.0 + 0.3 * np.sin(np.linspace(0, 2.5 * np.pi, n_notes)) if rubato else np.ones(n_notes)
    bounds = np.concatenate([[0.4], 0.4 + np.cumsum(BEAT * stretch * 1.1)])  # also slower overall, with a lead-in
    total = int((bounds[-1] + 0.6) * SR)
    truth = {}
    for name, (program, pitches) in VOICES.items():
        instrument = pretty_midi.Instrument(program=program, name=name)
        audio = np.zeros(total)
        for i, pitch in enumerate(pitches):
            instrument.notes.append(pretty_midi.Note(velocity=80, pitch=pitch, start=i * BEAT, end=(i + 1) * BEAT))
            start = int(bounds[i] * SR)
            tone = _tone(pitch, bounds[i + 1] - bounds[i], rng)
            audio[start : start + tone.size] += tone
        midi.instruments.append(instrument)
        truth[sc.stem_for(name, program)] = audio.astype(np.float32)
    path = tmp_path / "quartet.mid"
    midi.write(str(path))
    mix = sum(truth.values()) + 0.002 * rng.standard_normal(total).astype(np.float32)
    return path, mix.astype(np.float32), truth


def sdr(estimate: np.ndarray, reference: np.ndarray) -> float:
    return float(10 * np.log10(np.sum(reference**2) / (np.sum((estimate - reference) ** 2) + 1e-12)))


def test_parts_are_recognised_by_name_and_program():
    assert sc.stem_for("Violino", 0) == "violins" and sc.stem_for("Viola", 0) == "violas"
    assert sc.stem_for("Violin I", 48) == "violins1" and sc.stem_for("Violin II", 48) == "violins2"
    assert sc.stem_for("Violino 2", 0) == "violins2" and sc.stem_for("Vln. 1", 0) == "violins1" and sc.stem_for("Violins", 0) == "violins"
    assert sc.stem_for("Violoncello", 0) == "cellos" and sc.stem_for("Contrabasso", 0) == "basses"
    assert sc.stem_for("Double Bass", 0) == "basses" and sc.stem_for("Bassoon 1", 0) == "bassoons"
    assert sc.stem_for("Bass Clarinet", 0) == "clarinets" and sc.stem_for("Corno in F", 0) == "horns"
    assert sc.stem_for("", 42) == "cellos" and sc.stem_for("Staff 3", 73) == "flutes"
    assert sc.stem_for("Drums", 0, is_drum=True) is None and sc.stem_for("Mystery", 120) is None
    with pytest.raises(ValueError):
        sc.load_score("score.pdf")


def test_alignment_follows_rubato(tmp_path):
    path, mix, _ = make_case(tmp_path)
    score = sc.load_score(path)
    assert [p.stem for p in score.parts] == ["violins", "violas", "cellos", "basses"]
    alignment = sc.align(mix, SR, score)
    n_notes = len(VOICES["Viola"][1])
    stretch = 1.0 + 0.3 * np.sin(np.linspace(0, 2.5 * np.pi, n_notes))
    true_onsets = 0.4 + np.concatenate([[0], np.cumsum(BEAT * stretch * 1.1)])[:-1]
    found = alignment.to_audio(np.arange(n_notes) * BEAT)
    assert np.median(np.abs(found - true_onsets)) < 0.08  # typical error well inside the mask tolerance
    assert np.max(np.abs(found - true_onsets)) < 0.35
    assert alignment.confidence > 0.7
    assert alignment.tempo_ratio == pytest.approx(1.1 * stretch.mean(), rel=0.1)


def test_score_splits_a_section_that_timbre_cannot(tmp_path):
    path, mix, truth = make_case(tmp_path)
    guide = sc.ScoreGuide.build(path, mix, SR)
    stems, remainder = guide.split(mix[None, :], ["violins", "violas", "cellos", "basses"])
    assert set(stems) == set(truth)
    assert np.allclose(sum(stems.values()) + remainder, mix[None, :], atol=1e-4)  # nothing lost, nothing invented
    for name, reference in truth.items():
        # before: each instrument is buried in the section (the mix is the only "stem" there is)
        assert sdr(stems[name][0], reference) > sdr(mix, reference) + 8, name
        assert sdr(stems[name][0], reference) > 4, name
    assert 20 * np.log10(np.std(remainder) / np.std(mix)) < -8  # the score accounts for most of the section
    assert guide.report["unrecognised_parts"] == [] and guide.report["confidence"] > 0.7


def test_only_instruments_in_the_score_are_split_out(tmp_path):
    path, mix, truth = make_case(tmp_path, rubato=False)
    guide = sc.ScoreGuide.build(path, mix, SR)
    stems, remainder = guide.split(mix[None, :], ["violins", "flutes"])  # no flute part in this score
    assert list(stems) == ["violins"]
    assert sdr(stems["violins"][0], truth["violins"]) > 4
    untouched, rest = guide.split(mix[None, :], ["flutes", "oboes"])
    assert untouched == {} and rest is not None and np.array_equal(rest, mix[None, :])


def test_pipeline_uses_the_score_to_divide_the_string_section(tmp_path, monkeypatch):
    """The fake separator behaves like the real one did on a string orchestra: everything in the section
    stem and in "violin", next to nothing in the other instruments. With the score, each gets its part."""
    import json

    import soundfile as sf

    from vhs_concert_remaster import audio_io
    from vhs_concert_remaster.pipeline import orchestra_remaster as pipeline
    from vhs_concert_remaster.presets import get_preset, select_stems
    from vhs_concert_remaster.stages import separation

    path, mix, truth = make_case(tmp_path)
    source = tmp_path / "performance.wav"
    sf.write(source, mix, SR, subtype="FLOAT")

    def fake_model(spec, manager, m, stems, *a, **k):
        section = m.copy()
        return {x: {"bowed_strings": section, "violin": section * 0.9}.get(x, section * 0.05) for x in stems}

    monkeypatch.setattr(separation, "_run_model", fake_model)

    def run(job, score):
        cfg = select_stems(get_preset("orchestra-seated"), ["violins", "violas", "cellos", "basses", "strings"])
        cfg.highpass_hz, cfg.hum, cfg.denoise, cfg.superres, cfg.tone = 0.0, "off", False, False, "off"
        cfg.empty_stem_db, cfg.score = -60.0, score
        state = pipeline.prepare(source, cfg, tmp_path / job, tmp_path / "models", "cpu")
        stems = {p.stem: audio_io.resample(audio_io.read(p)[0], 48000, SR)[0] for p in (tmp_path / job / "work" / "dry").glob("*.flac")}
        return state, stems

    def quality(stems):
        return {name: sdr(stems[name][: ref.size], ref[: stems[name].size]) for name, ref in truth.items() if name in stems}

    _, plain = run("plain", None)
    state, guided = run("guided", str(path))
    assert state["score"]["used"] and state["score"]["split"] == {"strings": ["violins", "violas", "cellos", "basses"]}
    before, after = quality(plain), quality(guided)
    for name in ("violas", "cellos", "basses"):
        assert after[name] > before[name] + 3 and after[name] > 3, (name, before[name], after[name])
    assert after["violins"] > before["violins"] + 4
    total = sum(guided.values())
    assert sdr(total[: mix.size], mix[: total.size]) > 30  # stems + remainder + residual still add up to the recording

    wrong = tmp_path / "other_piece.mid"  # a score of something else must be rejected, not applied
    import pretty_midi

    other = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=40, name="Violin")
    for i in range(40):
        inst.notes.append(pretty_midi.Note(velocity=80, pitch=61 + (i * 6) % 11, start=i * 0.21, end=i * 0.21 + 0.2))
    other.instruments.append(inst)
    other.write(str(wrong))
    state, _ = run("wrong", str(wrong))
    assert not state["score"]["used"] and any("does not match" in w for w in state["warnings"])
    json.dumps(state)  # the report stays serialisable


def test_recording_of_one_movement_is_found_inside_a_longer_score(tmp_path):
    """The score holds three "movements"; the recording plays only the middle one."""
    import pretty_midi

    path, mix, truth = make_case(tmp_path)
    one = pretty_midi.PrettyMIDI(str(path))
    length = one.get_end_time()
    whole = pretty_midi.PrettyMIDI()
    rng = np.random.default_rng(9)
    for source in one.instruments:
        instrument = pretty_midi.Instrument(program=source.program, name=source.name)
        for movement, shift in enumerate((0.0, length + 4.0, 2 * (length + 4.0))):
            for note in source.notes:
                # the outer movements are other music: same rhythm, different notes
                pitch = note.pitch if movement == 1 else int(np.clip(note.pitch + rng.integers(-6, 7), 24, 96))
                instrument.notes.append(pretty_midi.Note(velocity=80, pitch=pitch, start=note.start + shift, end=note.end + shift))
        whole.instruments.append(instrument)
    long_path = tmp_path / "whole_work.mid"
    whole.write(str(long_path))

    guide = sc.ScoreGuide.build(long_path, mix, SR)
    start, end = guide.report["score_span_s"]
    assert start == pytest.approx(length + 4.0, abs=0.6) and end == pytest.approx(2 * length + 4.0, abs=0.6)
    stems, remainder = guide.split(mix[None, :], list(truth))
    for name, reference in truth.items():
        assert sdr(stems[name][0], reference) > 4, name  # as good as with the one-movement score


def test_first_and_second_violins_get_their_own_stems_when_the_score_has_both(tmp_path, monkeypatch):
    import pretty_midi
    import soundfile as sf

    from vhs_concert_remaster import audio_io
    from vhs_concert_remaster.pipeline import orchestra_remaster as pipeline
    from vhs_concert_remaster.presets import get_preset
    from vhs_concert_remaster.stages import separation

    rng = np.random.default_rng(17)
    first, second = [79, 81, 83, 84, 83, 81, 79, 76, 79, 81, 83, 86], [67, 69, 71, 72, 71, 69, 67, 64, 62, 64, 66, 67]
    cello = [48, 48, 50, 52, 53, 52, 50, 48, 47, 48, 50, 43]
    midi = pretty_midi.PrettyMIDI()
    truth = {}
    total = int((len(first) * BEAT + 1.0) * SR)
    for name, stem, pitches in (("Violin I", "violins1", first), ("Violin II", "violins2", second), ("Violoncello", "cellos", cello)):
        instrument = pretty_midi.Instrument(program=48, name=name)
        audio = np.zeros(total)
        for i, pitch in enumerate(pitches):
            instrument.notes.append(pretty_midi.Note(velocity=80, pitch=pitch, start=i * BEAT, end=(i + 1) * BEAT))
            tone = _tone(pitch, BEAT, rng)
            start = int((0.3 + i * BEAT) * SR)
            audio[start : start + tone.size] += tone
        midi.instruments.append(instrument)
        truth[stem] = audio.astype(np.float32)
    path = tmp_path / "trio.mid"
    midi.write(str(path))
    mix = (sum(truth.values()) + 0.002 * rng.standard_normal(total)).astype(np.float32)
    source = tmp_path / "trio.wav"
    sf.write(source, mix, SR, subtype="FLOAT")
    section = lambda m: m.copy()  # noqa: E731
    monkeypatch.setattr(separation, "_run_model", lambda spec, manager, m, stems, *a, **k: {
        x: {"bowed_strings": section(m), "violin": m * 0.8}.get(x, m * 0.1) for x in stems})  # fmt: skip

    def run(job, score):
        cfg = get_preset("piano-strings")
        cfg.highpass_hz, cfg.hum, cfg.denoise, cfg.superres, cfg.tone, cfg.empty_stem_db = 0.0, "off", False, False, "off", -60.0
        cfg.score = score
        state = pipeline.prepare(source, cfg, tmp_path / job, tmp_path / "models", "cpu")
        files = {p.stem: audio_io.resample(audio_io.read(p)[0], 48000, SR)[0] for p in (tmp_path / job / "work" / "dry").glob("*.flac")}
        return cfg, state, files

    cfg, state, files = run("with_score", str(path))
    assert state["score"]["violins_split"] and "violins" in state["dropped_stems"] and "violins" not in files
    assert {"violins1", "violins2", "cellos"} <= set(files)
    for name in ("violins1", "violins2"):
        ref = truth[name]
        assert sdr(files[name][: ref.size], ref[: files[name].size]) > 4, name
    assert (cfg.stems["violins1"].pan, cfg.stems["violins2"].pan) == (-0.75, -0.6)
    total_audio = sum(files.values())
    assert sdr(total_audio[: mix.size], mix[: total_audio.size]) > 30

    _, state, files = run("no_score", None)  # without a score there is one Violins stem and no I / II
    assert "violins" in files and "violins1" not in files and "violins2" not in files
    assert {"violins1", "violins2"} <= set(state["dropped_stems"])


def test_instrument_choice_is_completed_so_it_cannot_come_up_empty():
    from vhs_concert_remaster.cli import _parser, build_config
    from vhs_concert_remaster.presets import get_preset, select_stems

    picked = ["violins1", "violins2", "violas", "cellos", "basses", "piano"]  # the section itself left unticked
    with_score = select_stems(get_preset("orchestra-seated"), picked, score=True)
    assert "strings" in with_score.stems  # added: it is what the score divides
    assert "winds" not in with_score.stems  # no wind instrument was chosen, so no wind section either
    assert with_score.stems["strings"].subtract == ("violins1", "violins2", "violas", "cellos", "basses")

    without = select_stems(get_preset("orchestra-seated"), picked, score=False)
    assert "violins" in without.stems and "violins1" not in without.stems and "violins2" not in without.stems
    assert "strings" not in without.stems  # untouched without a score

    lone = select_stems(get_preset("orchestra-seated"), ["piano", "timpani", "flutes", "oboes"], score=True)
    assert "percussion" not in lone.stems  # timpani alone: nothing to divide, no junk "rest of percussion" stem
    assert "winds" in lone.stems  # two wind instruments: their section is needed
    with pytest.raises(ValueError):
        select_stems(get_preset("piano-strings"), [], score=True)
    args = _parser().parse_args(["x.wav", "--preset", "orchestra-seated", "--stems", "violins1", "violins2", "piano"])
    assert list(build_config(args).stems) == ["violins", "piano"]


def test_reference_recording_is_fitted_to_a_faster_differently_tuned_performance():
    """A clean accompaniment played 8% slower and 30 cents sharp is aligned, warped and re-tuned onto the performance."""
    import librosa

    from vhs_concert_remaster.stages import reference as rf

    rng = np.random.default_rng(23)
    sr = 22050
    notes = [60, 64, 67, 72, 71, 67, 64, 62, 60, 65, 69, 72, 74, 72, 69, 65, 64, 67, 71, 74, 76, 74, 71, 67]
    t_note = 0.5
    def render(speed: float, cents: float) -> np.ndarray:
        out = np.zeros(int((len(notes) * t_note / speed + 1.0) * sr))
        for i, pitch in enumerate(notes):
            n = int(t_note / speed * sr)
            tt = np.arange(n) / sr
            f0 = 440.0 * 2 ** ((pitch - 69 + cents / 100.0) / 12)
            tone = sum(np.sin(2 * np.pi * f0 * h * tt) / h for h in range(1, 8)) * np.minimum(1, tt / 0.02) * np.exp(-tt * 3)
            start = int((0.3 + i * t_note / speed) * sr)
            out[start : start + n] += 0.1 * tone
        return (out + 0.001 * rng.standard_normal(out.size)).astype(np.float32)

    performance, reference = render(1.0, 0.0), render(0.92, 30.0)
    fit = rf.align(reference, performance, sr, sr)
    assert fit.confidence > 0.8
    assert fit.tempo_ratio == pytest.approx(0.92, abs=0.04)  # the performance is shorter than the reference
    assert fit.cents == pytest.approx(-30.0, abs=12.0)
    onsets_ref = 0.3 + np.arange(len(notes)) * t_note / 0.92
    onsets_perf = 0.3 + np.arange(len(notes)) * t_note
    found = np.interp(onsets_ref, fit.ref_times, fit.target_times)
    assert np.median(np.abs(found - onsets_perf)) < 0.08
    warped = rf.warp(np.stack([reference, reference]), sr, fit, performance.size)
    assert warped.shape == (2, performance.size)
    centres, match = rf.local_match(warped.mean(axis=0), performance, sr)
    assert np.nanmedian(match) > 0.85
    curve, share = rf.gate(centres, match, performance.size, sr)
    assert share > 0.8 and curve.max() <= 1.0
    gain = rf.match_level(warped * 0.25, performance, sr)
    assert gain == pytest.approx(4.0, rel=0.35)


def test_steady_tempo_map_removes_lurching_but_keeps_real_tempo_drift():
    from vhs_concert_remaster.stages import reference as rf

    sr = 22050
    rng = np.random.default_rng(31)
    reference = (rng.standard_normal(sr * 60) * 0.1).astype(np.float32)  # one 60 s phrase of continuous playing
    reference[: sr] = 0.0
    reference[-sr:] = 0.0
    r = np.arange(1.0, 59.0, 0.05)
    drift = 0.6 * np.sin(2 * np.pi * r / 40.0)  # the performance slowly pulls ahead and falls back by 0.6 s
    jitter = np.repeat(rng.normal(0.0, 0.12, r.size // 40 + 1), 40)[: r.size]  # alignment error: a new random offset every 2 s
    fit = rf.Fit(r, np.maximum.accumulate(0.95 * r + drift + jitter), 0.9, 0.95, 0.0)

    def speed_changes(f):
        knots = np.arange(2.0, 58.0, 2.0)
        speed = np.diff(np.interp(knots, f.ref_times, f.target_times)) / 2.0
        return np.abs(np.diff(speed)) / speed[:-1] * 100

    smooth = rf.steady(fit, reference, sr, smooth_s=4.0)
    assert np.median(speed_changes(fit)) > 5.0  # the raw alignment lurches every two seconds
    assert np.median(speed_changes(smooth)) < 1.5 and np.max(speed_changes(smooth)) < 6.0
    truth = 0.95 * smooth.ref_times + 0.6 * np.sin(2 * np.pi * smooth.ref_times / 40.0)
    inner = (smooth.ref_times > 8) & (smooth.ref_times < 52)
    # ...while the slow, real drift is still followed (smoothing costs some tightness: that is the trade)
    assert np.max(np.abs(smooth.target_times - truth)[inner]) < 0.2
    assert len(smooth.target_times) < 60 and np.all(np.diff(smooth.target_times) > 0)
