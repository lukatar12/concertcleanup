"""Five-stage "piano + orchestra VHS remaster" pipeline.

    1. pre-cleanup      high-pass, adaptive hum notches, gentle DeepFilterNet 3
    2. stem extraction  MVSep Mega 53 -> piano / strings / winds_brass / percussion (/ vocals) + residual
    3. super-resolution AudioSR per stem (fully wet version stored next to the dry stem)
    4. stereo upmix     enhance blend, mono-compatible widening, stage panning, hall convolution
    5. master           stem gains, bus compression, peak target / limiter, WAV + FLAC + stems

Stages 1-3 are slow and write their results to ``<job>/work``; stages 4-5 are pure DSP and can be
re-run from those work files in seconds (:func:`remix`), which is what the web mixer does.
"""

from __future__ import annotations

import hashlib
import json
import gc
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from .. import audio_io
from ..audio_io import MODEL_SR, TARGET_SR, db
from ..presets import REFERENCE, RemasterConfig
from ..stages import cleanup, master as mastering, separation, superres, upmix

Progress = Callable[[float, str], None]  # (overall fraction 0..1, message)

RESIDUAL = "residual"
HALL = "hall_ambience"
STAGE_WEIGHTS = {1: 0.10, 2: 0.25, 3: 0.55, 4: 0.07, 5: 0.03}


@dataclass
class RemasterResult:
    job_dir: Path
    master_wav: Path
    master_flac: Path
    master_mp3: Path | None
    stems: dict[str, Path]  # processed stereo stems (WAV), incl. hall_ambience and residual
    original: Path
    report: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    seconds: float = 0.0


def safe_name(path: Path) -> str:
    return re.sub(r"[^\w\-. ]+", "_", Path(path).stem).strip(" .") or "recording"


class _Reporter:
    def __init__(self, progress: Progress | None, superres_on: bool, before: bool = False):
        weights = dict(STAGE_WEIGHTS)
        if not superres_on:
            weights[3] = 0.0
        elif before:  # AudioSR runs inside stage 1, once, instead of per stem in stage 3
            weights[1], weights[3] = 0.35, 0.0
        total = sum(weights.values())
        self.progress, self.spans, start = progress, {}, 0.0
        for stage in sorted(weights):
            self.spans[stage] = (start, weights[stage] / total)
            start += weights[stage] / total

    def stage(self, stage: int) -> Callable[[float, str], None]:
        start, width = self.spans[stage]

        def report(fraction: float, message: str) -> None:
            if self.progress:
                self.progress(start + width * float(np.clip(fraction, 0.0, 1.0)), f"Stage {stage}/5: {message}")

        return report


def _release_memory() -> None:
    """Give model memory back between stages (a 6 GB checkpoint otherwise lingers until the app exits)."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _fit_reference(cfg: RemasterConfig, mix44: np.ndarray, stems44: dict, state: dict, report) -> np.ndarray | None:
    """Align, warp, re-tune, gate and level a reference recording; returns it as (2, samples) at MODEL_SR."""
    from ..stages import reference as ref_stage

    report("aligning the reference recording")
    try:
        audio, info = audio_io.load(cfg.reference)
    except (OSError, RuntimeError) as exc:
        state["warnings"].append(f"The reference recording was not used: {exc}")
        return None
    audio = audio_io.resample(audio, info.sample_rate, MODEL_SR)
    if audio.shape[0] == 1:
        audio = np.repeat(audio, 2, axis=0)
    # compare the reference with what it describes: the performance without its soloist
    solo = [n for n in ("piano", "vocals", "harp") if n in stems44]
    described = upmix.to_mono(mix44 - separation.total(stems44[n] for n in solo) if solo else mix44)
    span = tuple(state["music_span_s"]) if state.get("music_span_s") else None
    fit = ref_stage.align(audio.mean(axis=0), described, MODEL_SR, MODEL_SR, span)
    smooth_s = float(getattr(cfg, "reference_smooth_s", 4.0))
    if smooth_s > 0:
        fit = ref_stage.steady(fit, audio.mean(axis=0), MODEL_SR, smooth_s)
    report("fitting the reference recording to the performance")
    warped = ref_stage.warp(audio, MODEL_SR, fit, mix44.shape[1])
    centres, match = ref_stage.local_match(warped.mean(axis=0), described, MODEL_SR)
    curve, share = ref_stage.gate(centres, match, mix44.shape[1], MODEL_SR, cfg.reference_min_match)
    gain = ref_stage.match_level(warped, described, MODEL_SR)
    state["reference"] = {
        "file": Path(cfg.reference).name, "confidence": round(fit.confidence, 3), "tempo_ratio": round(fit.tempo_ratio, 3),
        "retuned_cents": round(fit.cents, 1), "used_share": round(share, 3), "level_db": round(float(20 * np.log10(gain + 1e-12)), 1),
        "aligned_without": solo,
    }  # fmt: skip
    if share < 0.3:
        state["warnings"].append(
            f"The reference recording matches the performance in only {share:.0%} of its playing time; "
            "check that it is the same piece and movement. It is used only where it matches."
        )
    return (warped * curve[None, :] * gain).astype(np.float32)


def _apply_score(cfg: RemasterConfig, mix44: np.ndarray, stems44: dict, parents44: dict, state: dict, report) -> None:
    """Share each section stem among its instruments according to the score (in place)."""
    from ..stages import score as score_stage

    report("aligning the score to the recording")
    try:
        # A score of the orchestra alone is aligned against the recording without the soloist: the
        # separator's stems for instruments that have no part in the score are taken out first.
        parts = set(score_stage.load_score(cfg.score).stems())
        merged = parts | ({"violins"} if parts & {"violins1", "violins2"} else set())
        solo = [n for n in ("piano", "vocals", "harp") if n in stems44 and n not in merged]
        described = mix44 - separation.total(stems44[n] for n in solo) if solo else mix44
        span = tuple(state["music_span_s"]) if state.get("music_span_s") else None
        guide = score_stage.ScoreGuide.build(cfg.score, upmix.to_mono(described), MODEL_SR, span)
        guide.report["aligned_without"] = solo
    except (ValueError, OSError) as exc:
        state["warnings"].append(f"The score was not used: {exc}")
        return
    info = dict(guide.report, used=False, split={})
    state["score"] = info
    if guide.alignment.confidence < cfg.score_min_confidence:
        state["warnings"].append(
            f"The score does not match the recording well enough to be used (match {guide.alignment.confidence:.2f}, "
            f"needs {cfg.score_min_confidence:.2f}). Is it the same piece, in the same key, without cuts or repeats that differ?"
        )
        return
    if not parents44:
        state["warnings"].append("The score was not used: choose a section stem (Strings / Winds section) for it to divide.")
        return
    report("dividing sections by the score")
    for parent_name, parent in parents44.items():
        wanted = [c for c in cfg.stems[parent_name].subtract if c in cfg.stems]
        notes = guide.notes_for(wanted)
        if "violins1" in notes and "violins2" in notes:
            # the score has separate first and second violins: they replace the single Violins stem,
            # whose sound is still inside the section stem that is about to be divided
            stems44.pop("violins", None)
            info["violins_split"] = True
        in_score = [c for c in wanted if c in notes and (c in stems44 or cfg.stems[c].score_only)]
        if not in_score:
            continue
        # instruments the score says nothing about keep what the separator gave them; the rest of the
        # section is what the score divides, by the notes alone
        others = [c for c in wanted if c in stems44 and c not in in_score]
        pool = parent - separation.total(stems44[c] for c in others) if others else parent
        split, remainder = guide.split(pool, in_score)
        for child, audio in split.items():
            stems44[child] = audio
        stems44[parent_name] = remainder
        info["split"][parent_name] = [c for c in in_score if c in split]
    info["used"] = bool(info["split"])


def _stamp(cfg: RemasterConfig, stage: int, source: Path) -> str:
    stat = source.stat()
    payload = {"source": [str(source.resolve()), stat.st_size, int(stat.st_mtime)], "cfg": cfg.cache_key(stage)}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def _is_fresh(marker: Path, stamp: str, files: list[Path]) -> bool:
    try:
        return marker.read_text("utf-8") == stamp and all(f.is_file() for f in files)
    except OSError:
        return False


# ------------------------------------------------------------------------------------------
# Stages 1-3: analysis / AI (slow, cached in <job>/work)
# ------------------------------------------------------------------------------------------

def prepare(
    input_path: str | Path,
    cfg: RemasterConfig,
    job_dir: Path,
    models_dir: Path = Path("models"),
    device: str = "auto",
    progress: Progress | None = None,
    force: bool = False,
    offline: bool = False,
) -> dict:
    """Run stages 1-3 and write ``work/`` (original, cleaned, dry and super-resolved stems, state.json)."""
    from ..models import ModelManager

    input_path, job_dir = Path(input_path), Path(job_dir)
    work = job_dir / "work"
    work.mkdir(parents=True, exist_ok=True)
    sr_before = bool(cfg.superres and getattr(cfg, "sr_order", "after") == "before")
    rep = _Reporter(progress, cfg.superres, sr_before)
    state_path = work / "state.json"
    state: dict = {"warnings": []}
    if state_path.is_file() and not force:
        try:
            state = json.loads(state_path.read_text("utf-8"))
            state.setdefault("warnings", [])
        except ValueError:
            pass
    names = list(cfg.stems)

    # ---- Stage 1 -------------------------------------------------------------------------
    report = rep.stage(1)
    stamp1 = _stamp(cfg, 1, input_path)
    original_path, cleaned_path = work / "original.flac", work / "cleaned.flac"
    if force or not _is_fresh(work / "stage1.stamp", stamp1, [original_path, cleaned_path, state_path]):
        report(0.0, "reading audio")
        state["warnings"] = []
        source, info = audio_io.load(input_path)
        if info.frames == 0:
            raise ValueError("The input contains no audio.")
        state["declipped_runs"] = 0
        if getattr(cfg, "declip", True):
            source, state["declipped_runs"] = cleanup.declip(source)
        audio = audio_io.resample(source, info.sample_rate, TARGET_SR)
        del source
        correlation = upmix.stereo_correlation(audio)
        mono_source = audio.shape[0] == 1 or correlation > 0.97
        if cfg.source_mode == "mono":
            mono_source = True
        elif cfg.source_mode == "stereo" and audio.shape[0] == 2:
            mono_source = False
        if mono_source:  # averaging dual-mono channels also averages down uncorrelated tape noise
            audio = audio.mean(axis=0, keepdims=True).astype(np.float32)
        audio_io.save(original_path, audio, TARGET_SR)
        from ..stages.score import music_span

        # where the music is, without applause; measured here because later stages change what noise looks like
        span = music_span(upmix.to_mono(audio)[:: TARGET_SR // 16000], 16000)
        state["music_span_s"] = [round(span[0], 1), round(span[1], 1)]

        report(0.15, "high-pass and hum analysis")
        cleaned = cleanup.highpass(audio, TARGET_SR, cfg.highpass_hz)
        hum = cleanup.detect_hum(cleaned, TARGET_SR, cfg.hum, cfg.hum_threshold_db, cfg.hum_max_hz)
        cleaned = cleanup.notch(cleaned, TARGET_SR, hum.notched)
        denoise_info: dict = {"engine": "off"}
        # A full-band recording is not a hissy tape. A noise reducer has nothing to remove there and
        # instead eats the quiet passages and reverb tails, which is what makes a result sound sterile.
        bandwidth = superres.programme_bandwidth(upmix.to_mono(cleaned), TARGET_SR)
        # a codec / channel edge is a property of the source and is read off the raw recording: noise
        # reduction lowers everything around it and makes it harder to see afterwards
        cliff = superres.cliff_bandwidth(upmix.to_mono(cleaned), TARGET_SR)
        state["cliff_hz"] = round(cliff) if cliff else None
        state["bandwidth_hz"] = round(bandwidth)
        clean_source = bandwidth >= cfg.sr_skip_above_hz
        tone_mode = getattr(cfg, "tone", "off")
        state["tone"] = {"applied": False}
        centres = gain_db = None
        # auto: band-limited recordings only. A full-band recording keeps the balance its engineers gave
        # it: re-equalising one towards a generic reference was tried and judged less natural by ear.
        if tone_mode == "on" or (tone_mode == "auto" and not clean_source):
            report(0.22, "tonal restoration")
            centres, gain_db = cleanup.tone_curve(cleaned, TARGET_SR, bandwidth, cfg.tone_amount, cfg.tone_max_boost_db)
        if gain_db is not None:
            cleaned = cleanup.apply_tone(cleaned, TARGET_SR, centres, gain_db)
            peak = float(np.max(np.abs(cleaned)))
            if peak > 0.97:  # the boost can push peaks over full scale; the master sets the final level anyway
                cleaned *= 0.97 / peak
            state["tone"] = {"applied": True, "max_boost_db": round(float(gain_db.max()), 1), "max_cut_db": round(float(-gain_db.min()), 1),
                             "curve": {str(int(round(f))): round(float(g), 1) for f, g in zip(centres[::3], gain_db[::3])}}  # fmt: skip
        if cfg.denoise and cfg.denoiser == "auto" and clean_source:
            denoise_info = {"engine": "off", "requested": "auto", "limit_db": cfg.denoise_atten_db,
                            "reason": f"full-band recording ({bandwidth / 1000:.1f} kHz)"}  # fmt: skip
        elif cfg.denoise:
            engine, loss = cfg.denoiser, None
            denoiser = None
            try:
                if engine in ("auto", "deepfilternet"):
                    report(0.3, "loading DeepFilterNet 3")
                    denoiser = cleanup.Denoiser()
                    loss = round(denoiser.programme_loss_db(cleaned, TARGET_SR), 1)
                    if engine == "auto":
                        engine = "deepfilternet" if loss > -3.0 else "spectral"
                if engine == "deepfilternet":
                    label = f"DeepFilterNet 3 (limit {cfg.denoise_atten_db:g} dB)"
                    cleaned = denoiser(cleaned, TARGET_SR, cfg.denoise_atten_db, lambda f: report(0.3 + 0.7 * f, label))
                    if loss is not None and loss <= -3.0:
                        state["warnings"].append(
                            f"DeepFilterNet treats this programme as noise (it removes {-loss:.0f} dB of the music), so the "
                            f"pass mostly lowers the level by the {cfg.denoise_atten_db:g} dB limit. Use --denoiser auto or spectral."
                        )
                else:
                    profile = cleanup.estimate_noise_profile(cleaned, TARGET_SR)
                    if profile is None:
                        engine = "off"
                        state["warnings"].append("The noise floor could not be estimated; hiss reduction was skipped.")
                    else:
                        label = f"spectral hiss reduction (limit {cfg.denoise_atten_db:g} dB)"
                        cleaned = cleanup.spectral_denoise(
                            cleaned, TARGET_SR, cfg.denoise_atten_db, profile, lambda f: report(0.3 + 0.7 * f, label))
            finally:
                if denoiser is not None:
                    denoiser.close()
            denoise_info = {"engine": engine, "requested": cfg.denoiser, "limit_db": cfg.denoise_atten_db,
                            "deepfilternet_programme_loss_db": loss}
        state["superres_before"] = False
        if sr_before and not clean_source:
            # Extend the whole recording before it is separated: the separator was trained on full-band
            # music, the hissy empty band above the tape's limit is replaced rather than handed to the
            # residual, and every stem's highs come from one consistent generation.
            # measured again now that the hiss is reduced: hiss hides how far the quiet upper bands
            # still follow the music, and whatever is really on the tape must be kept, not regenerated
            bandwidth = max(bandwidth, superres.programme_bandwidth(upmix.to_mono(cleaned), TARGET_SR))
            if cliff:
                bandwidth = min(bandwidth, cliff)
            state["bandwidth_hz"] = round(bandwidth)
            sr_cut = float(getattr(cfg, "sr_cutoff_hz", 0.0) or bandwidth)
            sr_top = float(getattr(cfg, "sr_ceiling_hz", 0.0)) or None
            state["sr_cutoff_hz"], state["sr_ceiling_hz"] = round(sr_cut), round(sr_top) if sr_top else None
            report(0.5, "loading AudioSR")
            resolver = superres.SuperResolver(device, cfg.sr_steps, cfg.sr_guidance, cfg.sr_seed, cfg.sr_batch)
            try:
                extended = np.stack([
                    resolver.enhance(channel, TARGET_SR, cfg.sr_chunk_s, cfg.sr_overlap_s, sr_cut,
                                     lambda f, c=c, k=len(cleaned): report(0.5 + 0.5 * (c + f) / k, "AudioSR on the whole recording"), sr_top)
                    for c, channel in enumerate(cleaned)
                ])  # fmt: skip
            finally:
                resolver.close()
                del resolver
                _release_memory()
            cleaned = superres.blend(cleaned, extended, cfg.sr_amount)
            state["superres_before"] = True
        audio_io.save(cleaned_path, cleaned, TARGET_SR)
        state.update(
            source={"file": input_path.name, "sample_rate": info.sample_rate, "channels": info.channels,
                    "duration": round(info.duration, 2), "codec": info.codec, "from_video": info.from_video},
            mono_source=bool(mono_source), stereo_correlation=round(correlation, 4),
            hum={"fundamental": hum.fundamental, "notched": hum.notched, "prominence_db": hum.prominence_db},
            frames=int(audio.shape[1]), denoise=denoise_info,
        )  # fmt: skip
        state_path.write_text(json.dumps(state, indent=1), "utf-8")
        (work / "stage1.stamp").write_text(stamp1, "utf-8")
        del audio
    else:
        cleaned = None
    report(1.0, "pre-cleanup done")

    # ---- Stage 2 -------------------------------------------------------------------------
    report = rep.stage(2)
    stamp2 = _stamp(cfg, 2, input_path)
    dry_paths = {n: work / "dry" / f"{n}.flac" for n in [*names, RESIDUAL]}
    expected = [p for n, p in dry_paths.items() if n not in state.get("dropped_stems", [])]
    if force or not _is_fresh(work / "stage2.stamp", stamp2, expected):
        if cleaned is None:
            cleaned, _ = audio_io.read(cleaned_path)
        frames = cleaned.shape[1]
        mix44 = audio_io.resample(cleaned, TARGET_SR, MODEL_SR)
        del cleaned
        manager = ModelManager(models_dir, offline=offline)
        stems44, residual44, parents44 = separation.separate_groups(
            mix44, {n: tuple(s.sources) for n, s in cfg.stems.items() if not s.score_only and s.sources}, manager, device, cfg.stage2,
            lambda f, m: report(0.95 * f, m), {n: tuple(s.subtract) for n, s in cfg.stems.items() if s.subtract},
            getattr(cfg, "separation_effort", "normal"),
        )  # fmt: skip
        state["score"] = None
        if getattr(cfg, "score", None):
            _apply_score(cfg, mix44, stems44, parents44, state, lambda m: report(0.96, m))
            # the score step re-divides (and can enlarge) the sections, so the residual is whatever is left now
            residual44 = (mix44 - separation.total(stems44.values())).astype(np.float32)
        reference44 = None
        state["reference"] = None
        if getattr(cfg, "reference", None):
            reference44 = _fit_reference(cfg, mix44, stems44, state, lambda m: report(0.98, m))
        del mix44
        # Stems the recording does not really contain come out as faint leakage of other instruments.
        # They get no file and no mixer strip; their audio goes back into the residual so nothing is lost.
        rms = {n: float(np.sqrt(np.mean(d.astype(np.float64) ** 2))) for n, d in stems44.items()}
        floor = max(rms.values(), default=0.0) * db(cfg.empty_stem_db)
        dropped = sorted(n for n, level in rms.items() if level < floor or level < 1e-6)
        # stems that were never produced: score-only stems without a matching score part, or the single
        # Violins stem when the score supplied first and second violins instead
        absent = [n for n in cfg.stems if n not in stems44 and (n != REFERENCE or reference44 is None)]
        for name in dropped:
            residual44 = residual44 + stems44.pop(name)
            parents44.pop(name, None)
        state["dropped_stems"] = dropped + absent
        shutil.rmtree(work / "dry", ignore_errors=True)
        stems44[RESIDUAL] = residual44
        if reference44 is not None:  # added after the residual is settled: it is extra material, not part of the recording
            stems44[REFERENCE] = reference44
        levels = {}
        for name, data in stems44.items():
            data = audio_io.fit_length(audio_io.resample(data, MODEL_SR, TARGET_SR), frames)
            levels[name] = round(float(20 * np.log10(np.sqrt(np.mean(data.astype(np.float64) ** 2)) + 1e-12)), 1)
            audio_io.save(dry_paths[name], data, TARGET_SR)
        shutil.rmtree(work / "parent", ignore_errors=True)
        for name, data in parents44.items():  # the whole section, which is what AudioSR extends in stage 3
            audio_io.save(work / "parent" / f"{name}.flac",
                          audio_io.fit_length(audio_io.resample(data, MODEL_SR, TARGET_SR), frames), TARGET_SR)  # fmt: skip
        del stems44, parents44
        _release_memory()
        state["stem_rms_db"] = levels
        kept = [v for n, v in levels.items() if n != RESIDUAL]
        state["warnings"] = [w for w in state["warnings"] if not w.startswith("A large part")]
        if kept and levels[RESIDUAL] > max(kept) - 10.0:
            state["warnings"].append(
                f"A large part of the recording was not assigned to the chosen instruments (residual {levels[RESIDUAL]} dB, "
                f"loudest stem {max(kept)} dB). The residual is mixed at {cfg.residual_db:g} dB, so the result may sound thin: "
                "raise the Residual fader, or choose more instruments and run again."
            )
        state_path.write_text(json.dumps(state, indent=1), "utf-8")
        (work / "stage2.stamp").write_text(stamp2, "utf-8")
    cleaned = None
    report(1.0, "stems extracted")

    # ---- Stage 3 -------------------------------------------------------------------------
    names = [n for n in names if n not in state.get("dropped_stems", [])]
    sr_names = [n for n in names if cfg.stems[n].enhance is not None] if cfg.superres and not sr_before else []
    if sr_before:
        shutil.rmtree(work / "sr", ignore_errors=True)  # per-stem files of an earlier "after" run no longer apply
        state["superres_skipped"] = not state.get("superres_before", False)
        state["cutoff_hz"] = {}
    report = rep.stage(3)
    stamp3 = _stamp(cfg, 3, input_path)
    sr_paths = {n: work / "sr" / f"{n}.flac" for n in sr_names}
    expected = [] if state.get("superres_skipped") else list(sr_paths.values())
    if sr_names and (force or not _is_fresh(work / "stage3.stamp", stamp3, expected)):
        # How far does the recording itself reach? Everything below that is real and is kept; AudioSR
        # only adds what lies above it. A recording that is already full-band gets no AudioSR at all:
        # its stems may look dull one by one, but their highs exist elsewhere in the mix.
        bandwidth = superres.programme_bandwidth(upmix.to_mono(audio_io.read(cleaned_path)[0]), TARGET_SR)
        if state.get("cliff_hz"):
            bandwidth = min(bandwidth, float(state["cliff_hz"]))
        state["bandwidth_hz"] = round(bandwidth)
        state["superres_skipped"] = bool(bandwidth >= cfg.sr_skip_above_hz)
        shutil.rmtree(work / "sr", ignore_errors=True)
        cutoffs, resolver = {}, None
        try:
            for i, name in enumerate([] if state["superres_skipped"] else sr_names):
                dry, _ = audio_io.read(dry_paths[name])
                # A section remainder is extended from the whole section: one AudioSR pass covers all of
                # its instruments, and the generated band is added to the remainder (the wide section stem).
                parent_path = work / "parent" / f"{name}.flac"
                source = audio_io.read(parent_path)[0] if parent_path.is_file() else dry
                # each stem is filled from where it actually runs out, which can be far below the recording's bandwidth
                stem_cut = superres.stem_bandwidth(upmix.to_mono(source), TARGET_SR, bandwidth)
                if getattr(cfg, "sr_cutoff_hz", 0.0):
                    stem_cut = min(stem_cut, float(cfg.sr_cutoff_hz))  # a stem that runs out earlier is still filled from there
                cutoffs[name] = round(stem_cut)
                if float(np.max(np.abs(source))) < 1e-4:
                    audio_io.save(sr_paths[name], dry, TARGET_SR)  # empty stem: nothing to extend
                    continue
                if resolver is None:
                    report(i / len(sr_names), "loading AudioSR")
                    resolver = superres.SuperResolver(device, cfg.sr_steps, cfg.sr_guidance, cfg.sr_seed, cfg.sr_batch)
                label = f"AudioSR {cfg.stems[name].label} ({i + 1}/{len(sr_names)})"
                channels = []
                for c, channel in enumerate(source):
                    channels.append(resolver.enhance(
                        channel, TARGET_SR, cfg.sr_chunk_s, cfg.sr_overlap_s, stem_cut,
                        lambda f, i=i, c=c, k=len(source): report((i + (c + f) / k) / len(sr_names), label),
                        float(getattr(cfg, "sr_ceiling_hz", 0.0)) or None,
                    ))  # fmt: skip
                audio_io.save(sr_paths[name], dry + (np.stack(channels) - source), TARGET_SR)
        finally:
            if resolver is not None:
                resolver.close()
            del resolver
            _release_memory()
        state["cutoff_hz"] = cutoffs
        state_path.write_text(json.dumps(state, indent=1), "utf-8")
        (work / "stage3.stamp").write_text(stamp3, "utf-8")
    if state.get("superres_skipped") or not cfg.superres:
        sr_names = []
    state["superres_stems"] = sr_names
    report(1.0, "super-resolution done")

    state["stems"] = names
    state_path.write_text(json.dumps(state, indent=1), "utf-8")
    return state


# ------------------------------------------------------------------------------------------
# Stages 4-5: mix (fast, repeatable)
# ------------------------------------------------------------------------------------------

def _stage_stem(dry: np.ndarray, wet: np.ndarray | None, stem, cfg: RemasterConfig, mono_source: bool) -> np.ndarray:
    """One stem: enhancement blend -> stereo image -> pan (no gain yet)."""
    audio = superres.blend(dry, wet, stem.enhance or 0.0) if wet is not None and stem.enhance else dry
    width = float(np.clip(stem.width * cfg.stereo_width, 0.0, 1.0))
    if getattr(stem, "keep_stereo", False) and audio.shape[0] == 2:
        return upmix.pan(audio, stem.pan)  # a real stereo recording keeps its own image
    if mono_source or audio.shape[0] == 1:
        stereo = upmix.stage_mono(upmix.to_mono(audio), TARGET_SR, width, getattr(stem, "tilt", 0.0))
    else:  # genuine stereo source: keep its image, only scale it around the configured width
        stereo = upmix.scale_width(audio, 0.5 + width)
    return upmix.pan(stereo, stem.pan)


def remix(
    job_dir: str | Path,
    cfg: RemasterConfig,
    name: str | None = None,
    progress: Progress | None = None,
    export_stems: bool = True,
    superres_on: bool | None = None,
) -> RemasterResult:
    """Run stages 4-5 from the work files of :func:`prepare` and write the master and stems."""
    started = time.time()
    job_dir = Path(job_dir)
    work = job_dir / "work"
    state = json.loads((work / "state.json").read_text("utf-8"))
    name = name or state.get("name") or job_dir.name
    rep = _Reporter(progress, cfg.superres if superres_on is None else superres_on)
    mono_source = bool(state.get("mono_source", True))
    warnings: list[str] = list(state.get("warnings", []))
    frames = int(state["frames"])

    report = rep.stage(4)
    ir = upmix.load_ir(cfg.hall_ir, TARGET_SR) if cfg.hall_ir else upmix.generate_hall_ir(
        TARGET_SR, cfg.hall_rt60, cfg.hall_er_width, cfg.hall_predelay_ms)  # fmt: skip
    staged: dict[str, np.ndarray] = {}
    send = np.zeros((2, frames), dtype=np.float32)
    known = [n for n in cfg.stems if (work / "dry" / f"{n}.flac").is_file()]
    for i, stem_name in enumerate(known):
        stem = cfg.stems[stem_name]
        report(0.6 * i / max(len(known), 1), f"staging {stem.label}")
        if stem.mute:
            continue
        dry, _ = audio_io.read(work / "dry" / f"{stem_name}.flac")
        wet_path = work / "sr" / f"{stem_name}.flac"
        wet = audio_io.read(wet_path)[0] if cfg.superres and stem.enhance and wet_path.is_file() else None
        stereo = _stage_stem(dry, wet, stem, cfg, mono_source) * db(stem.gain_db)
        staged[stem_name] = stereo
        send += stereo * stem.hall_send
    if (work / "dry" / f"{RESIDUAL}.flac").is_file():
        residual = upmix.to_mono(audio_io.read(work / "dry" / f"{RESIDUAL}.flac")[0])
        bass = None
        if cfg.residual_bass_hz > 0:  # the bass foundation stays, full level and centred
            bass, residual = upmix.BassSplit(TARGET_SR, cfg.residual_bass_hz).process(residual)
        parts = np.zeros((2, frames), dtype=np.float64)
        if cfg.residual_db > -90:
            parts += upmix.widen(residual, TARGET_SR, 0.3 * cfg.stereo_width) * db(cfg.residual_db)
        if bass is not None:
            parts += bass
        if cfg.residual_db > -90 or bass is not None:
            staged[RESIDUAL] = parts.astype(np.float32)
    if not staged:
        raise ValueError("Every stem is muted; there is nothing to mix.")
    if cfg.hall_reverb > 0:
        report(0.65, "concert hall convolution")
        staged[HALL] = upmix.convolve_hall(send, ir) * float(cfg.hall_reverb)
    del send

    report = rep.stage(5)
    report(0.0, "mixing and mastering")
    mix = separation.total(staged.values()).astype(np.float64)
    mastered, mreport = mastering.master(
        mix, TARGET_SR, cfg.bus_compressor, cfg.comp_threshold_db, cfg.comp_ratio, cfg.target_peak_db, cfg.limiter
    )
    del mix
    master_wav, master_flac = job_dir / f"{name}_remaster.wav", job_dir / f"{name}_remaster.flac"
    audio_io.save(master_wav, mastered, TARGET_SR, "PCM_24")
    audio_io.save(master_flac, mastered, TARGET_SR, "PCM_24")
    master_mp3 = None
    if getattr(cfg, "mp3_kbps", 0):
        source = state.get("source") or {}
        master_mp3 = audio_io.export_mp3(master_wav, job_dir / f"{name}_remaster.mp3", cfg.mp3_kbps, title=name, artist=source.get("artist"))
    mono_sum = mastered.mean(axis=0)
    original, _ = audio_io.read(work / "original.flac")
    rms = lambda x: round(float(20 * np.log10(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)), 2)  # noqa: E731
    loudness = {"original_rms_db": rms(original), "master_rms_db": rms(mastered)}
    del original
    balance = {
        "mono_fold_down_db": round(float(20 * np.log10((np.std(mono_sum) + 1e-12) / (np.std(mastered) + 1e-12))), 2),
        "correlation": round(upmix.stereo_correlation(mastered), 3),
    }
    del mastered

    stem_files: dict[str, Path] = {}
    if export_stems:
        stems_dir = job_dir / "stems"
        gain = db(mreport.gain_db)  # same make-up gain as the master, so the stems sum to the pre-dynamics mix
        for i, (stem_name, data) in enumerate(staged.items()):
            report(0.4 + 0.6 * i / len(staged), f"writing {stem_name}")
            path = stems_dir / f"{name}_{stem_name}.wav"
            audio_io.save(path, data * gain, TARGET_SR, "PCM_24")
            stem_files[stem_name] = path
    report(1.0, "done")
    result = RemasterResult(
        job_dir, master_wav, master_flac, master_mp3, stem_files, work / "original.flac",
        report={**state, "master": mreport.__dict__, "stereo": balance, "loudness": loudness, "config": cfg.to_dict()},
        warnings=warnings, seconds=time.time() - started,
    )  # fmt: skip
    (job_dir / "report.json").write_text(json.dumps(result.report, indent=1, default=str), "utf-8")
    return result


def run(
    input_path: str | Path,
    cfg: RemasterConfig,
    output_dir: str | Path = "output",
    models_dir: str | Path = "models",
    device: str = "auto",
    progress: Progress | None = None,
    force: bool = False,
    offline: bool = False,
    job_dir: str | Path | None = None,
) -> RemasterResult:
    """Full five-stage remaster of one file."""
    started = time.time()
    input_path = Path(input_path)
    name = safe_name(input_path)
    job = Path(job_dir) if job_dir else Path(output_dir) / name
    state = prepare(input_path, cfg, job, Path(models_dir), device, progress, force, offline)
    state["name"] = name
    (job / "work" / "state.json").write_text(json.dumps(state, indent=1), "utf-8")
    result = remix(job, cfg, name, progress)
    result.seconds = time.time() - started
    return result
