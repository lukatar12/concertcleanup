"""Command line interface.

    concert-remaster input_vhs.wav --preset orchestra-piano --stereo-width 0.8 --hall-reverb 0.2 --piano-boost 2.0
    concert-remaster gui | ui | doctor | presets
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .presets import PRESETS, RemasterConfig, apply_mix, use_reference, get_preset, list_mixes, load_mix, mixes_dir, save_mix, select_stems

SUBCOMMANDS = ("gui", "ui", "doctor", "presets")


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--models-dir", type=Path, default=Path("models"), help="separation model cache (default: ./models)")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="concert-remaster",
        description="Restore, separate, upscale and stereo-upmix a VHS concert recording. "
        "Other commands: concert-remaster gui | ui | doctor | presets",
    )
    p.add_argument("input", type=Path, help="audio or video file (.wav .flac .ape .mp3 .mp4 .mkv ...), or a .cue sheet")
    p.add_argument("--track", metavar="N", help="with a .cue sheet: track number, 'all', or 'list' to show the tracks (default: list)")
    p.add_argument("--mp3", nargs="?", type=int, const=320, default=0, metavar="KBPS",
                   help="also write the master as MP3 (default 320 kbps when the flag is given)")  # fmt: skip
    p.add_argument("--preset", choices=list(PRESETS), default=None, help="default: orchestra-piano, or the preset stored in --mix")
    p.add_argument("-o", "--output", type=Path, default=Path("output"), help="output directory (default: ./output)")
    p.add_argument("--vocals", action="store_true", help="also extract a vocals stem (choir / soloist)")
    p.add_argument("--mix", metavar="NAME|FILE",
                   help="apply saved mix settings (positions, levels, hall): a name saved in the desktop app or with "
                        "--save-mix, or a .json path. Flags given on the command line still win")  # fmt: skip
    p.add_argument("--save-mix", metavar="NAME|FILE", help="save this run's mix settings under a name (or to a .json path)")
    p.add_argument("--stems", nargs="+", metavar="STEM",
                   help="only these stems of the preset, e.g. --stems piano violins violas cellos basses "
                        "('concert-remaster presets' lists them). Leave out what is not in the recording")  # fmt: skip

    g = p.add_argument_group("stage 1 - pre-cleanup")
    g.add_argument("--highpass", type=float, metavar="HZ", help="sub-rumble high-pass (default 30)")
    g.add_argument("--hum", choices=["auto", "50", "60", "off"], help="mains hum notches (default auto)")
    g.add_argument("--no-declip", action="store_true", help="do not rebuild clipped peaks")
    g.add_argument("--tone", choices=["auto", "on", "off"],
                   help="tonal restoration towards an orchestral reference balance (default auto: band-limited recordings only)")  # fmt: skip
    g.add_argument("--tone-amount", type=float, metavar="0-1", help="how much of the measured correction to apply (default 0.75)")
    g.add_argument("--denoise-db", type=float, metavar="DB", help="DeepFilterNet attenuation limit (default 14)")
    g.add_argument("--denoiser", choices=["auto", "deepfilternet", "spectral"],
                   help="hiss reducer: auto (default) uses DeepFilterNet 3 only if it leaves the music intact")  # fmt: skip
    g.add_argument("--no-denoise", action="store_true")

    g = p.add_argument_group("stage 2 - stems")
    g.add_argument("--reference", type=Path, metavar="AUDIO",
                   help="clean recording of the orchestra without the soloist (accompaniment track): it is aligned, "
                        "time-warped and re-tuned to the performance and added as its own stem")  # fmt: skip
    g.add_argument("--reference-duck", type=float, metavar="DB", default=None,
                   help="keep the orchestra separated from the performance, turned down by this much (default: it is muted, "
                        "the reference replaces it)")  # fmt: skip
    g.add_argument("--reference-smooth", type=float, metavar="S",
                   help="how slowly the reference's tempo may drift, in seconds (default 4; larger = steadier, 0 = follow exactly)")
    g.add_argument("--residual-bass-hz", type=float, metavar="HZ",
                   help="the residual below this frequency is always kept (default 180; 0 = let the Residual level decide)")
    g.add_argument("--score", type=Path, metavar="MIDI",
                   help="score of the piece as a MIDI file (one track per instrument): its notes are used to divide "
                        "section stems among their instruments")  # fmt: skip
    g.add_argument("--stage2", choices=["mega", "per-stem"], help="one 53-stem pass (default) or single-stem checkpoints")
    g.add_argument("--separation-effort", choices=["fast", "normal", "high", "best"],
                   help="how thoroughly the stems are separated: fast (about 2/3 of the time), normal (default), high (2x the time, "
                        "more overlap between analysis windows), best (6x: high plus averaging over flipped copies)")  # fmt: skip
    g.add_argument("--residual-db", type=float, metavar="DB", help="level of the unclassified residual above 180 Hz (default -6; -100 discards)")

    g = p.add_argument_group("stage 3 - AudioSR")
    g.add_argument("--no-superres", action="store_true", help="skip AudioSR (much faster)")
    g.add_argument("--sr-steps", type=int, metavar="N", help="diffusion steps per chunk (default 50)")
    g.add_argument("--sr-order", choices=["before", "after"],
                   help="before (default): extend the whole recording, then separate. after: extend each stem separately")
    g.add_argument("--sr-amount", type=float, metavar="0-1", help="amount of the generated band with --sr-order before (default 0.7)")
    g.add_argument("--sr-cutoff", type=float, metavar="HZ",
                   help="where the generated highs begin (default: measured, where the recording's own content ends)")
    g.add_argument("--sr-ceiling", type=float, metavar="HZ", help="generate nothing above this frequency (default: no ceiling)")
    g.add_argument("--sr-batch", type=int, metavar="N", help="chunks processed together on the GPU (default 2; about 10.5 GB of VRAM)")
    g.add_argument("--enhance", nargs="+", metavar="STEM=AMOUNT", help="AudioSR wet/dry per stem, e.g. piano=0.5 strings=0.3")

    g = p.add_argument_group("stage 4 - stereo stage and hall")
    g.add_argument("--stereo-width", type=float, metavar="0-1", help="overall stage width (default 0.8)")
    g.add_argument("--hall-reverb", type=float, metavar="0-0.35", help="hall wet level (default 0.2)")
    g.add_argument("--hall-rt60", type=float, metavar="S", help="reverb time in seconds (default 2.1)")
    g.add_argument("--hall-er-width", type=float, metavar="0-1", help="early-reflection width (default 0.8)")
    g.add_argument("--hall-ir", type=Path, metavar="WAV", help="custom stereo / true-stereo impulse response")
    g.add_argument("--pan", nargs="+", metavar="STEM=POS", help="stage position -1..1, e.g. piano=-0.1 winds_brass=0.15")
    g.add_argument("--source-mode", choices=["auto", "mono", "stereo"], help="treat the tape as mono or keep its stereo image")

    g = p.add_argument_group("stage 5 - balance and master")
    g.add_argument("--piano-boost", type=float, metavar="DB", help="piano gain over the orchestra (default 2.0)")
    g.add_argument("--gain", nargs="+", metavar="STEM=DB", help="gain trims, e.g. strings=1.5 percussion=-2")
    g.add_argument("--no-compressor", action="store_true")
    g.add_argument("--peak", type=float, metavar="DBFS", help="target peak (default -1.0)")

    p.add_argument("--force", action="store_true", help="ignore cached work files and redo every stage")
    p.add_argument("--offline", action="store_true", help="use cached separation models only")
    p.add_argument("--version", action="version", version=f"concert-remaster {__version__}")
    _add_common(p)
    return p


def _apply_pairs(cfg: RemasterConfig, pairs: list[str] | None, attr: str, lo: float, hi: float) -> None:
    for pair in pairs or []:
        name, sep, value = pair.partition("=")
        if not sep or name not in cfg.stems:
            raise SystemExit(f"error: '{pair}' - expected STEM=VALUE with STEM in: {', '.join(cfg.stems)}")
        try:
            number = float(value)
        except ValueError:
            raise SystemExit(f"error: '{pair}' - '{value}' is not a number") from None
        if not lo <= number <= hi:
            raise SystemExit(f"error: '{pair}' - value must be between {lo:g} and {hi:g}")
        setattr(cfg.stems[name], attr, number)


def build_config(args: argparse.Namespace) -> RemasterConfig:
    mix = None
    if args.mix:
        try:
            mix = load_mix(args.mix)
        except ValueError as exc:
            raise SystemExit(f"error: {exc}") from None
        if args.preset is None and mix.get("preset") in PRESETS:
            args.preset = mix["preset"]
        if not args.stems:
            args.stems = [n for n in PRESETS[args.preset or "orchestra-piano"].stems if n in mix["stems"]] or None
    args.preset = args.preset or "orchestra-piano"
    cfg = get_preset(args.preset, vocals=args.vocals)
    if args.stems:
        try:
            select_stems(cfg, [*args.stems, *(["vocals"] if args.vocals else [])], score=bool(args.score))
        except ValueError as exc:
            raise SystemExit(f"error: {exc}") from None
    if mix is not None:
        apply_mix(cfg, mix)
    simple = {
        "highpass": "highpass_hz", "hum": "hum", "tone": "tone", "tone_amount": "tone_amount", "denoise_db": "denoise_atten_db", "denoiser": "denoiser", "stage2": "stage2", "separation_effort": "separation_effort",
        "residual_db": "residual_db", "residual_bass_hz": "residual_bass_hz", "reference_smooth": "reference_smooth_s", "sr_steps": "sr_steps", "sr_batch": "sr_batch", "sr_order": "sr_order", "sr_amount": "sr_amount", "sr_cutoff": "sr_cutoff_hz", "sr_ceiling": "sr_ceiling_hz", "stereo_width": "stereo_width",
        "hall_reverb": "hall_reverb", "hall_rt60": "hall_rt60", "hall_er_width": "hall_er_width",
        "source_mode": "source_mode", "peak": "target_peak_db",
    }  # fmt: skip
    for arg, attr in simple.items():
        value = getattr(args, arg)
        if value is not None:
            setattr(cfg, attr, value)
    if args.reference:
        if not args.reference.is_file():
            raise SystemExit(f"error: reference recording not found: {args.reference}")
        use_reference(cfg, args.reference, args.reference_duck)
    if args.score:
        if not args.score.is_file():
            raise SystemExit(f"error: score not found: {args.score}")
        cfg.score = str(args.score)
    if args.hall_ir:
        if not args.hall_ir.is_file():
            raise SystemExit(f"error: impulse response not found: {args.hall_ir}")
        cfg.hall_ir = str(args.hall_ir)
    cfg.declip = cfg.declip and not args.no_declip
    cfg.denoise = cfg.denoise and not args.no_denoise
    cfg.superres = cfg.superres and not args.no_superres
    cfg.bus_compressor = cfg.bus_compressor and not args.no_compressor
    if not 0 <= cfg.stereo_width <= 1 or not 0 <= cfg.hall_reverb <= 1:
        raise SystemExit("error: --stereo-width and --hall-reverb must be between 0 and 1")
    if args.piano_boost is not None:
        if "piano" not in cfg.stems:
            raise SystemExit(f"error: preset '{args.preset}' has no piano stem")
        cfg.stems["piano"].gain_db = args.piano_boost
    _apply_pairs(cfg, args.gain, "gain_db", -40, 24)
    _apply_pairs(cfg, args.pan, "pan", -1, 1)
    _apply_pairs(cfg, args.enhance, "enhance", 0, 1)
    return cfg


def _cmd_remaster(argv: list[str]) -> int:
    args = _parser().parse_args(argv)
    if not args.input.is_file():
        raise SystemExit(f"error: input not found: {args.input}")
    inputs = _cue_inputs(args) if args.input.suffix.lower() == ".cue" else [args.input]
    if not inputs:
        return 0
    cfg = build_config(args)
    cfg.mp3_kbps = int(args.mp3 or 0)
    if cfg.mp3_kbps and not 64 <= cfg.mp3_kbps <= 320:
        raise SystemExit("error: --mp3 bitrate must be between 64 and 320")
    if len(inputs) > 1:
        import copy

        status = 0
        for one in inputs:
            status |= _remaster_one(one, copy.deepcopy(cfg), args)
        return status
    args.input = inputs[0]
    return _remaster_one(args.input, cfg, args)


def _cue_inputs(args: argparse.Namespace) -> list[Path]:
    """Tracks of a CUE sheet, cut out losslessly into ``<output>/_cue`` and returned as ordinary files."""
    from . import cue

    try:
        tracks = cue.parse(args.input)
    except (ValueError, OSError) as exc:
        raise SystemExit(f"error: {exc}") from None
    which = (args.track or "list").lower()
    if which == "list":
        print(f"{args.input.name}: {len(tracks)} tracks in {', '.join(sorted({t.file.name for t in tracks}))}")
        for t in tracks:
            print(f"  {t.label}")
        print("\nchoose one with --track N, or --track all")
        return []
    chosen = tracks if which == "all" else [t for t in tracks if str(t.number) == which.lstrip("0") or f"{t.number:02d}" == which]
    if not chosen:
        raise SystemExit(f"error: no track '{args.track}' in {args.input.name} (it has {tracks[0].number}-{tracks[-1].number})")
    out = []
    for t in chosen:
        print(f"reading {t.label} from {t.file.name}")
        try:
            out.append(cue.extract(t, args.output / "_cue" / args.input.stem))
        except RuntimeError as exc:
            raise SystemExit(f"error: {exc}") from None
    return out


def _remaster_one(input_path: Path, cfg: RemasterConfig, args: argparse.Namespace) -> int:
    args.input = input_path
    if args.save_mix:
        print(f"mix settings saved: {save_mix(cfg, args.save_mix)}")
    from tqdm import tqdm

    from . import hardware
    from .pipeline import run

    hw = hardware.detect(args.device)
    vram = f", {hw.vram_gb} GB" if hw.vram_gb else ""
    print(f"Device: {hw.device} ({hw.name}{vram}) | torch {hw.torch_version} | ffmpeg {hw.ffmpeg or 'MISSING'}")
    for note in hw.notes:
        print(f"note: {note}")
    print(f"{args.input.name}  [preset {cfg.preset}: {', '.join(cfg.stems)}]")

    bar = tqdm(total=1000, bar_format="{l_bar}{bar}| {elapsed}<{remaining} {postfix}", dynamic_ncols=True)

    def on_progress(fraction: float, message: str) -> None:
        bar.n = int(fraction * 1000)
        bar.set_postfix_str(message[:64], refresh=False)
        bar.refresh()

    try:
        result = run(args.input, cfg, args.output, args.models_dir, hw.device, on_progress, args.force, args.offline)
    finally:
        bar.close()
    rep = result.report
    src = rep["source"]
    print(f"\nsource : {src['sample_rate']} Hz, {src['channels']} ch, {src['duration']} s ({src['codec']})"
          f"{' [audio extracted from video]' if src['from_video'] else ''}"
          f" - treated as {'mono' if rep['mono_source'] else 'stereo'} (L/R correlation {rep['stereo_correlation']})")  # fmt: skip
    if rep.get("declipped_runs"):
        print(f"clips  : {rep['declipped_runs']} clipped peaks rebuilt")
    hum = rep["hum"]
    if hum["notched"]:
        print(f"hum    : {hum['fundamental']} Hz, notched " + ", ".join(f"{f:g}" for f in hum["notched"]) + " Hz")
    else:
        print("hum    : none found")
    rf = rep.get("reference")
    if rf:
        print(f"refer. : {rf['file']}, match {rf['confidence']}, performance {rf['tempo_ratio']}x its duration, re-tuned {rf['retuned_cents']:+.0f} cents, "
              f"used in {rf['used_share']:.0%} of its playing time")  # fmt: skip
    sc = rep.get("score")
    if sc:
        used = "; ".join(f"{k} -> {', '.join(v)}" for k, v in sc["split"].items()) if sc["used"] else "NOT USED"
        print(f"score  : {sc['file']}, match {sc['confidence']}, performance {sc['tempo_ratio']}x the score's duration; {used}")
        if sc["unrecognised_parts"]:
            print(f"         parts not recognised: {', '.join(sc['unrecognised_parts'])}")
    tone = rep.get("tone") or {}
    if tone.get("applied"):
        print(f"tone   : rebalanced, up to +{tone['max_boost_db']} dB / -{tone['max_cut_db']} dB ("
              + ", ".join(f"{f} Hz {g:+.0f}" for f, g in tone["curve"].items()) + ")")  # fmt: skip
    dn = rep.get("denoise", {})
    if dn.get("reason"):
        print(f"hiss   : not applied - {dn['reason']}")
    if dn.get("engine", "off") != "off":
        loss = dn.get("deepfilternet_programme_loss_db")
        bypass = loss is not None and dn["engine"] == "spectral"
        note = f" (DeepFilterNet 3 bypassed: it would remove {-loss:.0f} dB of the music itself)" if bypass else ""
        print(f"hiss   : {dn['engine']}, limit {dn['limit_db']:g} dB{note}")
    if rep.get("superres_before"):
        print(f"AudioSR: recording reaches {rep['bandwidth_hz'] / 1000:.1f} kHz; extended above that before separation")
    elif rep.get("superres_skipped"):
        print(f"AudioSR: skipped - the recording already reaches {rep['bandwidth_hz'] / 1000:.1f} kHz, there is nothing to restore")
    elif rep.get("bandwidth_hz") and rep.get("cutoff_hz"):
        print(f"AudioSR: recording reaches {rep['bandwidth_hz'] / 1000:.1f} kHz; regenerated above "
              + ", ".join(f"{n} {hz / 1000:.1f} kHz" for n, hz in rep["cutoff_hz"].items()))  # fmt: skip
    m = rep["master"]
    print(f"master : peak {m['peak_db']} dBFS, make-up {m['gain_db']} dB, mono fold-down {rep['stereo']['mono_fold_down_db']} dB,"
          f" L/R correlation {rep['stereo']['correlation']}")  # fmt: skip
    print(f"time   : {result.seconds:.0f} s ({src['duration'] / max(result.seconds, 1e-6):.2f}x real time)\n")
    print(f"  {result.master_wav}\n  {result.master_flac}" + (f"\n  {result.master_mp3}" if result.master_mp3 else ""))
    for path in result.stems.values():
        print(f"  {path}")
    for warning in result.warnings:
        print(f"warning: {warning}")
    return 0


def _cmd_doctor(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="concert-remaster doctor", description="Check hardware acceleration, ffmpeg and engines.")
    _add_common(p)
    args = p.parse_args(argv)
    import importlib.metadata as md

    from . import hardware

    hw = hardware.detect(args.device)
    print(f"device   : {hw.device} ({hw.name}{f', {hw.vram_gb} GB' if hw.vram_gb else ''})")
    print(f"torch    : {hw.torch_version}")
    print(f"ffmpeg   : {hw.ffmpeg or 'NOT FOUND'}   ffprobe: {'ok' if hw.ffprobe else 'NOT FOUND'}")
    for package in ("pymss", "deepfilternet", "audiosr", "pedalboard"):
        try:
            print(f"{package:<14}: {md.version(package)}")
        except md.PackageNotFoundError:
            print(f"{package:<14}: NOT INSTALLED")
    for note in hw.notes:
        print(f"note     : {note}")
    return 0 if hw.ffmpeg else 1


def _cmd_presets(argv: list[str]) -> int:
    argparse.ArgumentParser(prog="concert-remaster presets", description="Show the built-in presets.").parse_args(argv)
    saved = list_mixes()
    print(f"saved mix settings ({mixes_dir()}): {', '.join(saved) if saved else 'none yet'}\n")
    for name, cfg in PRESETS.items():
        print(f"{name}: hall {cfg.hall_reverb:g} wet / RT60 {cfg.hall_rt60:g} s, width {cfg.stereo_width:g}, residual {cfg.residual_db:g} dB")
        for key, stem in cfg.stems.items():
            enhance = "-" if stem.enhance is None else f"{stem.enhance:g}"
            source = "+".join(stem.sources) + (" minus its instruments" if stem.subtract else "")
            print(f"  {key:<12} <- {source:<44} gain {stem.gain_db:+.1f} dB  pan {stem.pan:+.2f}"
                  f"  width {stem.width:.2f}  hall send {stem.hall_send:.1f}  tilt {stem.tilt:+.2f}  AudioSR {enhance}")  # fmt: skip
    return 0


def _cmd_ui(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="concert-remaster ui", description="Start the local web UI.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7861)
    p.add_argument("--jobs-dir", type=Path, default=Path("jobs"), help="where uploads and results are kept")
    p.add_argument("--no-browser", action="store_true")
    _add_common(p)
    args = p.parse_args(argv)
    from .webui import serve

    serve(args.host, args.port, args.models_dir, args.jobs_dir, args.device, open_browser=not args.no_browser)
    return 0


def _cmd_gui(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="concert-remaster gui", description="Start the desktop app (Qt).")
    p.add_argument("job", nargs="?", type=Path, help="optional: a previous result folder to open (e.g. output/my_tape)")
    p.add_argument("-o", "--output", type=Path, default=Path("output"), help="where results are written (default: ./output)")
    _add_common(p)
    args = p.parse_args(argv)
    from .gui import run_gui

    return run_gui(args.models_dir, args.output, args.device, args.job)


def _quiet_library_warnings() -> None:
    """Hide deprecation notices that the model libraries print about their own internals.

    They say nothing about the recording or the result and cannot be acted on from here. Anything
    else a library warns about is still shown.
    """
    import warnings

    for category, message in (
        (FutureWarning, r"Importing from timm\.models\.layers is deprecated"),
        (UserWarning, r"torch\.meshgrid: in an upcoming release"),
        (UserWarning, r"Argument 'onesided' has been deprecated"),
        (FutureWarning, r"`torch\.nn\.utils\.weight_norm` is deprecated"),
    ):
        warnings.filterwarnings("ignore", message=message, category=category)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    _quiet_library_warnings()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    if argv and argv[0] in SUBCOMMANDS and not Path(argv[0]).exists():
        return {"gui": _cmd_gui, "ui": _cmd_ui, "doctor": _cmd_doctor, "presets": _cmd_presets}[argv[0]](argv[1:])
    return _cmd_remaster(argv)


if __name__ == "__main__":
    sys.exit(main())
