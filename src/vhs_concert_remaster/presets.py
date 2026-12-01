"""Remaster configuration and presets."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass
class StemConfig:
    label: str
    sources: tuple[str, ...]  # MVSep Mega 53 stems grouped into this stem (combined per STFT bin by max magnitude)
    gain_db: float = 0.0
    pan: float = 0.0  # -1 (left) .. +1 (right); 0.15 = 15% right
    width: float = 0.5  # 0 = mono point source, 1 = full decorrelated spread (scaled by stereo_width)
    hall_send: float = 1.0  # relative reverb send; > 1 pushes the stem to the back of the stage
    enhance: float | None = None  # AudioSR wet/dry (0..1); None = this stem is never super-resolved
    mute: bool = False
    # Other stems of this config whose audio is removed from this one. A section stem such as
    # "strings" minus its instruments keeps whatever the per-instrument stems did not claim, so the
    # instruments plus the section remainder always add up to the full section.
    subtract: tuple[str, ...] = ()
    family: str = "other"  # strings | woodwind | brass | percussion | keys | guitar | bass | voice | other (colour in the stage view)
    # Register tilt, -1..1: places the stem's low notes to the right and its high notes to the left
    # (positive values), the way a string section sits. 0 = the whole stem at its pan position.
    tilt: float = 0.0
    # A stem only a score can produce (first and second violins sound alike; only the notes differ).
    # Without a score that has a part for it, it is simply not extracted.
    score_only: bool = False
    # A stem that is already stereo and must keep its own image (a reference recording): it is not
    # collapsed to mono and re-widened like the stems separated from a mono recording.
    keep_stereo: bool = False


@dataclass
class RemasterConfig:
    preset: str = "orchestra-piano"
    # Stage 1 - pre-cleanup
    declip: bool = True  # rebuild peaks chopped off at the recorder's ceiling (only acts when there are some)
    highpass_hz: float = 30.0
    hum: str = "auto"  # auto | 50 | 60 | off
    hum_threshold_db: float = 8.0  # a harmonic is notched when it stands this far above its neighbourhood
    hum_max_hz: float = 1000.0
    # Tonal restoration: re-balances a dull or boomy recording towards the long-term spectrum of a
    # well-recorded orchestra, using only what is on the tape (no generation). auto = only for
    # band-limited recordings (a full-band one keeps its own balance); on = always; off = never.
    tone: str = "auto"
    tone_amount: float = 0.75  # 0..1 of the measured correction
    tone_max_boost_db: float = 14.0
    denoise: bool = True
    # auto: DeepFilterNet 3 when it leaves the programme intact, otherwise the music-safe spectral reducer
    denoiser: str = "auto"  # auto | deepfilternet | spectral
    denoise_atten_db: float = 14.0  # attenuation limit; 12-15 dB keeps the pass gentle
    # Stage 2 - separation
    stage2: str = "mega"  # mega (one 53-stem pass) | per-stem (single-instrument checkpoints)
    separation_effort: str = "normal"  # fast | normal | high | best: window overlap and augmentation (see stages.separation.EFFORTS)
    # Optional score of the piece (MIDI, one track per instrument). Its notes decide how a section stem
    # is shared among the section's instruments, which the separator alone cannot do reliably.
    score: str | None = None
    score_min_confidence: float = 0.45  # below this the score does not match the recording and is ignored
    # Optional clean recording of the same music without the soloist (an accompaniment track). It is
    # aligned, time-warped and re-tuned to the performance and offered as its own stem, wherever its
    # pitch content matches the performance at least this well (0..1).
    reference: str | None = None
    reference_min_match: float = 0.65
    # How slowly the reference's tempo may drift while it follows the performance (seconds of
    # smoothing). Larger = steadier orchestra but looser ensemble with the soloist; 0 = follow the
    # alignment exactly (audibly lurching).
    reference_smooth_s: float = 4.0
    # Everything the stems did not claim: room ambience, instruments that were not chosen, and on a tape
    # also audience noise. -6 dB keeps the recording natural; lower it (to -24 or so) for a noisy audience.
    residual_db: float = -6.0  # <= -90 discards it
    # The deep bass is almost never assigned to an instrument stem, so the residual below this frequency
    # is always kept at full level in the centre, whatever residual_db says. 0 disables that.
    residual_bass_hz: float = 180.0
    # A stem this far below the loudest one is treated as "not in this recording": it gets no file,
    # no mixer strip, and its (leakage) audio stays in the residual.
    empty_stem_db: float = -35.0
    # Stage 3 - super-resolution
    superres: bool = True
    sr_steps: int = 50  # DDIM steps per chunk
    sr_guidance: float = 3.5
    sr_seed: int = 42
    sr_batch: int = 2  # chunks diffused together: 2 fits a 16 GB card (10.5 GB), 4 does not
    # before: the whole recording is extended first and the separator then works on full-band audio
    # (one AudioSR pass, the empty band's hiss is replaced, no per-stem amount). after: each stem is
    # extended separately once it has been separated (per-stem AI-enhance amounts, one pass per stem).
    sr_order: str = "before"
    sr_amount: float = 0.7  # how much of the generated band is added when sr_order is "before"
    sr_chunk_s: float = 10.24
    sr_overlap_s: float = 0.64
    sr_cutoff_hz: float = 0.0  # where the generated highs begin; 0 = where the recording's own content ends (measured)
    sr_ceiling_hz: float = 0.0  # nothing is generated above this; 0 = no ceiling
    sr_skip_above_hz: float = 16000.0  # stems that already reach this bandwidth are left alone
    # Stage 4 - stereo upmix + hall
    source_mode: str = "auto"  # auto | mono | stereo (keep the stems' own stereo image)
    stereo_width: float = 0.8
    hall_reverb: float = 0.2  # wet level, useful range 0.10-0.35
    hall_rt60: float = 2.1  # seconds
    hall_er_width: float = 0.8  # early-reflection width 0..1
    hall_predelay_ms: float = 22.0
    hall_ir: str | None = None  # optional stereo (2ch) or true-stereo (4ch) impulse response .wav
    # Stage 5 - master
    bus_compressor: bool = True
    comp_threshold_db: float = -16.0
    comp_ratio: float = 1.6
    target_peak_db: float = -1.0
    mp3_kbps: int = 0  # also write the master as MP3 at this bitrate (0 = no)
    limiter: bool = True
    stems: dict[str, StemConfig] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "RemasterConfig":
        names = {f.name for f in fields(cls)}
        cfg = cls(**{k: v for k, v in data.items() if k in names and k != "stems"})
        stem_fields = {f.name for f in fields(StemConfig)}
        for name, stem in (data.get("stems") or {}).items():
            stem = {k: v for k, v in stem.items() if k in stem_fields}
            stem["sources"] = tuple(stem.get("sources", ()))
            stem["subtract"] = tuple(stem.get("subtract", ()))
            cfg.stems[name] = StemConfig(**stem)
        return cfg

    def cache_key(self, stage: int) -> dict:
        """The settings that determine the output of stages 1..``stage`` (used to reuse work files)."""
        d = self.to_dict()
        keys = ["declip", "highpass_hz", "hum", "hum_threshold_db", "hum_max_hz", "denoise", "denoiser", "denoise_atten_db", "source_mode",
                "sr_skip_above_hz", "tone", "tone_amount", "tone_max_boost_db", "sr_order"]
        if self.superres and self.sr_order == "before":  # then AudioSR is part of stage 1
            keys += ["superres", "sr_amount", "sr_steps", "sr_guidance", "sr_seed", "sr_chunk_s", "sr_overlap_s", "sr_cutoff_hz", "sr_ceiling_hz"]
            d["s1_sr_method"] = 3
            keys.append("s1_sr_method")
        d["s1_method"] = 7  # bump when stage 1 changes so older work files are redone
        keys.append("s1_method")
        if stage >= 2:
            keys += ["stage2", "empty_stem_db"]
        if stage >= 3:
            keys += ["sr_steps", "sr_guidance", "sr_seed", "sr_chunk_s", "sr_overlap_s", "sr_skip_above_hz", "sr_cutoff_hz", "sr_ceiling_hz"]
        out = {k: d[k] for k in keys}
        if stage >= 2 and self.separation_effort != "normal":  # left out at the default, so existing work files stay valid
            out["separation_effort"] = self.separation_effort
        if stage >= 3:
            out["sr_method"] = 5  # bump when stage 3 changes so older work files are redone
        if stage >= 2 and self.reference:
            try:
                stat = Path(self.reference).stat()
                out["reference"] = [str(Path(self.reference).resolve()), stat.st_size, int(stat.st_mtime), self.reference_min_match, self.reference_smooth_s, "v3"]
            except OSError:
                out["reference"] = [self.reference, "missing"]
        if stage >= 2 and self.score:
            try:
                stat = Path(self.score).stat()
                out["score"] = [str(Path(self.score).resolve()), stat.st_size, int(stat.st_mtime), self.score_min_confidence, "v6"]
            except OSError:
                out["score"] = [self.score, "missing"]
        if stage >= 2:
            out["sources"] = {n: [list(s.sources), list(s.subtract), s.score_only] for n, s in self.stems.items()}
        if stage >= 3:
            out["sr_stems"] = sorted(n for n, s in self.stems.items() if s.enhance is not None) if self.superres else []
        return out


_PIANO = StemConfig("Piano", ("piano",), gain_db=2.0, pan=-0.10, width=0.35, hall_send=0.9, enhance=0.6, family="keys")
_STRINGS = StemConfig("Strings", ("bowed_strings",), pan=0.0, width=1.0, hall_send=1.0, enhance=0.5, family="strings")
_WINDS = StemConfig("Winds/Brass", ("wind", "woodwind", "brass"), pan=0.15, width=0.3, hall_send=1.1, enhance=0.5, family="woodwind")
_PERC = StemConfig("Percussion", ("timpani", "percussion"), pan=0.0, width=0.2, hall_send=1.6, gain_db=-1.0, family="percussion")
_VOCALS = StemConfig("Vocals", ("vocal",), pan=0.0, width=0.25, hall_send=1.0, enhance=0.4, family="voice")

PRESETS: dict[str, RemasterConfig] = {
    # Piano concerto: soloist slightly left of centre and forward, orchestra wide behind it.
    "orchestra-piano": RemasterConfig(
        preset="orchestra-piano",
        stems={"piano": _PIANO, "strings": _STRINGS, "winds_brass": _WINDS, "percussion": _PERC},
    ),
    # Orchestra without soloist.
    "orchestra": RemasterConfig(
        preset="orchestra",
        stems={"strings": _STRINGS, "winds_brass": _WINDS, "percussion": _PERC,
               "piano": StemConfig("Piano", ("piano",), pan=-0.25, width=0.3, hall_send=1.1, enhance=0.5)},
    ),
    # Full orchestra split by instrument and seated in the usual (American) layout, seen from the
    # audience: violins left, violas and cellos right of centre, basses far right, woodwinds in the
    # middle, horns back left, trumpets / trombones / tuba back right, timpani and percussion at the back.
    "orchestra-seated": RemasterConfig(
        preset="orchestra-seated",
        stems={
            "violins": StemConfig("Violins", ("violin",), pan=-0.3, width=0.7, hall_send=0.9, family="strings", tilt=0.35),
            "violins1": StemConfig("Violins I", ("violin",), pan=-0.75, width=0.35, hall_send=0.9, family="strings", score_only=True),
            "violins2": StemConfig("Violins II", ("violin",), pan=-0.6, width=0.35, hall_send=1.0, family="strings", score_only=True),
            "violas": StemConfig("Violas", ("viola",), pan=0.2, width=0.3, hall_send=1.0, family="strings"),
            "cellos": StemConfig("Cellos", ("cello",), pan=0.45, width=0.3, hall_send=1.0, family="strings"),
            "basses": StemConfig("Double basses", ("double-bass",), pan=0.7, width=0.15, hall_send=1.1, family="strings"),
            "strings": StemConfig("Strings (section)", ("bowed_strings",), pan=0.0, width=1.0, hall_send=1.0, enhance=0.5,
                                  subtract=("violins", "violins1", "violins2", "violas", "cellos", "basses"), family="strings", tilt=0.25),
            "flutes": StemConfig("Flutes", ("flute",), pan=-0.12, width=0.12, hall_send=1.25, family="woodwind"),
            "oboes": StemConfig("Oboes", ("oboe",), pan=0.1, width=0.12, hall_send=1.25, family="woodwind"),
            "clarinets": StemConfig("Clarinets", ("clarinet",), pan=-0.18, width=0.12, hall_send=1.35, family="woodwind"),
            "bassoons": StemConfig("Bassoons", ("bassoon",), pan=0.16, width=0.12, hall_send=1.35, family="woodwind"),
            "horns": StemConfig("Horns", ("french-horn",), pan=-0.35, width=0.2, hall_send=1.5, family="brass"),
            "trumpets": StemConfig("Trumpets", ("trumpet",), pan=0.25, width=0.12, hall_send=1.5, family="brass"),
            "trombones": StemConfig("Trombones", ("trombone",), pan=0.45, width=0.15, hall_send=1.55, family="brass"),
            "tuba": StemConfig("Tuba", ("tuba",), pan=0.6, width=0.1, hall_send=1.55, family="brass"),
            "winds": StemConfig("Winds/Brass (section)", ("wind", "woodwind", "brass"), pan=0.0, width=0.5, hall_send=1.45,
                                enhance=0.5, family="woodwind",
                                subtract=("flutes", "oboes", "clarinets", "bassoons", "horns", "trumpets", "trombones", "tuba")),
            "timpani": StemConfig("Timpani", ("timpani",), pan=0.05, width=0.15, hall_send=1.7, family="percussion"),
            "percussion": StemConfig("Percussion", ("percussion",), pan=-0.45, width=0.25, hall_send=1.7, gain_db=-1.0,
                                     subtract=("timpani",), family="percussion"),
            "harp": StemConfig("Harp", ("harp",), pan=-0.62, width=0.15, hall_send=1.1, family="keys"),
            "piano": StemConfig("Piano", ("piano",), pan=-0.18, width=0.35, hall_send=0.75, enhance=0.6, family="keys"),
        },
    ),
    # Piano with string orchestra (Bach / Mozart concertos): the strings split by instrument and seated.
    "piano-strings": RemasterConfig(
        preset="piano-strings",
        stems={
            "piano": StemConfig("Piano", ("piano",), gain_db=2.0, pan=-0.08, width=0.35, hall_send=0.75, enhance=0.6, family="keys"),
            "violins": StemConfig("Violins", ("violin",), pan=-0.3, width=0.7, hall_send=0.95, family="strings", tilt=0.35),
            "violins1": StemConfig("Violins I", ("violin",), pan=-0.75, width=0.35, hall_send=0.95, family="strings", score_only=True),
            "violins2": StemConfig("Violins II", ("violin",), pan=-0.6, width=0.35, hall_send=1.05, family="strings", score_only=True),
            "violas": StemConfig("Violas", ("viola",), pan=0.2, width=0.3, hall_send=1.05, family="strings"),
            "cellos": StemConfig("Cellos", ("cello",), pan=0.45, width=0.3, hall_send=1.05, family="strings"),
            "basses": StemConfig("Double basses", ("double-bass",), pan=0.7, width=0.15, hall_send=1.15, family="strings"),
            "strings": StemConfig("Strings (section)", ("bowed_strings",), pan=0.0, width=1.0, hall_send=1.05, enhance=0.5,
                                  subtract=("violins", "violins1", "violins2", "violas", "cellos", "basses"), family="strings", tilt=0.25),
        },
    ),
    # Jazz band on a club stage, seen from the audience: drums centre back, bass beside them, piano
    # left, guitar right, horns in front (saxophone left of centre, trumpet and trombone right of
    # centre), violin front left. A small, fairly dry room instead of a concert hall. Untick what the
    # band does not have; stems that turn out empty are dropped anyway.
    "jazz-band": RemasterConfig(
        preset="jazz-band", stereo_width=0.7, hall_reverb=0.1, hall_rt60=1.0, hall_er_width=0.6, hall_predelay_ms=12.0,
        stems={
            "drums": StemConfig("Drums", ("drums",), pan=0.0, width=0.55, hall_send=1.0, family="percussion"),
            "bass": StemConfig("Double bass", ("double-bass", "bass"), pan=0.08, width=0.0, hall_send=0.6, family="bass"),
            "piano": StemConfig("Piano", ("piano",), pan=-0.35, width=0.4, hall_send=0.9, enhance=0.5, family="keys", tilt=-0.4),
            "guitar": StemConfig("Guitar", ("guitar", "electric-guitar", "acoustic-guitar"), pan=0.4, width=0.2, hall_send=0.9,
                                 enhance=0.4, family="guitar"),
            "saxophone": StemConfig("Saxophone", ("saxophone",), pan=-0.15, width=0.15, hall_send=0.8, enhance=0.5, family="woodwind"),
            "clarinet": StemConfig("Clarinet", ("clarinet",), pan=-0.25, width=0.12, hall_send=0.8, family="woodwind"),
            "trumpet": StemConfig("Trumpet", ("trumpet",), pan=0.15, width=0.12, hall_send=0.8, family="brass"),
            "trombone": StemConfig("Trombone", ("trombone",), pan=0.28, width=0.12, hall_send=0.85, family="brass"),
            "brass": StemConfig("Brass (section)", ("brass",), pan=0.2, width=0.4, hall_send=0.9, enhance=0.4,
                                subtract=("trumpet", "trombone"), family="brass"),
            "violin": StemConfig("Violin", ("violin",), pan=-0.45, width=0.15, hall_send=0.9, family="strings"),
            "organ": StemConfig("Organ", ("organ",), pan=-0.3, width=0.5, hall_send=0.9, family="keys"),
            "vibes": StemConfig("Vibes / mallets", ("marimba", "glockenspiel"), pan=0.3, width=0.3, hall_send=1.0, family="percussion"),
        },
    ),
    # Recital: one instrument, a narrower stage and a slightly drier hall.
    "solo-piano": RemasterConfig(
        preset="solo-piano", hall_reverb=0.16, hall_rt60=1.8,
        stems={"piano": StemConfig("Piano", ("piano",), pan=0.0, width=0.55, hall_send=1.0, enhance=0.6, family="keys", tilt=-0.5)},
    ),
}  # fmt: skip


def get_preset(name: str, vocals: bool = False) -> RemasterConfig:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset '{name}'. Choices: {', '.join(PRESETS)}")
    cfg = copy.deepcopy(PRESETS[name])
    if vocals:
        cfg.stems["vocals"] = copy.deepcopy(_VOCALS)
    return cfg


REFERENCE = "reference"
ORCHESTRA_FAMILIES = ("strings", "woodwind", "brass", "percussion")


def use_reference(cfg: RemasterConfig, path: str | Path, duck_db: float | None = None) -> RemasterConfig:
    """Add a clean reference recording of the orchestra to ``cfg``.

    It becomes a stem of its own ("Reference orchestra") with its real stereo image, and it replaces
    the orchestra separated from the damaged performance: those stems are muted (they stay in the
    mixer and can be brought back). Two orchestras playing the same notes at slightly different
    moments sound doubled, so mixing both is the exception: pass ``duck_db`` to keep the
    performance's orchestra, turned down by that much. Soloist stems and the residual are not touched.
    """
    cfg.reference = str(path)
    if REFERENCE not in cfg.stems:
        for stem in cfg.stems.values():
            if stem.family in ORCHESTRA_FAMILIES:
                if duck_db is None:
                    stem.mute = True
                else:
                    stem.gain_db -= abs(duck_db)
        cfg.stems[REFERENCE] = StemConfig("Reference orchestra", (), gain_db=-3.0, pan=0.0, width=1.0, hall_send=0.5, family="reference", keep_stereo=True)
    return cfg


def select_stems(cfg: RemasterConfig, names: list[str] | tuple[str, ...], score: bool = False) -> RemasterConfig:
    """Keep only the named stems of ``cfg`` (in the preset's order). Whatever the remaining stems do
    not claim ends up in the residual, so leave out only instruments that are not in the recording.

    The choice is completed so that it cannot silently produce nothing:

    * with a score, the section stem of every chosen instrument is added, because the score works by
      dividing that section among its instruments;
    * without a score, stems only a score can produce (first / second violins) fall back to the
      ordinary stem they would have replaced (Violins).
    """
    unknown = [n for n in names if n not in cfg.stems]
    if unknown:
        raise ValueError(f"Not in preset '{cfg.preset}': {', '.join(unknown)}. Available: {', '.join(cfg.stems)}")
    if not names:
        raise ValueError("Choose at least one stem.")
    names = list(names)
    if score:
        # ... but only where there is something to divide: a section with a single chosen instrument
        # (timpani alone in the percussion) is left out, since that instrument's own stem already is
        # the whole of it and the "rest of the section" would only collect noise. Stems that exist
        # only through the score always need their section.
        def needs_section(section: StemConfig) -> bool:
            chosen = [c for c in section.subtract if c in names]
            return len(chosen) >= 2 or any(cfg.stems[c].score_only for c in chosen)

        names += [n for n, s in cfg.stems.items() if n not in names and needs_section(s)]
    else:
        fallback = {"violins1": "violins", "violins2": "violins"}
        for name in [n for n in names if cfg.stems[n].score_only]:
            names.remove(name)
            base = fallback.get(name)
            if base in cfg.stems and base not in names:
                names.append(base)
        if not names:
            raise ValueError("The chosen stems need a score. Add a MIDI score, or choose other instruments.")
    cfg.stems = {n: s for n, s in cfg.stems.items() if n in names}
    for stem in cfg.stems.values():
        stem.subtract = tuple(c for c in stem.subtract if c in cfg.stems)
    return cfg


# ---- saved mix settings ---------------------------------------------------------------------
# A mix file holds everything decided in the mixer (stages 4-5): where each instrument sits, its level,
# width, depth and enhancement, the hall and the master settings, plus which instruments were chosen.
# It holds nothing about a particular recording, so it can be applied to any other file.

MIX_FORMAT = 1
MIX_STEM_FIELDS = ("gain_db", "pan", "width", "hall_send", "enhance", "mute", "tilt")
MIX_GLOBAL_FIELDS = (
    "stereo_width", "hall_reverb", "hall_rt60", "hall_er_width", "hall_predelay_ms", "hall_ir", "residual_db",
    "residual_bass_hz", "bus_compressor", "comp_threshold_db", "comp_ratio", "target_peak_db", "limiter",
)  # fmt: skip


def mixes_dir() -> Path:
    """Where named mix settings live (shared by the desktop app and the CLI)."""
    return Path.home() / ".concert-remaster" / "mixes"


def mix_to_dict(cfg: RemasterConfig, name: str = "") -> dict:
    return {
        "format": MIX_FORMAT,
        "name": name,
        "preset": cfg.preset,
        "stems": {n: {f: getattr(s, f) for f in MIX_STEM_FIELDS} for n, s in cfg.stems.items()},
        **{f: getattr(cfg, f) for f in MIX_GLOBAL_FIELDS},
    }


def apply_mix(cfg: RemasterConfig, data: dict) -> list[str]:
    """Apply saved mix settings to ``cfg``. Stems are matched by name; returns the stems of ``cfg``
    that the file says nothing about (they keep their current settings)."""
    if not isinstance(data, dict) or not isinstance(data.get("stems"), dict):
        raise ValueError("This is not a mix settings file.")
    for key in MIX_GLOBAL_FIELDS:
        if key in data:
            current = getattr(cfg, key)
            value = data[key]
            if isinstance(current, bool):
                value = bool(value)
            elif isinstance(current, float) and value is not None:
                value = float(value)
            setattr(cfg, key, value)
    for name, values in data["stems"].items():
        stem = cfg.stems.get(name)
        if stem is None or not isinstance(values, dict):
            continue
        for key in MIX_STEM_FIELDS:
            if key not in values:
                continue
            value = values[key]
            if key == "mute":
                stem.mute = bool(value)
            elif key == "enhance":
                if stem.enhance is not None and value is not None:  # only stems that can be enhanced at all
                    stem.enhance = float(min(max(value, 0.0), 1.0))
            elif value is not None:
                setattr(stem, key, float(value))
        stem.pan = float(min(max(stem.pan, -1.0), 1.0))
        stem.tilt = float(min(max(stem.tilt, -1.0), 1.0))
    return [n for n in cfg.stems if n not in data["stems"]]


def mix_path(name_or_path: str | Path) -> Path:
    """A path is used as given; a bare name refers to ``<home>/.concert-remaster/mixes/<name>.json``."""
    text = str(name_or_path)
    path = Path(text)
    if path.suffix.lower() == ".json" or path.parent != Path("."):
        return path
    safe = re.sub(r'[\\/:*?"<>|]+', "_", text).strip(" .") or "mix"
    return mixes_dir() / f"{safe}.json"


def save_mix(cfg: RemasterConfig, name_or_path: str | Path) -> Path:
    path = mix_path(name_or_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(mix_to_dict(cfg, path.stem), indent=1), "utf-8")
    return path


def load_mix(name_or_path: str | Path) -> dict:
    path = mix_path(name_or_path)
    if not path.is_file():
        raise ValueError(f"Mix settings not found: {path}")
    try:
        data = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not read {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("stems"), dict):
        raise ValueError(f"{path} is not a mix settings file.")
    return data


def list_mixes() -> list[str]:
    folder = mixes_dir()
    return sorted(p.stem for p in folder.glob("*.json")) if folder.is_dir() else []


def config_from_mix(data: dict, vocals: bool = False) -> RemasterConfig:
    """The preset and instrument choice recorded in a mix file, with its settings applied."""
    preset = data.get("preset") if data.get("preset") in PRESETS else "orchestra-seated"
    cfg = get_preset(preset, vocals=vocals or "vocals" in data["stems"])
    chosen = [n for n in cfg.stems if n in data["stems"]]
    if chosen:
        select_stems(cfg, chosen)
    apply_mix(cfg, data)
    return cfg


def resolve_ir(cfg: RemasterConfig) -> Path | None:
    return Path(cfg.hall_ir) if cfg.hall_ir else None
