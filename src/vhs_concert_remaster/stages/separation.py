"""Stage 2 - musical stem extraction with MVSep Mega 53 (pymss / MSST inference) and residual rejection."""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np

from ..models import MEGA53, MEGA_STEMS, ModelManager, ModelSpec, mega_stem_spec

StepProgress = Callable[[float, str], None]

# Separation effort: how much each 20-second window overlaps the next, and whether every window is
# also separated flipped (test-time augmentation) and the results averaged. More overlap means every
# moment is heard in more contexts and the seams between windows are averaged away; it costs time in
# proportion, not memory. (overlap fraction or None = the model's own default of 1/2, augmentation, relative time)
EFFORTS: dict[str, tuple[float | None, bool, float]] = {
    "fast": (0.25, False, 0.67),
    "normal": (None, False, 1.0),
    "high": (0.75, False, 2.0),
    "best": (0.75, True, 6.0),
}


def _chunk_size(config_path) -> int | None:
    """Window length in samples from an MSST config (``inference.chunk_size``, else ``audio.chunk_size``)."""
    import re

    try:
        text = open(config_path, encoding="utf-8").read()
    except OSError:
        return None
    found = {}
    for block in ("inference", "audio"):
        section = re.search(rf"^{block}:\s*\n((?:[ \t]+.*\n?|\s*\n)+)", text, re.M)
        value = section and re.search(r"^[ \t]+chunk_size:\s*(\d+)", section.group(1), re.M)
        if value:
            found[block] = int(value.group(1))
    return found.get("inference") or found.get("audio")


def total(arrays) -> np.ndarray:
    """Sum of equally shaped arrays, added one at a time.

    ``np.sum(list_of_stems, axis=0)`` first copies every stem into one array: twenty stems of a
    fifteen-minute recording are 12 GB. Adding in place needs the room of one stem.
    """
    out = None
    for array in arrays:
        if out is None:
            out = np.array(array, dtype=np.float32, copy=True)
        else:
            out = out + array if out.shape != np.broadcast_shapes(out.shape, np.shape(array)) else np.add(out, array, out=out)
    if out is None:
        raise ValueError("nothing to add")
    return out


def _quiet_logger() -> logging.Logger:
    logger = logging.getLogger("vhs_concert_remaster.pymss")
    logger.setLevel(logging.WARNING)
    logger.propagate = False
    if not logger.handlers:
        logger.addHandler(logging.NullHandler())
    return logger


def _run_model(
    spec: ModelSpec, manager: ModelManager, mix: np.ndarray, stems: list[str], device: str,
    progress: StepProgress | None, label: str, effort: str = "normal",
) -> dict[str, np.ndarray]:  # fmt: skip
    from pymss import MSSeparator

    def on_download(done: int, total: int, message: str) -> None:
        if progress:
            progress(0.0, f"{message} ({done / 2**20:.0f}/{total / 2**20:.0f} MB)")

    weights, config = manager.ensure(spec, progress=on_download)
    if progress:
        progress(0.0, f"Loading {spec.key}")
    if effort not in EFFORTS:
        raise ValueError(f"separation effort must be one of {', '.join(EFFORTS)}")
    overlap, augment, _ = EFFORTS[effort]
    params: dict = {"standardize": None, "normalize": False}
    chunk = _chunk_size(config) if overlap is not None else None
    if chunk:
        params["overlap_size"] = int(chunk * overlap)
    if augment:
        label += " (3 passes)"

    def on_progress(done, total, message=None) -> None:  # pymss counts across all augmentation passes
        if progress and total:
            progress(min(done / total, 1.0), label)

    separator = MSSeparator(
        model_type=spec.model_type, model_path=str(weights), config_path=str(config), device=device,
        store_dirs={}, logger=_quiet_logger(), use_tta=augment,
        progress_callback=on_progress,
        inference_params=params,
    )  # fmt: skip
    try:
        results = separator.separate(mix, pbar=False, stems=stems)
    finally:
        separator.close()
    out = {}
    for stem in list(results):
        audio = np.asarray(results.pop(stem), dtype=np.float32)  # popped, so each stem is held once, not twice
        audio = audio[None, :] if audio.ndim == 1 else audio.T
        if mix.shape[0] == 1 and audio.shape[0] > 1:
            audio = audio.mean(axis=0, keepdims=True)  # a mono recording has mono stems: half the memory from here on
        out[stem] = np.ascontiguousarray(audio, dtype=np.float32)
    return out


def combine_max_fft(parts: list[np.ndarray], n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    """Group several stems into one: per STFT bin keep the stem with the largest magnitude.

    This is MSST's ``max_fft`` ensemble. Mega 53 stems are hierarchical (``wind`` overlaps
    ``woodwind`` and ``brass``, ``percussion`` overlaps ``timpani``), so plain summing would
    double whatever two stems both contain; the per-bin maximum takes the union instead.
    """
    if len(parts) == 1:
        return parts[0]
    import torch

    window = torch.hann_window(n_fft)
    length = parts[0].shape[-1]
    specs = torch.stack([torch.stft(torch.from_numpy(p), n_fft, hop, window=window, return_complex=True) for p in parts])
    index = specs.abs().argmax(dim=0, keepdim=True)
    best = torch.gather(specs, 0, index)[0]
    return torch.istft(best, n_fft, hop, window=window, length=length).numpy().astype(np.float32)


def separate_groups(
    mix: np.ndarray,
    groups: dict[str, tuple[str, ...]],
    manager: ModelManager,
    device: str = "auto",
    stage2: str = "mega",
    progress: StepProgress | None = None,
    subtract: dict[str, tuple[str, ...]] | None = None,
    effort: str = "normal",
) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, np.ndarray]]:
    """Separate ``mix`` (44.1 kHz, channels x samples) into the named stem groups.

    ``subtract`` maps a stem to other stems whose audio is removed from it (a section minus its
    instruments). Returns ``(stems, residual, parents)``: ``residual = mix - sum(stems)`` is
    everything the stems did not claim (audience noise, coughs, leftover hiss), and ``parents``
    holds the full, un-subtracted audio of every stem that had something subtracted.
    """
    wanted = list(dict.fromkeys(s for sources in groups.values() for s in sources))
    unknown = [s for s in wanted if s not in MEGA_STEMS]
    if unknown:
        raise ValueError(f"Not Mega 53 stems: {', '.join(unknown)}")
    if stage2 == "mega":
        raw = _run_model(MEGA53, manager, mix, wanted, device, progress, f"Mega 53: {len(wanted)} stems", effort)
    elif stage2 == "per-stem":
        raw = {}
        for i, stem in enumerate(wanted):
            sub = (lambda f, m, i=i: progress((i + f) / len(wanted), m)) if progress else None
            raw.update(_run_model(mega_stem_spec(stem), manager, mix, [stem], device, sub, f"Mega 53: {stem}", effort))
    else:
        raise ValueError("stage2 must be 'mega' or 'per-stem'")
    stems = {name: combine_max_fft([raw[s] for s in sources]) for name, sources in groups.items()}
    parents: dict[str, np.ndarray] = {}
    for name, children in (subtract or {}).items():
        children = [c for c in children if c in stems and c != name]
        if name in stems and children:
            parents[name] = stems[name]
    for name, parent in parents.items():  # second pass, so a child is always subtracted in its original form
        children = [c for c in subtract[name] if c in stems and c != name]
        stems[name] = (parent - total(parents.get(c, stems[c]) for c in children)).astype(np.float32)
    residual = np.negative(total(stems.values()))
    residual += mix
    return stems, residual.astype(np.float32, copy=False), parents
