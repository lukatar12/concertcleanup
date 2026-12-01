"""Chunked overlap-add processing so hour-long recordings never have to fit on the GPU at once."""

from __future__ import annotations

from typing import Callable

import numpy as np


def chunk_starts(total: int, chunk: int, overlap: int) -> list[int]:
    if total <= chunk:
        return [0]
    step = chunk - overlap
    starts = list(range(0, total - overlap, step))
    return starts


def overlap_add(
    audio: np.ndarray,
    fn: Callable[[np.ndarray], np.ndarray],
    chunk: int,
    overlap: int,
    progress: Callable[[float], None] | None = None,
    out_channels: int | None = None,
) -> np.ndarray:
    """Run ``fn`` on overlapping chunks of ``audio`` (channels, samples) and crossfade the results.

    ``fn`` must return the same number of samples it was given. Chunks are blended with
    complementary raised-cosine ramps over ``overlap`` samples, which sum to exactly 1, so a
    pass-through ``fn`` reproduces the input.
    """
    if overlap * 2 > chunk:
        raise ValueError("overlap must be at most half the chunk length")
    total = audio.shape[-1]
    starts = chunk_starts(total, chunk, overlap)
    out = np.zeros((out_channels or audio.shape[0], total), dtype=np.float32)
    ramp = (0.5 - 0.5 * np.cos(np.pi * (np.arange(overlap) + 0.5) / overlap)).astype(np.float32) if overlap else None
    for i, start in enumerate(starts):
        end = min(start + chunk, total)
        piece = np.asarray(fn(audio[:, start:end]), dtype=np.float32)
        if piece.shape[-1] != end - start:
            raise RuntimeError(f"chunk function returned {piece.shape[-1]} samples for {end - start}")
        window = np.ones(end - start, dtype=np.float32)
        if overlap and i > 0:
            n = min(overlap, end - start)
            window[:n] = ramp[:n]
        if overlap and i < len(starts) - 1:
            window[-overlap:] *= ramp[::-1]
        out[:, start:end] += piece * window
        if progress:
            progress((i + 1) / len(starts))
    return out


def overlap_add_batched(
    audio: np.ndarray,
    fn: Callable[[list[np.ndarray]], list[np.ndarray]],
    chunk: int,
    overlap: int,
    batch: int = 1,
    progress: Callable[[float], None] | None = None,
) -> np.ndarray:
    """Like :func:`overlap_add`, but hands ``fn`` up to ``batch`` chunks at a time.

    Every chunk passed to ``fn`` has exactly ``chunk`` samples (the last one is zero-padded and
    trimmed afterwards), so a model can stack them into one batch.
    """
    if overlap * 2 > chunk:
        raise ValueError("overlap must be at most half the chunk length")
    total = audio.shape[-1]
    starts = chunk_starts(total, chunk, overlap)
    out = np.zeros_like(audio, dtype=np.float32)
    ramp = (0.5 - 0.5 * np.cos(np.pi * (np.arange(overlap) + 0.5) / overlap)).astype(np.float32) if overlap else None
    for first in range(0, len(starts), max(1, batch)):
        group = starts[first : first + max(1, batch)]
        pieces = []
        for start in group:
            piece = audio[:, start : min(start + chunk, total)]
            pieces.append(np.pad(piece, ((0, 0), (0, chunk - piece.shape[-1]))) if piece.shape[-1] < chunk else piece)
        results = fn(pieces)
        if len(results) != len(pieces):
            raise RuntimeError("batch function returned a different number of chunks")
        for offset, (start, piece) in enumerate(zip(group, results)):
            i = first + offset
            end = min(start + chunk, total)
            piece = np.asarray(piece, dtype=np.float32)[:, : end - start]
            window = np.ones(end - start, dtype=np.float32)
            if overlap and i > 0:
                window[:overlap] = ramp[: end - start][:overlap]
            if overlap and i < len(starts) - 1:
                window[-overlap:] *= ramp[::-1]
            out[:, start:end] += piece * window
        if progress:
            progress(min(first + len(group), len(starts)) / len(starts))
    return out
