"""Model registry and Hugging Face model manager (download, cache, integrity checks)."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ProgressFn = Callable[[int, int, str], None]  # (bytes_done, bytes_total, message)

PYMSS_REPO = "baicai1145/pymss"  # pymss model catalog mirror on Hugging Face
MEGA_REPO = "oulianov/mvsep_mega_53"  # ZFTurbo MSST v1.0.21 release mirror
MEGA_STEM_REPO = "noblebarkrr/BS-Roformer-MVSep-Mega-53-stems"

# Output order of the MVSep Mega 53 model (training.instruments in its YAML).
MEGA_STEMS: tuple[str, ...] = (
    "accordion", "acoustic-guitar", "back-vocal", "banjo", "bass", "bassoon", "bells", "bowed_strings",
    "brass", "cello", "clarinet", "congas", "digital-piano", "dobro", "double-bass", "drums",
    "electric-guitar", "flute", "french-horn", "glockenspiel", "guitar", "harmonica", "harp", "harpsichord",
    "hh", "keys", "kick", "lead-vocal", "mandolin", "marimba", "oboe", "organ", "percussion", "piano",
    "saxophone", "sitar", "snare", "strings", "synth", "tambourine", "timpani", "toms", "triangle",
    "trombone", "trumpet", "tuba", "ukulele", "viola", "violin", "vocal", "wind", "wind-chimes", "woodwind",
)  # fmt: skip

HTDEMUCS_STEMS: tuple[str, ...] = ("drums", "bass", "other", "vocals", "guitar", "piano")


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo: str
    weights: str  # path inside the repo
    config: str  # path inside the repo
    model_type: str  # pymss runtime model family
    stems: tuple[str, ...]
    size_mb: int
    description: str

    @property
    def files(self) -> tuple[str, str]:
        return (self.weights, self.config)


VOCAL_MODELS: dict[str, ModelSpec] = {
    "hyperace-v2": ModelSpec(
        "hyperace-v2", PYMSS_REPO,
        "vocal/vocal_extraction/bs_roformer_voc_hyperacev2.ckpt",
        "vocal/vocal_extraction/bs_roformer_voc_hyperacev2.yaml",
        "bs_roformer", ("vocals",), 275, "BS-Roformer HyperACE v2 vocals (unwa) - best quality",
    ),
    "resurrection": ModelSpec(
        "resurrection", PYMSS_REPO,
        "vocal/vocal_extraction/BS-Roformer-Resurrection.ckpt",
        "vocal/vocal_extraction/BS-Roformer-Resurrection.yaml",
        "bs_roformer", ("vocals",), 195, "BS-Roformer Resurrection vocals (unwa) - smaller download",
    ),
    "kim-melband": ModelSpec(
        "kim-melband", PYMSS_REPO,
        "vocal/vocal_extraction/Kim_MelBandRoformer.ckpt",
        "vocal/vocal_extraction/Kim_MelBandRoformer.yaml",
        "mel_band_roformer", ("vocals",), 871, "Mel-Band Roformer vocals (Kimberley Jensen)",
    ),
}  # fmt: skip
DEFAULT_VOCAL_MODEL = "hyperace-v2"

MEGA53 = ModelSpec(
    "mega53", MEGA_REPO,
    "mvsep_mega_model_bs_roformer_53_stems_v1.ckpt",
    "mvsep_mega_model_bs_roformer_53_stems.yaml",
    "bs_roformer", MEGA_STEMS, 1306, "MVSep Mega 53 Stems BS-Roformer v1 (ZFTurbo) - all stems in one pass",
)  # fmt: skip

HTDEMUCS_6S = ModelSpec(
    "htdemucs_6s", PYMSS_REPO,
    "music_stems/six_stem/HTDemucs4_6stems.th",
    "music_stems/six_stem/HTDemucs4_6stems.yaml",
    "htdemucs", HTDEMUCS_STEMS, 52, "HTDemucs v4 6-stem (Meta) - fast, no strings stem",
)  # fmt: skip


def mega_stem_spec(stem: str) -> ModelSpec:
    """Single-instrument checkpoint split out of the Mega 53 model."""
    if stem not in MEGA_STEMS:
        raise KeyError(f"'{stem}' is not a Mega 53 stem")
    base = f"v1/bs_mega_53stem_{stem}_mvsep"
    return ModelSpec(
        f"mega53-{stem}", MEGA_STEM_REPO, f"{base}.ckpt", f"{base}_config.yaml",
        "bs_roformer", (stem,), 74, f"Mega 53 single-stem checkpoint: {stem}",
    )  # fmt: skip


def all_specs() -> list[ModelSpec]:
    return [*VOCAL_MODELS.values(), MEGA53, HTDEMUCS_6S]


class ModelError(RuntimeError):
    pass


def _sha256_file(path: Path, on_bytes: Callable[[int], None] | None = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
            if on_bytes:
                on_bytes(len(chunk))
    return h.hexdigest()


def _git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class ModelManager:
    """Downloads model files from Hugging Face into ``root`` and verifies them.

    Layout: ``<root>/<owner>__<repo>/<path in repo>``. A ``manifest.json`` records the
    size and SHA-256 of every verified file, so later runs only need an existence and
    size check; ``verify=True`` re-hashes against the manifest and the Hub metadata.
    """

    def __init__(self, root: str | os.PathLike = "models", offline: bool = False):
        self.root = Path(root).resolve()
        self.offline = offline or os.environ.get("HF_HUB_OFFLINE") == "1"
        self.root.mkdir(parents=True, exist_ok=True)
        self._manifest_path = self.root / "manifest.json"
        self._lock = threading.Lock()

    # -- manifest -----------------------------------------------------------------
    def _read_manifest(self) -> dict:
        try:
            return json.loads(self._manifest_path.read_text("utf-8"))
        except (OSError, ValueError):
            return {}

    def _record(self, key: str, size: int, sha256: str) -> None:
        with self._lock:
            manifest = self._read_manifest()
            manifest[key] = {"size": size, "sha256": sha256, "verified_at": int(time.time())}
            tmp = self._manifest_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(manifest, indent=1), "utf-8")
            tmp.replace(self._manifest_path)

    # -- paths / status -----------------------------------------------------------
    def local_path(self, repo: str, filename: str) -> Path:
        return self.root / repo.replace("/", "__") / filename

    def _key(self, repo: str, filename: str) -> str:
        return f"{repo}/{filename}"

    def is_cached(self, spec: ModelSpec) -> bool:
        manifest = self._read_manifest()
        for filename in spec.files:
            path, entry = self.local_path(spec.repo, filename), manifest.get(self._key(spec.repo, filename))
            if not entry or not path.is_file() or path.stat().st_size != entry["size"]:
                return False
        return True

    # -- hub ------------------------------------------------------------------------
    def _remote_info(self, repo: str, filenames: list[str]) -> dict[str, dict]:
        from huggingface_hub import HfApi

        try:
            infos = HfApi().get_paths_info(repo, filenames, repo_type="model")
        except Exception as exc:  # network, auth, missing repo
            raise ModelError(f"Could not query Hugging Face for {repo}: {exc}") from exc
        out = {}
        for info in infos:
            lfs = getattr(info, "lfs", None)
            sha256 = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
            out[info.path] = {"size": info.size, "sha256": sha256, "blob_id": info.blob_id}
        missing = [f for f in filenames if f not in out]
        if missing:
            raise ModelError(f"{repo} does not contain: {', '.join(missing)}")
        return out

    def _download(self, repo: str, filename: str, dest: Path, size: int, progress: ProgressFn | None) -> str:
        """Stream ``filename`` to ``dest`` (resuming a partial file); returns its SHA-256."""
        from huggingface_hub import hf_hub_url

        url = hf_hub_url(repo, filename)
        part = dest.with_name(dest.name + ".part")
        dest.parent.mkdir(parents=True, exist_ok=True)
        label = f"Downloading {Path(filename).name}"
        last_error: Exception | None = None
        for attempt in range(4):
            done = part.stat().st_size if part.exists() else 0
            if done > size:
                part.unlink()
                done = 0
            if done < size:
                headers = {"User-Agent": "vhs-concert-remaster"}
                if token := os.environ.get("HF_TOKEN"):
                    headers["Authorization"] = f"Bearer {token}"
                if done:
                    headers["Range"] = f"bytes={done}-"
                try:
                    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as resp:
                        if done and resp.status != 206:  # server ignored the range request
                            done = 0
                        with open(part, "ab" if done else "wb") as f:
                            while chunk := resp.read(1 << 20):
                                f.write(chunk)
                                done += len(chunk)
                                if progress:
                                    progress(done, size, label)
                except (urllib.error.URLError, OSError, TimeoutError) as exc:
                    last_error = exc
                    time.sleep(1.5 * (attempt + 1))
                    continue
            if part.stat().st_size == size:
                digest = _sha256_file(part)
                part.replace(dest)
                return digest
            last_error = ModelError(f"size mismatch after download ({part.stat().st_size} != {size})")
            part.unlink(missing_ok=True)
        raise ModelError(f"Failed to download {repo}/{filename}: {last_error}")

    def ensure(self, spec: ModelSpec, progress: ProgressFn | None = None, verify: bool = False) -> tuple[Path, Path]:
        """Return local ``(weights, config)`` paths, downloading and verifying as needed."""
        if not verify and self.is_cached(spec):
            return self.local_path(spec.repo, spec.weights), self.local_path(spec.repo, spec.config)
        if self.offline:
            if self.is_cached(spec):
                self._verify_offline(spec)
                return self.local_path(spec.repo, spec.weights), self.local_path(spec.repo, spec.config)
            raise ModelError(f"Model '{spec.key}' is not in {self.root} and offline mode is on.")

        remote = self._remote_info(spec.repo, list(spec.files))
        for filename in spec.files:
            info, path = remote[filename], self.local_path(spec.repo, filename)
            digest = None
            if path.is_file() and path.stat().st_size == info["size"]:
                digest = _sha256_file(path)
                if not self._matches(path, digest, info):
                    path.unlink()  # corrupt or outdated: fetch again
                    digest = None
            if digest is None:
                digest = self._download(spec.repo, filename, path, info["size"], progress)
                if not self._matches(path, digest, info):
                    path.unlink(missing_ok=True)
                    raise ModelError(f"Checksum mismatch for {spec.repo}/{filename}; the download was discarded.")
            self._record(self._key(spec.repo, filename), info["size"], digest)
        return self.local_path(spec.repo, spec.weights), self.local_path(spec.repo, spec.config)

    @staticmethod
    def _matches(path: Path, sha256: str, info: dict) -> bool:
        if info["sha256"]:  # LFS file: the Hub publishes its SHA-256
            return sha256 == info["sha256"]
        return _git_blob_sha1(path) == info["blob_id"]  # small git file: compare the blob id

    def _verify_offline(self, spec: ModelSpec) -> None:
        manifest = self._read_manifest()
        for filename in spec.files:
            path = self.local_path(spec.repo, filename)
            if _sha256_file(path) != manifest[self._key(spec.repo, filename)]["sha256"]:
                raise ModelError(f"{path} does not match its recorded SHA-256; delete it to re-download.")
