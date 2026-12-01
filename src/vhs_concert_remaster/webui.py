"""Local web UI: upload, five-stage remaster with progress, interactive mixer, A/B and ZIP export."""

from __future__ import annotations

import copy
import io
import json
import queue
import re
import shutil
import threading
import time
import traceback
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse

from . import __version__, audio_io, hardware
from .presets import PRESETS, RemasterConfig, get_preset

STATIC = Path(__file__).parent / "static"
ALLOWED = audio_io.AUDIO_SUFFIXES | audio_io.VIDEO_SUFFIXES
JOB_ID = re.compile(r"^[0-9a-f]{12}$")
STEM_NAME = re.compile(r"^[a-z_]{1,32}$")


@dataclass
class Job:
    id: str
    dir: Path
    source: Path
    name: str
    filename: str  # as uploaded
    config: RemasterConfig
    status: str = "queued"  # queued | running | rendering | done | error
    progress: float = 0.0
    message: str = "Waiting for the GPU"
    error: str | None = None
    report: dict = field(default_factory=dict)
    renders: int = 0  # bumped on every finished render so the browser reloads the master
    prepared: bool = False
    created: float = field(default_factory=time.time)

    def public(self) -> dict:
        work = self.dir / "work"
        stems = {}
        for key, stem in self.config.stems.items():
            if (work / "dry" / f"{key}.flac").is_file():
                stems[key] = {"label": stem.label, "has_sr": (work / "sr" / f"{key}.flac").is_file()}
        return {
            "id": self.id, "name": self.name, "file": self.filename, "status": self.status,
            "progress": round(self.progress, 4), "message": self.message, "error": self.error,
            "prepared": self.prepared, "renders": self.renders, "stems": stems,
            "config": self.config.to_dict(), "report": {k: v for k, v in self.report.items() if k != "config"},
        }  # fmt: skip


def create_app(models_dir: Path, jobs_dir: Path, device: str = "auto") -> FastAPI:
    from .pipeline import orchestra_remaster as pipeline

    jobs_dir = Path(jobs_dir).resolve()
    jobs_dir.mkdir(parents=True, exist_ok=True)
    hw = hardware.detect(device)
    jobs: dict[str, Job] = {}
    tasks: queue.Queue = queue.Queue()
    app = FastAPI(title="vhs-concert-remaster", version=__version__)

    def worker() -> None:  # one GPU job at a time
        while True:
            job, kind = tasks.get()

            def on_progress(fraction: float, message: str) -> None:
                job.progress, job.message = fraction, message

            try:
                if kind == "full":
                    job.status = "running"
                    state = pipeline.prepare(job.source, job.config, job.dir, models_dir, hw.device, on_progress)
                    state["name"] = job.name
                    state.setdefault("source", {})["file"] = job.filename
                    (job.dir / "work" / "state.json").write_text(json.dumps(state, indent=1), "utf-8")
                    job.prepared = True
                else:
                    job.status = "rendering"
                result = pipeline.remix(job.dir, job.config, job.name, on_progress)
                job.report, job.renders = result.report, job.renders + 1
                job.status, job.progress, job.message = "done", 1.0, "Done"
            except Exception as exc:  # surface the failure in the UI instead of killing the worker
                traceback.print_exc()
                job.status, job.error = ("done" if kind == "render" and job.renders else "error"), str(exc) or type(exc).__name__
            finally:
                tasks.task_done()

    threading.Thread(target=worker, daemon=True, name="remaster-worker").start()

    def get_job(job_id: str) -> Job:
        if not JOB_ID.match(job_id) or job_id not in jobs:
            raise HTTPException(404, "Unknown job")
        return jobs[job_id]

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC / "index.html").read_text("utf-8")

    @app.get("/api/system")
    def system() -> dict:
        return {"version": __version__, "hardware": hw.as_dict(),
                "presets": {name: cfg.to_dict() for name, cfg in PRESETS.items()}}  # fmt: skip

    @app.post("/api/jobs")
    async def create_job(
        file: UploadFile = File(...),
        preset: str = Form("orchestra-piano"),
        vocals: bool = Form(False),
        superres: bool = Form(True),
        sr_steps: int = Form(50),
        denoise: bool = Form(True),
        denoise_db: float = Form(14.0),
        residual_db: float = Form(-24.0),
    ) -> dict:
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in ALLOWED:
            raise HTTPException(400, f"Unsupported file type '{suffix or '?'}'. Upload audio or video (wav, flac, mp3, mp4, mkv, avi, ...).")
        if preset not in PRESETS:
            raise HTTPException(400, "Unknown preset")
        if not (5 <= sr_steps <= 200 and 0 <= denoise_db <= 40 and -120 <= residual_db <= 0):
            raise HTTPException(400, "Parameter out of range")
        job_id = uuid.uuid4().hex[:12]
        job_dir = jobs_dir / job_id
        job_dir.mkdir(parents=True)
        name = pipeline.safe_name(Path(file.filename or "recording"))
        source = job_dir / f"source{suffix}"
        with open(source, "wb") as out:
            shutil.copyfileobj(file.file, out, 1 << 20)
        cfg = get_preset(preset, vocals=vocals)
        cfg.superres, cfg.sr_steps, cfg.denoise = superres, sr_steps, denoise
        cfg.denoise_atten_db, cfg.residual_db = denoise_db, residual_db
        job = Job(job_id, job_dir, source, name, Path(file.filename or source.name).name, cfg)
        jobs[job_id] = job
        tasks.put((job, "full"))
        return job.public()

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str) -> dict:
        return get_job(job_id).public()

    @app.post("/api/jobs/{job_id}/render")
    def render(job_id: str, mixer: dict) -> dict:
        """Re-run stages 4-5 with the mixer settings (stem gain/pan/enhance/mute, width, hall, residual)."""
        job = get_job(job_id)
        if not job.prepared or job.status in ("queued", "running", "rendering"):
            raise HTTPException(409, "The job is still processing")
        cfg = copy.deepcopy(job.config)
        try:
            for key in ("stereo_width", "hall_reverb", "hall_rt60", "hall_er_width", "residual_db"):
                if key in mixer:
                    setattr(cfg, key, float(mixer[key]))
            for key in ("bus_compressor", "limiter"):
                if key in mixer:
                    setattr(cfg, key, bool(mixer[key]))
            for name, values in (mixer.get("stems") or {}).items():
                if name not in cfg.stems:
                    continue
                stem = cfg.stems[name]
                stem.gain_db = float(values.get("gain_db", stem.gain_db))
                stem.pan = float(values.get("pan", stem.pan))
                stem.mute = bool(values.get("mute", stem.mute))
                stem.hall_send = float(values.get("hall_send", stem.hall_send))
                stem.tilt = float(values.get("tilt", stem.tilt))
                if stem.enhance is not None and "enhance" in values:
                    stem.enhance = float(values["enhance"])
        except (TypeError, ValueError) as exc:
            raise HTTPException(400, f"Invalid mixer settings: {exc}") from exc
        ok = (0 <= cfg.stereo_width <= 1 and 0 <= cfg.hall_reverb <= 1 and 0.3 <= cfg.hall_rt60 <= 6
              and 0 <= cfg.hall_er_width <= 1 and -120 <= cfg.residual_db <= 0
              and all(-60 <= s.gain_db <= 24 and -1 <= s.pan <= 1 and 0 <= (s.enhance or 0) <= 1
                      and 0 <= s.hall_send <= 3 and -1 <= s.tilt <= 1 for s in cfg.stems.values()))  # fmt: skip
        if not ok:
            raise HTTPException(400, "Mixer value out of range")
        job.config, job.error = cfg, None
        job.status, job.progress, job.message = "rendering", 0.9, "Rendering master"
        tasks.put((job, "render"))
        return job.public()

    def audio_file(job: Job, kind: str, stem: str | None) -> Path:
        work = job.dir / "work"
        if kind == "original":
            return work / "original.flac"
        if kind == "master":
            return job.dir / f"{job.name}_remaster.flac"
        if kind in ("dry", "sr") and stem and STEM_NAME.match(stem):
            return work / kind / f"{stem}.flac"
        raise HTTPException(404, "Unknown audio")

    @app.get("/api/jobs/{job_id}/audio/{kind}")
    def audio(job_id: str, kind: str, stem: str | None = None) -> FileResponse:
        path = audio_file(get_job(job_id), kind, stem)
        if not path.is_file():
            raise HTTPException(404, "Not available yet")
        return FileResponse(path, media_type="audio/flac", headers={"Cache-Control": "no-store"})

    @app.get("/api/ir")
    def impulse_response(rt60: float = 2.1, er_width: float = 0.8) -> Response:
        """The built-in hall as a 4-channel (true stereo) float WAV for the browser's ConvolverNode."""
        import soundfile as sf

        from .stages.upmix import generate_hall_ir

        if not (0.3 <= rt60 <= 6 and 0 <= er_width <= 1):
            raise HTTPException(400, "Parameter out of range")
        ir = generate_hall_ir(audio_io.TARGET_SR, rt60, er_width)
        buffer = io.BytesIO()
        sf.write(buffer, ir.T, audio_io.TARGET_SR, subtype="FLOAT", format="WAV")
        return Response(buffer.getvalue(), media_type="audio/wav")

    @app.get("/api/jobs/{job_id}/zip")
    def download_zip(job_id: str) -> StreamingResponse:
        job = get_job(job_id)
        files = [job.dir / f"{job.name}_remaster.wav", job.dir / f"{job.name}_remaster.flac", job.dir / "report.json"]
        files += sorted((job.dir / "stems").glob("*.wav"))
        files = [f for f in files if f.is_file()]
        if not job.renders or not files:
            raise HTTPException(409, "Nothing to download yet")

        def stream():
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED, allowZip64=True) as archive:
                for path in files:
                    arcname = path.name if path.parent == job.dir else f"stems/{path.name}"
                    with archive.open(arcname, "w", force_zip64=True) as dest, open(path, "rb") as src:
                        while chunk := src.read(1 << 20):
                            dest.write(chunk)
                            if buffer.tell() > (4 << 20):
                                yield buffer.getvalue()
                                buffer.seek(0)
                                buffer.truncate()
            yield buffer.getvalue()

        headers = {"Content-Disposition": f'attachment; filename="{job.name}_remaster.zip"'}
        return StreamingResponse(stream(), media_type="application/zip", headers=headers)

    @app.exception_handler(Exception)
    async def on_error(_, exc: Exception) -> JSONResponse:
        return JSONResponse({"detail": str(exc) or type(exc).__name__}, status_code=500)

    return app


def serve(host: str, port: int, models_dir: Path, jobs_dir: Path, device: str = "auto", open_browser: bool = True) -> None:
    import uvicorn

    app = create_app(Path(models_dir), Path(jobs_dir), device)
    url = f"http://{host}:{port}"
    print(f"vhs-concert-remaster UI: {url}")
    if open_browser:
        import webbrowser

        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
