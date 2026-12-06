"""HTTP service.

    GET  /health                  liveness + model info
    POST /transcribe              upload a file, wait, get the transcript (short files)
    POST /jobs                    upload a file, get a job id immediately (long files)
    GET  /jobs/{id}               job status and progress
    GET  /jobs/{id}/result        transcript once the job has finished

Run:  uvicorn transcription.api:app --port 8000     (interactive docs at /docs)

Design notes
------------
* Uploads are streamed to disk in 1 MB pieces and the size limit is enforced
  while streaming, so a huge upload is rejected without filling memory and
  without trusting the client's Content-Length header.
* Transcription is CPU-bound, so it runs in a worker thread (the event loop
  stays free for /health and status requests) and a semaphore caps how many
  run at once.
* Long recordings would outlive typical HTTP timeouts (30-120 s at proxies and
  load balancers), so POST /transcribe refuses audio longer than
  `sync_max_duration_s` and points the client to POST /jobs instead.
* The job store is in-process memory: fine for one instance. A multi-instance
  deployment would swap it for a queue (Redis/SQS + workers) and put uploads
  and results in object storage; the endpoints would stay the same.
"""

from __future__ import annotations

import asyncio
import shutil
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel

from . import __version__
from .audio import AudioError, AudioTooLargeError, AudioTooLongError, probe
from .config import Settings, settings
from .engine import get_engine
from .exporters import to_json, to_srt, to_txt, to_vtt
from .models import Transcript
from .pipeline import transcribe_file

UPLOAD_PIECE = 1024 * 1024


class OutputFormat(str, Enum):
    json = "json"
    srt = "srt"
    vtt = "vtt"
    txt = "txt"


MEDIA_TYPES = {
    OutputFormat.srt: "application/x-subrip",
    OutputFormat.vtt: "text/vtt",
    OutputFormat.txt: "text/plain",
}


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #
async def save_upload(upload: UploadFile, cfg: Settings) -> Path:
    """Stream the upload to a temp file, enforcing the size limit as bytes arrive."""
    suffix = Path(upload.filename or "").suffix[:10]
    workdir = Path(tempfile.mkdtemp(prefix="stt_upload_"))
    dest = workdir / f"input{suffix}"
    limit, written = cfg.max_file_mb * 1024 * 1024, 0
    try:
        with dest.open("wb") as fh:
            while piece := await upload.read(UPLOAD_PIECE):
                written += len(piece)
                if written > limit:
                    raise AudioTooLargeError(f"Upload exceeds the {cfg.max_file_mb} MB limit")
                fh.write(piece)
    except BaseException:
        shutil.rmtree(workdir, ignore_errors=True)
        raise
    return dest


def discard(path: Path) -> None:
    shutil.rmtree(path.parent, ignore_errors=True)


def render(t: Transcript, fmt: OutputFormat, include_words: bool) -> Response:
    if fmt is OutputFormat.json:
        return Response(to_json(t, include_words=include_words), media_type="application/json")
    body = {OutputFormat.srt: to_srt, OutputFormat.vtt: to_vtt, OutputFormat.txt: to_txt}[fmt](t)
    return PlainTextResponse(body, media_type=MEDIA_TYPES[fmt])


def settings_for(language: str | None) -> Settings:
    return settings.model_copy(update={"language": language}) if language else settings


# --------------------------------------------------------------------------- #
# Jobs                                                                        #
# --------------------------------------------------------------------------- #
class JobStatus(str, Enum):
    queued = "queued"
    running = "running"
    done = "done"
    failed = "failed"


class Job(BaseModel):
    id: str
    status: JobStatus
    filename: str
    created_at: float
    progress: float = 0.0          # 0..1, by audio time processed
    chunks_done: int = 0
    chunks_total: int | None = None
    error: str | None = None
    finished_at: float | None = None


class JobStore:
    """Thread-safe in-memory job registry with expiry of finished jobs."""

    def __init__(self, ttl_s: int):
        self._jobs: dict[str, Job] = {}
        self._results: dict[str, Transcript] = {}
        self._lock = threading.Lock()
        self._ttl = ttl_s

    def create(self, filename: str) -> Job:
        job = Job(id=uuid.uuid4().hex, status=JobStatus.queued, filename=filename, created_at=time.time())
        with self._lock:
            self._expire()
            self._jobs[job.id] = job
        return job

    def update(self, job_id: str, **changes) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id] = self._jobs[job_id].model_copy(update=changes)

    def finish(self, job_id: str, result: Transcript) -> None:
        with self._lock:
            self._results[job_id] = result
        self.update(job_id, status=JobStatus.done, progress=1.0, finished_at=time.time())

    def get(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise HTTPException(404, f"No job {job_id} (unknown or expired)")
        return job

    def result(self, job_id: str) -> Transcript | None:
        with self._lock:
            return self._results.get(job_id)

    def _expire(self) -> None:
        cutoff = time.time() - self._ttl
        for jid in [j.id for j in self._jobs.values() if j.finished_at and j.finished_at < cutoff]:
            self._jobs.pop(jid, None)
            self._results.pop(jid, None)


# --------------------------------------------------------------------------- #
# App                                                                         #
# --------------------------------------------------------------------------- #
@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.slots = asyncio.Semaphore(settings.max_concurrent_jobs)
    app.state.jobs = JobStore(settings.job_ttl_s)
    app.state.background = set()
    # Load the model at startup so the first request does not pay for it.
    await run_in_threadpool(lambda: get_engine(settings).model)
    yield


app = FastAPI(
    title="Transcription Pipeline",
    version=__version__,
    description="Audio/video in, timestamped transcript out (JSON, SRT, VTT or text).",
    lifespan=lifespan,
)


@app.exception_handler(AudioError)
async def audio_error_handler(_, exc: AudioError):
    return JSONResponse({"error": type(exc).__name__, "detail": str(exc)}, status_code=exc.http_status)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "version": __version__,
        "model": settings.model_size,
        "device": settings.device,
        "compute_type": settings.compute_type,
    }


@app.post(
    "/transcribe",
    responses={200: {"description": "Transcript in the requested format"},
               413: {"description": "File too large, or too long for a synchronous request"},
               415: {"description": "Not decodable audio"}},
)
async def transcribe(
    file: UploadFile = File(..., description="Audio or video file"),
    format: OutputFormat = Query(OutputFormat.json),
    language: str | None = Query(None, description="e.g. 'en'; omit to auto-detect"),
    include_words: bool = Query(True, description="per-word timings in JSON output"),
):
    """Transcribe a short file and return the result in the same request."""
    path = await save_upload(file, settings)
    try:
        info = await run_in_threadpool(probe, path)
        if info.duration_s and info.duration_s > settings.sync_max_duration_s:
            raise AudioTooLongError(
                f"Audio is {info.duration_s / 60:.1f} min; synchronous requests accept up to "
                f"{settings.sync_max_duration_s / 60:.0f} min. Submit it to POST /jobs instead."
            )
        async with app.state.slots:
            t = await run_in_threadpool(transcribe_file, path, settings_for(language))
    finally:
        discard(path)
    return render(t, format, include_words)


@app.post("/jobs", status_code=202, response_model=Job)
async def create_job(
    file: UploadFile = File(...),
    language: str | None = Query(None),
):
    """Queue a file (any length up to the limits) and return a job id immediately."""
    path = await save_upload(file, settings)
    jobs: JobStore = app.state.jobs
    job = jobs.create(file.filename or path.name)

    async def run() -> None:
        try:
            async with app.state.slots:
                jobs.update(job.id, status=JobStatus.running)
                info = await run_in_threadpool(probe, path)
                total_s = info.duration_s or 0

                def on_progress(done: int, total: int, at_s: float) -> None:
                    jobs.update(job.id, chunks_done=done, chunks_total=total,
                                progress=round(min(at_s / total_s, 1.0), 3) if total_s else 0.0)

                t = await run_in_threadpool(
                    transcribe_file, path, settings_for(language), None, on_progress
                )
            jobs.finish(job.id, t)
        except Exception as exc:  # report any failure on the job instead of losing it
            jobs.update(job.id, status=JobStatus.failed, error=str(exc), finished_at=time.time())
        finally:
            discard(path)

    task = asyncio.create_task(run())
    app.state.background.add(task)  # keep a reference so the task is not garbage-collected
    task.add_done_callback(app.state.background.discard)
    return job


@app.get("/jobs/{job_id}", response_model=Job)
async def get_job(job_id: str):
    return app.state.jobs.get(job_id)


@app.get("/jobs/{job_id}/result")
async def get_job_result(
    job_id: str,
    format: OutputFormat = Query(OutputFormat.json),
    include_words: bool = Query(True),
):
    job = app.state.jobs.get(job_id)
    if job.status is not JobStatus.done:
        raise HTTPException(409, f"Job is {job.status.value}" + (f": {job.error}" if job.error else ""))
    return render(app.state.jobs.result(job_id), format, include_words)
