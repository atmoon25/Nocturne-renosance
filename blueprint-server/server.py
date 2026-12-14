#!/usr/bin/env python3
"""
Nocturne Resonance — Companion Blueprint Server (FastAPI)
---------------------------------------------------------
Exposes a CORS-enabled HTTP API that lets the Nocturne Resonance web app
(running on GitHub Pages / iPhone Safari / Desktop) paste a YouTube URL or
upload an audio track to extract a studio-grade Teacher Blueprint + stems.

Run locally:
    uvicorn server:app --host 0.0.0.0 --port 8787
Or use ./start.sh --tunnel for an automatic HTTPS URL for your iPhone!
"""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from blueprint_engine import (
    build_blueprint_from_file,
    build_blueprint_from_youtube,
    detect_capabilities,
    is_valid_youtube_url,
)

MAX_RETAINED_JOBS = 12
ALLOWED_STEMS = {"instrumental", "vocals", "original"}

app = FastAPI(title="Nocturne Resonance Blueprint Server", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_jobs_lock = threading.Lock()
_jobs: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()


class YouTubeBlueprintRequest(BaseModel):
    url: str = Field(..., min_length=8, max_length=500)
    startSec: float = Field(0.0, ge=0.0, le=3600.0)
    durationSec: float = Field(45.0, ge=10.0, le=180.0)
    separateVocals: bool = True
    transcribeLyrics: bool = True
    userBridgeMidi: float = Field(64.0, ge=48.0, le=78.0)


def _cleanup_old_jobs() -> None:
    while len(_jobs) > MAX_RETAINED_JOBS:
        _, old = _jobs.popitem(last=False)
        work_dir = old.get("workDir")
        if work_dir and Path(work_dir).exists():
            shutil.rmtree(work_dir, ignore_errors=True)


def _create_job() -> Dict[str, Any]:
    job_id = uuid.uuid4().hex[:16]
    work_dir = Path(tempfile.mkdtemp(prefix=f"nocturne_job_{job_id}_"))
    job = {
        "jobId": job_id,
        "status": "queued",
        "stage": "queued",
        "progress": 2,
        "message": "Queued...",
        "createdAt": time.time(),
        "workDir": str(work_dir),
        "blueprint": None,
        "stems": {},
        "error": None,
    }
    with _jobs_lock:
        _jobs[job_id] = job
        _cleanup_old_jobs()
    return job


def _update_job(job_id: str, **kwargs: Any) -> None:
    with _jobs_lock:
        if job_id in _jobs:
            _jobs[job_id].update(kwargs)


def _serialize_job(job: Dict[str, Any]) -> Dict[str, Any]:
    stems_map: Dict[str, str] = {}
    for name, path_str in (job.get("stems") or {}).items():
        if name in ALLOWED_STEMS and path_str and Path(path_str).exists():
            stems_map[name] = f"/api/jobs/{job['jobId']}/audio/{name}"
    return {
        "jobId": job["jobId"],
        "status": job["status"],
        "stage": job["stage"],
        "progress": job["progress"],
        "message": job["message"],
        "blueprint": job["blueprint"],
        "audioUrls": stems_map,
        "error": job["error"],
    }


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "service": "nocturne-blueprint-server",
        "version": "1.0.0",
        "capabilities": detect_capabilities(),
    }


@app.post("/api/blueprint/youtube")
def create_youtube_blueprint(req: YouTubeBlueprintRequest) -> Dict[str, Any]:
    url = req.url.strip()
    if not is_valid_youtube_url(url):
        raise HTTPException(status_code=400, detail="Invalid YouTube URL. Paste a youtube.com, youtu.be, or music.youtube.com link.")

    caps = detect_capabilities()
    if not caps["yt_dlp"]:
        raise HTTPException(status_code=503, detail="yt-dlp is not installed on this Blueprint Server. Run: pip install yt-dlp")

    job = _create_job()
    job_id = job["jobId"]
    work_dir = Path(job["workDir"])

    def worker() -> None:
        def on_prog(stage: str, pct: int, msg: str) -> None:
            _update_job(job_id, status="running", stage=stage, progress=pct, message=msg)

        try:
            res = build_blueprint_from_youtube(
                url=url,
                work_dir=work_dir,
                start_sec=req.startSec,
                duration_sec=req.durationSec,
                separate_vocals=req.separateVocals,
                transcribe_lyrics=req.transcribeLyrics,
                user_bridge_midi=req.userBridgeMidi,
                progress_cb=on_prog,
            )
            stem_paths = {k: str(v) for k, v in (res.get("stems") or {}).items() if v is not None}
            _update_job(
                job_id,
                status="done",
                stage="done",
                progress=100,
                message="Teacher Blueprint ready!",
                blueprint=res["blueprint"],
                stems=stem_paths,
            )
        except Exception as exc:
            _update_job(
                job_id,
                status="error",
                stage="error",
                progress=0,
                message=str(exc),
                error=str(exc),
            )

    threading.Thread(target=worker, daemon=True).start()
    return {"jobId": job_id, "status": "queued"}


@app.post("/api/blueprint/file")
async def create_file_blueprint(
    file: UploadFile = File(...),
    startSec: float = Form(0.0),
    durationSec: float = Form(60.0),
    separateVocals: bool = Form(True),
    transcribeLyrics: bool = Form(True),
    userBridgeMidi: float = Form(64.0),
) -> Dict[str, Any]:
    job = _create_job()
    job_id = job["jobId"]
    work_dir = Path(job["workDir"])
    safe_name = Path(file.filename or "upload.wav").name
    src_path = work_dir / f"upload_{safe_name}"
    content = await file.read()
    if len(content) > 60 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Audio file exceeds 60 MB limit.")
    src_path.write_bytes(content)

    def worker() -> None:
        def on_prog(stage: str, pct: int, msg: str) -> None:
            _update_job(job_id, status="running", stage=stage, progress=pct, message=msg)

        try:
            res = build_blueprint_from_file(
                src_path=src_path,
                work_dir=work_dir,
                title=Path(safe_name).stem,
                start_sec=max(0.0, float(startSec)),
                duration_sec=max(10.0, min(180.0, float(durationSec))),
                separate_vocals=separateVocals,
                transcribe_lyrics=transcribeLyrics,
                user_bridge_midi=max(48.0, min(78.0, float(userBridgeMidi))),
                progress_cb=on_prog,
            )
            stem_paths = {k: str(v) for k, v in (res.get("stems") or {}).items() if v is not None}
            _update_job(
                job_id,
                status="done",
                stage="done",
                progress=100,
                message="Teacher Blueprint ready!",
                blueprint=res["blueprint"],
                stems=stem_paths,
            )
        except Exception as exc:
            _update_job(
                job_id,
                status="error",
                stage="error",
                progress=0,
                message=str(exc),
                error=str(exc),
            )

    threading.Thread(target=worker, daemon=True).start()
    return {"jobId": job_id, "status": "queued"}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> Dict[str, Any]:
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Blueprint job not found or expired.")
        return _serialize_job(job)


@app.get("/api/jobs/{job_id}/audio/{stem}")
def get_job_audio(job_id: str, stem: str) -> FileResponse:
    if stem not in ALLOWED_STEMS:
        raise HTTPException(status_code=400, detail="Invalid stem name.")
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")
        path_str = (job.get("stems") or {}).get(stem)
    if not path_str or not Path(path_str).exists():
        raise HTTPException(status_code=404, detail=f"Stem '{stem}' is not available for this job.")
    p = Path(path_str)
    media = "audio/mpeg" if p.suffix.lower() == ".mp3" else "audio/wav"
    return FileResponse(str(p), media_type=media, filename=f"{stem}{p.suffix}")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8787"))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
