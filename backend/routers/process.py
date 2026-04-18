"""
routers/process.py — Trigger and poll the AI processing pipeline
"""
import json
import asyncio
from pathlib import Path

from fastapi import APIRouter, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from backend.config import settings
from backend.utils.file_utils import get_output_dir
from backend.utils.logger import get_logger

router = APIRouter(prefix="/api/process", tags=["Process"])
logger = get_logger(__name__)

# In-memory job state (use Redis/DB in production)
_jobs: dict[str, dict] = {}


class ProcessRequest(BaseModel):
    job_id: str


def _find_video(job_id: str) -> Path | None:
    job_dir = Path(settings.upload_dir) / job_id
    if not job_dir.exists():
        return None
    for f in job_dir.iterdir():
        if f.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}:
            return f
    return None


async def _run_pipeline(job_id: str):
    """
    Full async pipeline:
      transcribe → detect peaks → export clips
    Runs in a background thread to avoid blocking the event loop.
    """
    import concurrent.futures

    loop = asyncio.get_event_loop()
    with concurrent.futures.ThreadPoolExecutor() as pool:
        await loop.run_in_executor(pool, _pipeline_sync, job_id)


def _pipeline_sync(job_id: str):
    """Synchronous pipeline — called inside a thread pool."""
    from backend.services.transcriber import extract_audio, transcribe
    from backend.services.peak_detector import detect_peaks
    from backend.services.clip_exporter import export_all_clips

    _jobs[job_id]["status"] = "running"
    _jobs[job_id]["step"] = "transcribing"

    try:
        video_path = _find_video(job_id)
        if not video_path:
            raise FileNotFoundError(f"No video found for job {job_id}")

        output_dir = get_output_dir(settings.output_dir, job_id)
        audio_path = output_dir / "audio.wav"

        # 1. Extract audio & transcribe
        extract_audio(video_path, audio_path)
        transcript_data = transcribe(audio_path)
        _jobs[job_id]["step"] = "detecting_peaks"

        # 2. Detect emotional peaks
        segments = detect_peaks(audio_path, transcript_data["text"])
        _jobs[job_id]["step"] = "exporting_clips"
        _jobs[job_id]["segments_found"] = len(segments)

        # 3. Export clips
        exported = export_all_clips(
            video_path, output_dir, segments, transcript_data["words"], transcript_data["text"]
        )

        # 4. Save metadata
        meta = {
            "job_id": job_id,
            "transcript": transcript_data["text"],
            "segments": segments,
            "clips": [p.name for p in exported],
        }
        (output_dir / "meta.json").write_text(json.dumps(meta, indent=2))

        _jobs[job_id]["status"] = "done"
        _jobs[job_id]["step"] = "complete"
        _jobs[job_id]["clips"] = [p.name for p in exported]
        logger.info(f"[{job_id}] Pipeline complete. {len(exported)} clips exported.")

    except Exception as exc:
        logger.error(f"[{job_id}] Pipeline error: {exc}")
        _jobs[job_id]["status"] = "error"
        _jobs[job_id]["error"] = str(exc)


@router.post("/start")
async def start_processing(req: ProcessRequest, background_tasks: BackgroundTasks):
    """Start the AI pipeline for a previously uploaded video."""
    job_id = req.job_id

    if not _find_video(job_id):
        raise HTTPException(status_code=404, detail=f"No uploaded video for job_id={job_id}")

    if job_id in _jobs and _jobs[job_id]["status"] == "running":
        return JSONResponse({"message": "Already running", "job_id": job_id})

    _jobs[job_id] = {"status": "queued", "step": "starting", "job_id": job_id}
    background_tasks.add_task(_run_pipeline, job_id)

    return JSONResponse({"message": "Processing started", "job_id": job_id})


@router.get("/status/{job_id}")
async def get_status(job_id: str):
    """Poll the status of a processing job."""
    if job_id not in _jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return JSONResponse(_jobs[job_id])