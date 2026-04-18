"""
routers/clips.py — List and serve generated clips
"""
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, JSONResponse

from backend.config import settings
from backend.utils.logger import get_logger

router = APIRouter(prefix="/api/clips", tags=["Clips"])
logger = get_logger(__name__)


@router.get("/{job_id}")
async def list_clips(job_id: str):
    """Return metadata and list of clip filenames for a completed job."""
    meta_path = Path(settings.output_dir) / job_id / "meta.json"
    if not meta_path.exists():
        raise HTTPException(status_code=404, detail="No clips found for this job.")
    meta = json.loads(meta_path.read_text())
    return JSONResponse(meta)


@router.get("/{job_id}/{clip_name}")
async def download_clip(job_id: str, clip_name: str):
    """Stream a specific clip file for download or playback."""
    clip_path = Path(settings.output_dir) / job_id / clip_name
    if not clip_path.exists() or clip_path.suffix != ".mp4":
        raise HTTPException(status_code=404, detail="Clip not found.")
    return FileResponse(
        str(clip_path),
        media_type="video/mp4",
        filename=clip_name,
    )