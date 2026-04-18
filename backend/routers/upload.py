"""
routers/upload.py — Handle video file uploads
"""
from pathlib import Path

from fastapi import APIRouter, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import aiofiles

from backend.config import settings
from backend.utils.file_utils import generate_job_id, safe_filename, get_video_path
from backend.utils.logger import get_logger

router = APIRouter(prefix="/api/upload", tags=["Upload"])
logger = get_logger(__name__)

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
MAX_FILE_SIZE_MB = 2048  # 2 GB


@router.post("/")
async def upload_video(file: UploadFile = File(...)):
    """
    Upload a long-form video file.
    Returns a job_id that can be used to trigger processing.
    """
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {ALLOWED_EXTENSIONS}",
        )

    job_id = generate_job_id()
    safe_name = safe_filename(file.filename)
    dest = get_video_path(settings.upload_dir, job_id, safe_name)

    logger.info(f"[{job_id}] Receiving upload: {file.filename}")

    try:
        async with aiofiles.open(dest, "wb") as out:
            while chunk := await file.read(1024 * 1024):  # 1 MB chunks
                await out.write(chunk)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Upload failed: {exc}")

    size_mb = dest.stat().st_size / (1024 ** 2)
    logger.info(f"[{job_id}] Upload complete: {size_mb:.1f} MB → {dest}")

    return JSONResponse(
        {
            "job_id": job_id,
            "filename": safe_name,
            "size_mb": round(size_mb, 2),
            "message": "Upload successful. Use job_id to start processing.",
        }
    )