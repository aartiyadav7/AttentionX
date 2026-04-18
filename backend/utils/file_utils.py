"""
utils/file_utils.py — Helpers for file I/O and path management
"""
import uuid
from pathlib import Path


def generate_job_id() -> str:
    """Generate a unique job ID for each upload."""
    return uuid.uuid4().hex[:12]


def safe_filename(original: str) -> str:
    """Sanitise uploaded filename."""
    stem = Path(original).stem
    ext = Path(original).suffix.lower()
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)
    return f"{safe}{ext}"


def get_video_path(upload_dir: str, job_id: str, filename: str) -> Path:
    job_dir = Path(upload_dir) / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    return job_dir / filename


def get_output_dir(output_dir: str, job_id: str) -> Path:
    out = Path(output_dir) / job_id
    out.mkdir(parents=True, exist_ok=True)
    return out