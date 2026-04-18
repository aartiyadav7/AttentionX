"""
scripts/run_pipeline.py
CLI tool to run the full AttentionX pipeline on a local video file.

Usage:
    python -m scripts.run_pipeline path/to/video.mp4 [--clips 3]
"""
import argparse
import json
import sys
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import settings
from backend.utils.logger import get_logger
from backend.utils.file_utils import generate_job_id, get_output_dir
from backend.services.transcriber import extract_audio, transcribe
from backend.services.peak_detector import detect_peaks
from backend.services.clip_exporter import export_all_clips

logger = get_logger("cli-pipeline")


def run(video_path: Path, max_clips: int):
    if not video_path.exists():
        logger.error(f"File not found: {video_path}")
        sys.exit(1)

    job_id = generate_job_id()
    output_dir = get_output_dir(settings.output_dir, job_id)
    audio_path = output_dir / "audio.wav"

    logger.info(f"Job ID: {job_id}")
    logger.info(f"Source: {video_path}")
    logger.info(f"Output: {output_dir}")

    # ── 1. Transcribe ──────────────────────────────────────────────────────────
    logger.info("Step 1/3 — Transcribing with Whisper …")
    extract_audio(video_path, audio_path)
    transcript_data = transcribe(audio_path)

    # ── 2. Detect peaks ───────────────────────────────────────────────────────
    logger.info("Step 2/3 — Detecting emotional peaks …")
    settings.max_clips = max_clips
    segments = detect_peaks(audio_path, transcript_data["text"])
    logger.info(f"  → {len(segments)} segments selected")

    # ── 3. Export clips ───────────────────────────────────────────────────────
    logger.info("Step 3/3 — Exporting vertical clips …")
    exported = export_all_clips(
        video_path,
        output_dir,
        segments,
        transcript_data["words"],
        transcript_data["text"],
    )

    # ── Summary ───────────────────────────────────────────────────────────────
    meta = {
        "job_id": job_id,
        "source": str(video_path),
        "clips": [str(p) for p in exported],
        "segments": segments,
    }
    meta_file = output_dir / "meta.json"
    meta_file.write_text(json.dumps(meta, indent=2))

    logger.info("=" * 50)
    logger.info(f"Done! {len(exported)} clip(s) saved to: {output_dir}")
    for p in exported:
        logger.info(f"  ✓ {p.name}")
    logger.info(f"Metadata: {meta_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="AttentionX CLI — Generate viral short clips from a long video"
    )
    parser.add_argument("video", type=Path, help="Path to the input video file")
    parser.add_argument(
        "--clips", type=int, default=settings.max_clips,
        help=f"Max clips to generate (default: {settings.max_clips})"
    )
    args = parser.parse_args()
    run(args.video, args.clips)
