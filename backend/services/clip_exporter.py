"""
services/clip_exporter.py
Orchestrates the full export pipeline for one segment:
  1. Cut the segment from the source video
  2. Smart-crop to 9:16 vertical using pre-computed crop params
  3. Overlay karaoke captions + hook headline
  4. Resize to target resolution and export
"""
from pathlib import Path
from typing import List, Dict

from moviepy.editor import (
    VideoFileClip,
    CompositeVideoClip,
    clips_array,
)

from backend.services.face_tracker import get_crop_params
from backend.services.caption_generator import (
    build_caption_clips,
    build_hook_clip,
    generate_hook,
)
from backend.config import settings
from backend.utils.logger import get_logger

logger = get_logger(__name__)


def export_clip(
    source_video: Path,
    output_path: Path,
    segment: Dict,
    words: List[Dict],
    transcript_text: str,
) -> Path:
    """
    Full export for a single clip segment.

    Args:
        source_video:    Path to original uploaded video
        output_path:     Destination .mp4 path
        segment:         {start, end, ...} in seconds
        words:           Whisper word-level timestamps
        transcript_text: Full transcript string for hook generation

    Returns: output_path on success
    """
    seg_start = float(segment["start"])
    seg_end = float(segment["end"])
    duration = seg_end - seg_start

    logger.info(f"Exporting clip {seg_start:.1f}s – {seg_end:.1f}s → {output_path.name}")

    # ── Step 1: Load & cut ──────────────────────────────────────────────────
    source_clip = VideoFileClip(str(source_video))
    raw_clip = source_clip.subclip(seg_start, min(seg_end, source_clip.duration))

    # ── Step 2: Smart crop to 9:16 ──────────────────────────────────────────
    crop_p = get_crop_params(
        source_video,
        target_w=settings.clip_target_width,
        target_h=settings.clip_target_height,
    )

    cropped = raw_clip.crop(
        x1=crop_p["x"],
        y1=crop_p["y"],
        x2=crop_p["x"] + crop_p["w"],
        y2=crop_p["y"] + crop_p["h"],
    ).resize((settings.clip_target_width, settings.clip_target_height))

    out_w, out_h = settings.clip_target_width, settings.clip_target_height

    # ── Step 3: Captions ────────────────────────────────────────────────────
    # Extract transcript slice for hook generation
    seg_words = [w for w in words if w["start"] >= seg_start and w["end"] <= seg_end]
    seg_text = " ".join(w["word"] for w in seg_words) or transcript_text[:300]

    hook_text = generate_hook(seg_text)
    hook_clip = build_hook_clip(hook_text, out_w, out_h)
    word_clips = build_caption_clips(words, seg_start, seg_end, out_w, out_h)

    overlay_clips = [c for c in ([hook_clip] + word_clips) if c is not None]

    if overlay_clips:
        final = CompositeVideoClip([cropped] + overlay_clips)
    else:
        final = cropped

    # ── Step 4: Export ──────────────────────────────────────────────────────
    final.write_videofile(
        str(output_path),
        fps=30,
        codec="libx264",
        audio_codec="aac",
        preset="fast",
        logger=None,
    )

    # Cleanup
    source_clip.close()
    raw_clip.close()
    cropped.close()
    final.close()

    logger.info(f"Clip exported: {output_path}")
    return output_path


def export_all_clips(
    source_video: Path,
    output_dir: Path,
    segments: List[Dict],
    words: List[Dict],
    transcript_text: str,
) -> List[Path]:
    """
    Export all selected segments.
    Returns list of output file paths.
    """
    exported = []
    for i, seg in enumerate(segments, start=1):
        out_file = output_dir / f"clip_{i:02d}.mp4"
        try:
            path = export_clip(source_video, out_file, seg, words, transcript_text)
            exported.append(path)
        except Exception as exc:
            logger.error(f"Failed to export clip {i}: {exc}")
    return exported