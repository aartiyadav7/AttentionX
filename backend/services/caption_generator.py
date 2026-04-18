"""
services/caption_generator.py
Generates:
  1. Karaoke-style word-level caption clips (MoviePy TextClip overlay)
  2. A catchy "hook" headline for the first 2 seconds (via Gemini)
"""
from typing import List, Dict
import textwrap

import google.generativeai as genai
from moviepy.editor import TextClip, CompositeVideoClip, VideoClip

from backend.config import settings
from backend.utils.logger import get_logger

logger = get_logger(__name__)


# ─── Hook headline (Gemini) ─────────────────────────────────────────────────────

def generate_hook(segment_text: str) -> str:
    """
    Ask Gemini to write a short, scroll-stopping headline for the clip.
    Falls back to the first sentence of the transcript on API error.
    """
    if not settings.gemini_api_key:
        return segment_text[:60] + "…"

    genai.configure(api_key=settings.gemini_api_key)
    model = genai.GenerativeModel("gemini-1.5-flash")

    prompt = f"""
Write ONE punchy, scroll-stopping title/hook for this video clip.
Rules:
  - MAX 8 words
  - Use power words, numbers, or a provocative question
  - NO hashtags, NO emojis, ALL CAPS

CLIP TRANSCRIPT:
\"\"\"{segment_text[:500]}\"\"\"

Reply with ONLY the hook text, nothing else.
"""
    try:
        resp = model.generate_content(prompt)
        hook = resp.text.strip().upper()
        logger.info(f"Generated hook: {hook}")
        return hook
    except Exception as exc:
        logger.error(f"Hook generation failed: {exc}")
        return segment_text[:60].upper() + "…"


# ─── Karaoke word captions ──────────────────────────────────────────────────────

def _words_in_segment(words: List[Dict], start: float, end: float) -> List[Dict]:
    """Filter word list to only those within [start, end]."""
    return [w for w in words if w["start"] >= start and w["end"] <= end]


def build_caption_clips(
    words: List[Dict],
    seg_start: float,
    seg_end: float,
    video_w: int,
    video_h: int,
) -> List[TextClip]:
    """
    Build karaoke-style TextClip objects for each word in the segment.
    Words are grouped into lines of ~5 words and displayed timed to speech.
    """
    segment_words = _words_in_segment(words, seg_start, seg_end)
    if not segment_words:
        return []

    caption_clips = []
    WORDS_PER_GROUP = 5
    font_size = max(40, video_w // 20)

    for i in range(0, len(segment_words), WORDS_PER_GROUP):
        group = segment_words[i : i + WORDS_PER_GROUP]
        text = " ".join(w["word"] for w in group)
        t_start = group[0]["start"] - seg_start
        t_end = group[-1]["end"] - seg_start
        duration = max(t_end - t_start, 0.3)

        try:
            clip = (
                TextClip(
                    text,
                    fontsize=font_size,
                    color="white",
                    stroke_color="black",
                    stroke_width=3,
                    font="Arial-Bold",
                    method="caption",
                    size=(int(video_w * 0.85), None),
                    align="center",
                )
                .set_start(t_start)
                .set_duration(duration)
                .set_position(("center", int(video_h * 0.75)))
            )
            caption_clips.append(clip)
        except Exception as exc:
            logger.warning(f"TextClip creation failed for '{text}': {exc}")

    return caption_clips


def build_hook_clip(hook_text: str, video_w: int, video_h: int) -> TextClip | None:
    """
    A bold hook headline shown in the first 2 seconds of the clip.
    """
    try:
        clip = (
            TextClip(
                hook_text,
                fontsize=max(50, video_w // 14),
                color="yellow",
                stroke_color="black",
                stroke_width=4,
                font="Arial-Bold",
                method="caption",
                size=(int(video_w * 0.9), None),
                align="center",
            )
            .set_start(0)
            .set_duration(2.5)
            .set_position(("center", int(video_h * 0.08)))
        )
        return clip
    except Exception as exc:
        logger.warning(f"Hook clip creation failed: {exc}")
        return None