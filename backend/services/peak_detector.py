"""
services/peak_detector.py
Detects emotionally "high-impact" segments by combining:
  1. Librosa audio loudness analysis  →  candidate windows
  2. Gemini 1.5 Flash sentiment ranking  →  top N clips
"""
import json
from pathlib import Path
from typing import List, Dict

import numpy as np
import librosa
import google.generativeai as genai

from backend.config import settings
from backend.utils.logger import get_logger

logger = get_logger(__name__)


# ─── 1. Audio loudness analysis ────────────────────────────────────────────────

def compute_loudness_curve(audio_path: Path) -> tuple[np.ndarray, float]:
    """
    Load audio and compute RMS loudness in short frames.
    Returns (rms_array, hop_duration_seconds).
    """
    logger.info("Computing loudness curve …")
    y, sr = librosa.load(str(audio_path), mono=True)
    frame_length = 2048
    hop_length = 512
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    hop_duration = hop_length / sr
    return rms, hop_duration


def find_loud_windows(
    rms: np.ndarray,
    hop_duration: float,
    min_dur: int,
    max_dur: int,
    threshold_ratio: float,
) -> List[Dict]:
    """
    Slide a window over the loudness curve to find segments that
    consistently exceed `threshold_ratio` of the peak loudness.

    Returns list of {start, end, loudness_score}.
    """
    peak = float(rms.max())
    threshold = peak * threshold_ratio

    window_frames_min = int(min_dur / hop_duration)
    window_frames_max = int(max_dur / hop_duration)
    step = window_frames_min // 2  # 50 % overlap

    candidates = []
    n = len(rms)

    for start_f in range(0, n - window_frames_min, step):
        for w in [window_frames_min, window_frames_max]:
            end_f = min(start_f + w, n)
            window_rms = rms[start_f:end_f]
            loud_frac = float(np.mean(window_rms > threshold))
            if loud_frac >= 0.5:  # at least half the window is "loud"
                score = float(np.mean(window_rms)) / peak
                candidates.append(
                    {
                        "start": round(start_f * hop_duration, 2),
                        "end": round(end_f * hop_duration, 2),
                        "loudness_score": round(score, 4),
                    }
                )
        # avoid combinatorial explosion
        if len(candidates) > 200:
            break

    # de-duplicate overlapping windows (keep highest score)
    candidates.sort(key=lambda x: x["loudness_score"], reverse=True)
    selected, used_ranges = [], []
    for c in candidates:
        if not any(abs(c["start"] - u["start"]) < min_dur for u in used_ranges):
            selected.append(c)
            used_ranges.append(c)
        if len(selected) >= settings.max_clips * 3:
            break

    logger.info(f"Found {len(selected)} loud-window candidates")
    return selected


# ─── 2. Gemini sentiment ranking ───────────────────────────────────────────────

def rank_with_gemini(
    candidates: List[Dict],
    transcript: str,
    max_clips: int,
) -> List[Dict]:
    """
    Ask Gemini 1.5 Flash to pick the best segments from the candidate list
    based on emotional impact and insight density.

    Returns top N candidates with a `gemini_score` field added.
    """
    if not settings.gemini_api_key:
        logger.warning("No GEMINI_API_KEY — skipping Gemini ranking, using loudness only.")
        return candidates[:max_clips]

    genai.configure(api_key=settings.gemini_api_key)
    model = genai.GenerativeModel("gemini-1.5-flash")

    candidate_summary = "\n".join(
        f"[{i}] {c['start']}s – {c['end']}s  (loudness={c['loudness_score']:.3f})"
        for i, c in enumerate(candidates)
    )

    prompt = f"""
You are an expert video editor for viral social media content.

Below is the full transcript of a long-form educational video, followed by a list
of candidate time-windows that were detected as acoustically loud/energetic.

Your task: Identify the top {max_clips} segments that would make the BEST short-form
viral clips (TikTok / Instagram Reels). Prioritise:
  - Surprising or counter-intuitive insights
  - Strong emotional peaks (excitement, humour, empathy, urgency)
  - Clear standalone value — the viewer can understand the clip without watching the full video
  - A strong "hook" moment in the first 3 seconds

TRANSCRIPT:
\"\"\"
{transcript[:6000]}
\"\"\"

CANDIDATE WINDOWS:
{candidate_summary}

Respond ONLY with a JSON array of the top {max_clips} candidate indices (0-based),
ordered from best to worst. Example: [3, 0, 7, 1, 5]
Do NOT include any explanation or markdown.
"""

    try:
        response = model.generate_content(prompt)
        raw = response.text.strip()
        indices = json.loads(raw)
        ranked = [candidates[i] for i in indices if i < len(candidates)]
        # Attach rank score
        for rank, seg in enumerate(ranked):
            seg["gemini_score"] = max_clips - rank
        logger.info(f"Gemini selected indices: {indices}")
        return ranked
    except Exception as exc:
        logger.error(f"Gemini ranking failed: {exc} — falling back to loudness")
        return candidates[:max_clips]


# ─── Public entry point ────────────────────────────────────────────────────────

def detect_peaks(audio_path: Path, transcript: str) -> List[Dict]:
    """
    Full pipeline: loudness analysis → Gemini ranking → top clips.
    Returns list of {start, end, loudness_score, gemini_score}.
    """
    rms, hop_dur = compute_loudness_curve(audio_path)
    candidates = find_loud_windows(
        rms,
        hop_dur,
        min_dur=settings.min_clip_duration,
        max_dur=settings.max_clip_duration,
        threshold_ratio=settings.loudness_threshold,
    )
    if not candidates:
        logger.warning("No loud candidates found — using full-video fallback")
        total = len(rms) * hop_dur
        candidates = [{"start": 0, "end": min(total, settings.max_clip_duration),
                       "loudness_score": 1.0}]

    return rank_with_gemini(candidates, transcript, settings.max_clips)