"""
services/transcriber.py
Transcribes video audio using OpenAI Whisper with word-level timestamps.
"""
from pathlib import Path
from openai import OpenAI

from backend.config import settings
from backend.utils.logger import get_logger

logger = get_logger(__name__)


def extract_audio(video_path: Path, audio_path: Path) -> Path:
    """
    Extract audio track from a video file using moviepy.
    Returns the path to the extracted .wav file.
    """
    from moviepy.editor import VideoFileClip

    logger.info(f"Extracting audio from {video_path.name} …")
    clip = VideoFileClip(str(video_path))
    clip.audio.write_audiofile(str(audio_path), logger=None)
    clip.close()
    logger.info(f"Audio saved to {audio_path}")
    return audio_path


def transcribe(audio_path: Path) -> dict:
    """
    Run OpenAI Whisper on the audio file.

    Returns a dict with:
      - text (str): full transcript
      - segments (list[dict]): each segment has start, end, text
      - words (list[dict]): word-level start/end (if available)
    """
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is not set in .env")

    client = OpenAI(api_key=settings.openai_api_key)

    logger.info(f"Transcribing {audio_path.name} with Whisper …")

    with open(audio_path, "rb") as f:
        response = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
            response_format="verbose_json",
            timestamp_granularities=["segment", "word"],
        )

    # The verbose_json response contains .text, .segments, .words
    result = {
        "text": response.text,
        "segments": [
            {
                "id": seg.id,
                "start": seg.start,
                "end": seg.end,
                "text": seg.text.strip(),
            }
            for seg in response.segments
        ],
        "words": [
            {
                "word": w.word,
                "start": w.start,
                "end": w.end,
            }
            for w in (response.words or [])
        ],
    }

    logger.info(
        f"Transcription complete: {len(result['segments'])} segments, "
        f"{len(result['words'])} words"
    )
    return result