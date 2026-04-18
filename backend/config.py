"""
config.py — Centralised settings loaded from .env
"""
from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    # API keys
    gemini_api_key: str = ""
    openai_api_key: str = ""

    # Storage
    upload_dir: str = "uploads"
    output_dir: str = "outputs"

    # Processing
    max_clips: int = 5
    min_clip_duration: int = 30       # seconds
    max_clip_duration: int = 90       # seconds
    clip_target_width: int = 1080
    clip_target_height: int = 1920
    loudness_threshold: float = 0.75  # 0.0 – 1.0

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()

# Ensure storage directories exist
Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
Path(settings.output_dir).mkdir(parents=True, exist_ok=True)