"""
backend/main.py — FastAPI application entry point
"""
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path

from backend.routers import upload, process, clips
from backend.utils.logger import get_logger

logger = get_logger("attentionx")

app = FastAPI(
    title="AttentionX",
    description="Automated Content Repurposing Engine — GenAI powered short-clip generator",
    version="1.0.0",
)

# ── CORS ─────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static files & templates ─────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
app.mount("/static", StaticFiles(directory=BASE_DIR / "frontend" / "static"), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "frontend" / "templates"))

# ── API Routers ───────────────────────────────────────────────────────────────
app.include_router(upload.router)
app.include_router(process.router)
app.include_router(clips.router)


# ── UI Route ─────────────────────────────────────────────────────────────────
@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/health")
async def health():
    return {"status": "ok", "service": "AttentionX"}