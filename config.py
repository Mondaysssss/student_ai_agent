"""Application configuration loaded from environment variables and .env."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / ".env")

DATA_DIR = PROJECT_DIR / "data"
UPLOAD_DIR = PROJECT_DIR / "uploads"
VECTOR_DIR = PROJECT_DIR / "vector_db"
MODEL_CACHE_DIR = PROJECT_DIR / "model_cache"

DEFAULT_GEMINI_BASE_URL = "https://api.lk888.ai"
DEFAULT_GEMINI_MODEL = "gem-3.8-flash"
DEFAULT_LOCAL_EMBEDDING_MODEL = "BAAI/bge-m3"
DEFAULT_CHUNK_SIZE = 1024
DEFAULT_CHUNK_OVERLAP = 200
MAX_CHUNK_SIZE = 1500
DEFAULT_TOP_K = 4

NO_RELEVANT_CONTENT = (
    "当前知识库内没有找到相关内容，请查阅PDF讲义。"
    "No relevant content found in current knowledge base, please check your PDF lecture note."
)


def get_gemini_settings() -> tuple[str | None, str, str, str]:
    """Return chat API and local embedding settings without exposing credentials."""
    return (
        os.getenv("GEMINI_API_KEY"),
        os.getenv("GEMINI_BASE_URL", DEFAULT_GEMINI_BASE_URL).rstrip("/"),
        os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        os.getenv("LOCAL_EMBEDDING_MODEL", DEFAULT_LOCAL_EMBEDDING_MODEL),
    )
