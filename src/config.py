"""Centralized configuration for InsightAlert."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
SCHEMA_PATH = Path(__file__).resolve().parent / "data" / "schema.sql"

DB_PATH = Path(os.getenv("INSIGHTALERT_DB_PATH", str(DATA_DIR / "insightalert.db")))
if not DB_PATH.is_absolute():
    DB_PATH = BASE_DIR / DB_PATH

FAISS_DIR = Path(os.getenv("INSIGHTALERT_FAISS_DIR", str(DATA_DIR / "faiss_index")))
if not FAISS_DIR.is_absolute():
    FAISS_DIR = BASE_DIR / FAISS_DIR

# LLM settings (used in Phase 5)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

# FastAPI settings (used in Phase 6/7)
API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))
API_BASE_URL = os.getenv("API_BASE_URL", f"http://{API_HOST}:{API_PORT}")

# Audit defaults
DEFAULT_ANALYST = os.getenv("DEFAULT_ANALYST", "analyst:j.patel")

# Alerting / risk rule thresholds (used by synthetic alert engine & context checks)
CTR_THRESHOLD_USD = 10_000.0
STRUCTURING_LOW_USD = 8_500.0
STRUCTURING_HIGH_USD = 9_950.0
IMPOSSIBLE_TRAVEL_SPEED_KMH = 900.0
VELOCITY_1H_THRESHOLD = 4
VELOCITY_24H_THRESHOLD = 8
AMOUNT_RATIO_THRESHOLD = 5.0
