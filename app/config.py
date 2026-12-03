"""Environment-based configuration for the EduTech application."""

import os
from datetime import timedelta

from dotenv import load_dotenv

load_dotenv()


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_optional_float(name: str) -> float | None:
    value = os.environ.get(name, "").strip()
    if not value:
        return None
    parsed = float(value)
    if not -1.0 <= parsed <= 1.0:
        raise ValueError(f"{name} must be between -1 and 1 for cosine similarity")
    return parsed


class Config:
    """Default configuration; secrets are supplied through environment variables."""

    APP_ENV = os.environ.get("APP_ENV", "development").strip().lower()
    IS_PRODUCTION = APP_ENV in {"prod", "production"}
    SECRET_KEY = os.environ.get("SECRET_KEY")
    SQLALCHEMY_DATABASE_URI = os.environ.get(
        "DATABASE_URL", "sqlite:///edutech.sqlite3"
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    MAX_UPLOAD_SIZE_MB = max(1, int(os.environ.get("MAX_UPLOAD_SIZE_MB", "15")))
    MAX_UPLOAD_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024
    # Leave room for multipart form fields; the actual file limit is checked separately.
    MAX_CONTENT_LENGTH = MAX_UPLOAD_BYTES + 1024 * 1024
    MAX_PDF_PAGES = max(1, min(5000, int(os.environ.get("MAX_PDF_PAGES", "500"))))
    PRIVATE_UPLOAD_FOLDER = os.environ.get("PRIVATE_UPLOAD_FOLDER")
    PDF_CHUNK_SIZE = int(os.environ.get("PDF_CHUNK_SIZE", "3000"))
    PDF_CHUNK_OVERLAP = int(os.environ.get("PDF_CHUNK_OVERLAP", "300"))
    PDF_PREVIEW_MAX_CHARS = int(os.environ.get("PDF_PREVIEW_MAX_CHARS", "12000"))
    EMBEDDING_MODEL = os.environ.get(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    EMBEDDING_BATCH_SIZE = max(1, int(os.environ.get("EMBEDDING_BATCH_SIZE", "32")))
    EMBEDDING_CACHE_DIR = os.environ.get("EMBEDDING_CACHE_DIR") or None
    # CPU is the stable default for the local macOS Streamlit launcher.
    EMBEDDING_DEVICE = os.environ.get("EMBEDDING_DEVICE", "cpu").strip().lower()
    EMBEDDING_TORCH_THREADS = max(
        1, min(16, int(os.environ.get("EMBEDDING_TORCH_THREADS", "1")))
    )
    FAISS_INDEX_DIR = os.environ.get("FAISS_INDEX_DIR", "instance/faiss_indexes")
    FAISS_TOP_K = max(1, min(50, int(os.environ.get("FAISS_TOP_K", "5"))))
    # Threshold is opt-in until it is calibrated against the app's own course material.
    FAISS_RELEVANCE_THRESHOLD = _env_optional_float("FAISS_RELEVANCE_THRESHOLD")
    FAISS_MAX_QUERY_CHARS = max(1, int(os.environ.get("FAISS_MAX_QUERY_CHARS", "2000")))
    GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip() or None
    GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile").strip()
    GROQ_TIMEOUT_SECONDS = max(
        1.0, min(120.0, float(os.environ.get("GROQ_TIMEOUT_SECONDS", "60")))
    )
    GROQ_MAX_RETRIES = max(0, min(2, int(os.environ.get("GROQ_MAX_RETRIES", "1"))))
    RAG_TOP_K = max(1, min(50, int(os.environ.get("RAG_TOP_K", "5"))))
    RAG_RELEVANCE_THRESHOLD = _env_optional_float("RAG_RELEVANCE_THRESHOLD")
    RAG_MAX_CONTEXT_TOKENS = max(
        256, int(os.environ.get("RAG_MAX_CONTEXT_TOKENS", "12000"))
    )
    RAG_MAX_QUESTION_CHARS = max(
        1,
        int(
            os.environ.get(
                "RAG_MAX_QUESTION_CHARS", str(FAISS_MAX_QUERY_CHARS)
            )
        ),
    )
    RAG_MAX_COMPLETION_TOKENS = max(
        64, min(8192, int(os.environ.get("RAG_MAX_COMPLETION_TOKENS", "2048")))
    )
    CHAT_MAX_QUESTIONS_PER_DAY = max(
        1, min(10000, int(os.environ.get("CHAT_MAX_QUESTIONS_PER_DAY", "100")))
    )
    EVALUATION_ADMIN_EMAILS = tuple(
        email.strip().casefold()
        for email in os.environ.get("EVALUATION_ADMIN_EMAILS", "").split(",")
        if email.strip()
    )
    EVALUATION_CORPUS_USER_ID = int(
        os.environ.get("EVALUATION_CORPUS_USER_ID", "").strip() or "0"
    ) or None
    EVALUATION_MAX_QUESTIONS = max(
        1, min(30, int(os.environ.get("EVALUATION_MAX_QUESTIONS", "30")))
    )
    EVALUATION_DELAY_SECONDS = max(
        0.0, min(60.0, float(os.environ.get("EVALUATION_DELAY_SECONDS", "1")))
    )
    EVALUATION_BASELINE_TEMPERATURE = max(
        0.0, min(1.0, float(os.environ.get("EVALUATION_BASELINE_TEMPERATURE", "0.2")))
    )
    EVALUATION_GENERATION_TOKENS = max(
        64, min(8192, int(os.environ.get("EVALUATION_GENERATION_TOKENS", "512")))
    )
    TRUST_PROXY_HEADERS = _env_bool("TRUST_PROXY_HEADERS", default=False)
    DEBUG = _env_bool("FLASK_DEBUG", default=False) and not IS_PRODUCTION
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = _env_bool(
        "SESSION_COOKIE_SECURE", default=IS_PRODUCTION
    )
    REMEMBER_COOKIE_HTTPONLY = True
    REMEMBER_COOKIE_SAMESITE = "Lax"
    REMEMBER_COOKIE_SECURE = SESSION_COOKIE_SECURE
    PERMANENT_SESSION_LIFETIME = timedelta(hours=8)
    WTF_CSRF_ENABLED = True
    WTF_CSRF_TIME_LIMIT = 3600

