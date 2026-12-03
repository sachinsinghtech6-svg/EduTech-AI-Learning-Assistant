"""Configuration-aware factories shared by indexing and search services."""

from pathlib import Path

from flask import current_app

from app.vectorstore.embeddings import EmbeddingService
from app.vectorstore.faiss_index import FaissIndexManager, get_index_manager


def embedding_service_from_config() -> EmbeddingService:
    return EmbeddingService(
        current_app.config.get(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        batch_size=int(current_app.config.get("EMBEDDING_BATCH_SIZE", 32)),
        cache_folder=current_app.config.get("EMBEDDING_CACHE_DIR"),
        device=str(current_app.config.get("EMBEDDING_DEVICE", "cpu")),
        torch_threads=int(current_app.config.get("EMBEDDING_TORCH_THREADS", 1)),
    )


def index_manager_from_config(embedding_service: EmbeddingService) -> FaissIndexManager:
    return index_manager_for(
        embedding_service.model_name,
        embedding_service.dimension,
    )


def index_manager_for(model_name: str, dimension: int) -> FaissIndexManager:
    configured = Path(current_app.config.get("FAISS_INDEX_DIR", "instance/faiss_indexes"))
    if not configured.is_absolute():
        configured = Path(current_app.root_path).parent / configured
    return get_index_manager(
        str(configured.resolve()),
        model_name,
        dimension,
    )


def index_directory_from_config() -> Path:
    configured = Path(current_app.config.get("FAISS_INDEX_DIR", "instance/faiss_indexes"))
    if not configured.is_absolute():
        configured = Path(current_app.root_path).parent / configured
    return configured.resolve()
