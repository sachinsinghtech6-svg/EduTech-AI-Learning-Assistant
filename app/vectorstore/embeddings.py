"""Validated, normalized embeddings backed by a cached Sentence-Transformers model."""

from __future__ import annotations

from functools import lru_cache
import os
from typing import Any

import numpy as np


class EmbeddingError(RuntimeError):
    """The configured embedding model could not produce valid vectors."""


class EmptyEmbeddingTextError(ValueError):
    """An embedding request included empty or whitespace-only text."""


class InvalidEmbeddingVectorError(EmbeddingError):
    """The encoder returned an invalid, non-finite, or unexpected vector."""


@lru_cache(maxsize=3)
def _load_sentence_transformer(
    model_name: str,
    cache_folder: str | None,
    device: str,
    torch_threads: int,
) -> Any:
    # Avoid tokenizer/OpenMP oversubscription in the local Streamlit+Flask
    # process. On Apple Silicon, CPU inference also avoids native MPS crashes
    # observed when the model is first loaded inside a request thread.
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ["OMP_NUM_THREADS"] = str(torch_threads)
    os.environ["MKL_NUM_THREADS"] = str(torch_threads)
    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise EmbeddingError(
            "Sentence-Transformers is not installed. Install the project requirements "
            "in the active virtual environment."
        ) from exc

    try:
        torch.set_num_threads(torch_threads)
        try:
            torch.set_num_interop_threads(torch_threads)
        except RuntimeError:
            # Another library may already have initialized the inter-op pool.
            pass
        return SentenceTransformer(
            model_name,
            cache_folder=cache_folder,
            device=device,
        )
    except Exception as exc:
        raise EmbeddingError(
            f"Could not load embedding model '{model_name}'. Check the model name, "
            "network access, and the local model cache."
        ) from exc


class EmbeddingService:
    """Encode text in bounded batches and normalize vectors for cosine search."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        *,
        batch_size: int = 32,
        cache_folder: str | None = None,
        device: str = "cpu",
        torch_threads: int = 1,
        model: Any | None = None,
    ) -> None:
        if not model_name.strip():
            raise ValueError("An embedding model identifier is required.")
        if batch_size < 1:
            raise ValueError("Embedding batch size must be at least one.")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("An embedding device is required.")
        if isinstance(torch_threads, bool) or not isinstance(torch_threads, int) or torch_threads < 1:
            raise ValueError("PyTorch thread count must be a positive integer.")
        self.model_name = model_name.strip()
        self.batch_size = batch_size
        self.cache_folder = cache_folder
        self.device = device.strip().lower()
        self.torch_threads = torch_threads
        self._model = model

    @property
    def model(self) -> Any:
        if self._model is None:
            self._model = _load_sentence_transformer(
                self.model_name,
                self.cache_folder,
                self.device,
                self.torch_threads,
            )
        return self._model

    @property
    def dimension(self) -> int:
        try:
            dimension = self.model.get_sentence_embedding_dimension()
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError("The embedding model did not report its vector dimension.") from exc
        if not isinstance(dimension, (int, np.integer)) or int(dimension) < 1:
            raise InvalidEmbeddingVectorError("The embedding model reported an invalid dimension.")
        return int(dimension)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Return a finite float32 matrix with unit-normalized rows."""
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise EmptyEmbeddingTextError("Embedding text cannot be empty or whitespace-only.")

        batches: list[np.ndarray] = []
        for offset in range(0, len(texts), self.batch_size):
            batch = texts[offset : offset + self.batch_size]
            try:
                encoded = self.model.encode(
                    batch,
                    batch_size=self.batch_size,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=False,
                )
            except EmbeddingError:
                raise
            except Exception as exc:
                raise EmbeddingError("The embedding model failed while encoding text.") from exc

            vectors = np.asarray(encoded, dtype=np.float32)
            if vectors.ndim == 1 and len(batch) == 1:
                vectors = vectors.reshape(1, -1)
            expected_dimension = self.dimension
            if vectors.ndim != 2 or vectors.shape != (len(batch), expected_dimension):
                raise InvalidEmbeddingVectorError(
                    f"The embedding model returned shape {vectors.shape}; expected "
                    f"({len(batch)}, {expected_dimension})."
                )
            if not np.isfinite(vectors).all():
                raise InvalidEmbeddingVectorError(
                    "The embedding model returned NaN or infinite vector values."
                )
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
                raise InvalidEmbeddingVectorError("The embedding model returned a zero-length vector.")
            batches.append((vectors / norms).astype(np.float32, copy=False))

        return np.concatenate(batches, axis=0)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode one search query with the same normalization as document chunks."""
        if not isinstance(query, str) or not query.strip():
            raise EmptyEmbeddingTextError("Search query cannot be empty.")
        return self.embed_texts([query.strip()])[0]
