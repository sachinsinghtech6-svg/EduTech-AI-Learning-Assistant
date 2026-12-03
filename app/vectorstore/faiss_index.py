"""Per-user FAISS cosine indexes stored as atomic, self-contained bundles."""

from __future__ import annotations

import json
import os
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import numpy as np


class VectorIndexError(RuntimeError):
    """A vector index could not be created, loaded, searched, or saved."""


class CorruptVectorIndexError(VectorIndexError):
    """An existing index bundle failed validation and must be rebuilt."""


@dataclass(frozen=True)
class VectorRecord:
    vector_id: int
    chunk_id: str
    document_id: int
    content_hash: str


@dataclass
class IndexSnapshot:
    index: object
    vectors: dict[int, VectorRecord]


def _faiss_module():
    try:
        import faiss
    except ImportError as exc:
        raise VectorIndexError(
            "FAISS is not installed. Install the project's faiss-cpu dependency "
            "in the active virtual environment."
        ) from exc
    return faiss


class FaissIndexManager:
    """Load, validate, search, and atomically save one index bundle per user."""

    BUNDLE_VERSION = 1
    METRIC = "cosine-via-normalized-inner-product"

    def __init__(self, index_dir: str | Path, model_name: str, dimension: int) -> None:
        if dimension < 1:
            raise ValueError("FAISS vector dimension must be greater than zero.")
        self.index_dir = Path(index_dir).expanduser().resolve()
        self.model_name = model_name
        self.dimension = int(dimension)
        self._cache: dict[int, tuple[tuple[int, int, int] | None, IndexSnapshot]] = {}
        self._cache_lock = threading.RLock()
        self._user_locks: dict[int, threading.RLock] = {}

    @contextmanager
    def locked_user(self, user_id: int) -> Iterator[None]:
        user_id = self._validated_user_id(user_id)
        with self._cache_lock:
            lock = self._user_locks.setdefault(user_id, threading.RLock())
        with lock:
            yield

    @staticmethod
    def _validated_user_id(user_id: int) -> int:
        if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id <= 0:
            raise ValueError("A positive internal user identifier is required.")
        return user_id

    def user_directory(self, user_id: int) -> Path:
        return self.index_dir / f"user-{self._validated_user_id(user_id)}"

    def bundle_path(self, user_id: int) -> Path:
        return self.user_directory(user_id) / "index.npz"

    def _empty_snapshot(self) -> IndexSnapshot:
        faiss = _faiss_module()
        base = faiss.IndexFlatIP(self.dimension)
        return IndexSnapshot(index=faiss.IndexIDMap2(base), vectors={})

    def empty_snapshot(self) -> IndexSnapshot:
        return self._empty_snapshot()

    @staticmethod
    def _file_signature(path: Path) -> tuple[int, int, int] | None:
        try:
            stat = path.stat()
            return stat.st_mtime_ns, stat.st_size, stat.st_ino
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise VectorIndexError("The FAISS index file could not be inspected.") from exc

    def invalidate(self, user_id: int) -> None:
        user_id = self._validated_user_id(user_id)
        with self._cache_lock:
            self._cache.pop(user_id, None)

    def load(self, user_id: int) -> IndexSnapshot:
        user_id = self._validated_user_id(user_id)
        path = self.bundle_path(user_id)
        signature = self._file_signature(path)
        with self._cache_lock:
            cached = self._cache.get(user_id)
            if cached and cached[0] == signature:
                return cached[1]

        if signature is None:
            snapshot = self._empty_snapshot()
            with self._cache_lock:
                self._cache[user_id] = (None, snapshot)
            return snapshot

        try:
            snapshot = self._read_bundle(path)
        except CorruptVectorIndexError:
            self.invalidate(user_id)
            raise
        except Exception as exc:
            self.invalidate(user_id)
            raise CorruptVectorIndexError(
                "The saved FAISS index is invalid and needs to be rebuilt."
            ) from exc

        with self._cache_lock:
            self._cache[user_id] = (signature, snapshot)
        return snapshot

    def _read_bundle(self, path: Path) -> IndexSnapshot:
        faiss = _faiss_module()
        try:
            with np.load(path, allow_pickle=False) as bundle:
                index_bytes = np.asarray(bundle["faiss_index"], dtype=np.uint8)
                manifest_text = str(bundle["manifest"].item())
            manifest = json.loads(manifest_text)
        except Exception as exc:
            raise CorruptVectorIndexError("The saved FAISS index bundle cannot be read.") from exc

        if (
            not isinstance(manifest, dict)
            or manifest.get("version") != self.BUNDLE_VERSION
            or manifest.get("model_identifier") != self.model_name
            or manifest.get("dimension") != self.dimension
            or manifest.get("metric") != self.METRIC
            or not isinstance(manifest.get("vectors"), list)
        ):
            raise CorruptVectorIndexError(
                "The saved FAISS index uses a different configuration and needs rebuilding."
            )

        try:
            vectors: dict[int, VectorRecord] = {}
            chunks_seen: set[str] = set()
            for item in manifest["vectors"]:
                record = VectorRecord(
                    vector_id=int(item["vector_id"]),
                    chunk_id=str(item["chunk_id"]),
                    document_id=int(item["document_id"]),
                    content_hash=str(item["content_hash"]),
                )
                if (
                    record.vector_id < 0
                    or record.vector_id > (2**63 - 1)
                    or not record.chunk_id
                    or not record.content_hash
                    or record.vector_id in vectors
                    or record.chunk_id in chunks_seen
                ):
                    raise ValueError("Invalid vector mapping.")
                vectors[record.vector_id] = record
                chunks_seen.add(record.chunk_id)
            index = faiss.deserialize_index(np.ascontiguousarray(index_bytes))
            index_ids = set(int(value) for value in faiss.vector_to_array(index.id_map))
            if (
                int(index.d) != self.dimension
                or int(index.ntotal) != len(vectors)
                or index_ids != set(vectors)
                or int(index.metric_type) != int(faiss.METRIC_INNER_PRODUCT)
            ):
                raise ValueError("Index and vector mapping do not match.")
        except Exception as exc:
            raise CorruptVectorIndexError(
                "The saved FAISS index and its mapping are inconsistent."
            ) from exc
        return IndexSnapshot(index=index, vectors=vectors)

    def save(self, user_id: int, snapshot: IndexSnapshot) -> None:
        user_id = self._validated_user_id(user_id)
        faiss = _faiss_module()
        try:
            if int(snapshot.index.d) != self.dimension:
                raise ValueError("Index dimension does not match the configured model.")
            index_ids = set(int(value) for value in faiss.vector_to_array(snapshot.index.id_map))
            if index_ids != set(snapshot.vectors) or int(snapshot.index.ntotal) != len(snapshot.vectors):
                raise ValueError("Index contents and mapping do not match.")
            index_data = np.asarray(faiss.serialize_index(snapshot.index), dtype=np.uint8)
            manifest = {
                "version": self.BUNDLE_VERSION,
                "model_identifier": self.model_name,
                "dimension": self.dimension,
                "metric": self.METRIC,
                "vectors": [
                    asdict(record)
                    for record in sorted(snapshot.vectors.values(), key=lambda item: item.vector_id)
                ],
            }
            manifest_array = np.asarray(json.dumps(manifest, separators=(",", ":")))
            directory = self.user_directory(user_id)
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            try:
                directory.chmod(0o700)
            except OSError:
                pass
            target = self.bundle_path(user_id)
            temporary_name = None
            with tempfile.NamedTemporaryFile(
                dir=directory, prefix=".index-", suffix=".npz", delete=False
            ) as temporary:
                temporary_name = temporary.name
                np.savez_compressed(
                    temporary,
                    faiss_index=index_data,
                    manifest=manifest_array,
                )
                temporary.flush()
                os.fsync(temporary.fileno())
            os.chmod(temporary_name, 0o600)
            os.replace(temporary_name, target)
        except Exception as exc:
            if "temporary_name" in locals() and temporary_name:
                try:
                    os.unlink(temporary_name)
                except OSError:
                    pass
            if isinstance(exc, VectorIndexError):
                raise
            raise VectorIndexError("The FAISS index could not be saved safely.") from exc

        signature = self._file_signature(target)
        with self._cache_lock:
            self._cache[user_id] = (signature, snapshot)

    def search(self, user_id: int, query_vector: np.ndarray, top_k: int):
        if top_k < 1:
            raise ValueError("top_k must be at least one.")
        vector = np.asarray(query_vector, dtype=np.float32)
        if vector.ndim != 1 or vector.shape[0] != self.dimension or not np.isfinite(vector).all():
            raise ValueError("The query vector has an invalid dimension or numerical value.")
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or abs(norm - 1.0) > 1e-3:
            raise ValueError("The query vector must be normalized for cosine search.")

        snapshot = self.load(user_id)
        if not snapshot.vectors:
            return [], []
        scores, vector_ids = snapshot.index.search(vector.reshape(1, -1), min(top_k, len(snapshot.vectors)))
        found_ids = [int(vector_id) for vector_id in vector_ids[0] if int(vector_id) >= 0]
        found_scores = [float(np.clip(score, -1.0, 1.0)) for score, vector_id in zip(scores[0], vector_ids[0]) if int(vector_id) >= 0]
        return found_ids, found_scores

    def remove_vectors(self, user_id: int, vector_ids: list[int]) -> None:
        if not vector_ids:
            return
        with self.locked_user(user_id):
            snapshot = self.load(user_id)
            ids = [int(vector_id) for vector_id in vector_ids if int(vector_id) in snapshot.vectors]
            if not ids:
                return
            try:
                snapshot.index.remove_ids(np.asarray(ids, dtype=np.int64))
            except Exception as exc:
                raise VectorIndexError("The document vectors could not be removed from FAISS.") from exc
            for vector_id in ids:
                snapshot.vectors.pop(vector_id, None)
            self.save(user_id, snapshot)


@lru_cache(maxsize=8)
def get_index_manager(index_dir: str, model_name: str, dimension: int) -> FaissIndexManager:
    """Reuse a per-process manager and its in-memory index cache."""
    return FaissIndexManager(index_dir, model_name, dimension)


def invalidate_user_index(index_dir: str | Path, user_id: int) -> None:
    """Remove a user's entire atomic bundle without loading a model or accepting paths."""
    if isinstance(user_id, bool) or not isinstance(user_id, int) or user_id <= 0:
        raise ValueError("A positive internal user identifier is required.")
    path = Path(index_dir).expanduser().resolve() / f"user-{user_id}" / "index.npz"
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        raise VectorIndexError("The user's saved FAISS index could not be invalidated.") from exc
