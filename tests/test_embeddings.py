"""Embedding validation tests that do not download a model."""

import numpy as np
import pytest

from app.vectorstore.embeddings import (
    EmbeddingService,
    EmptyEmbeddingTextError,
    InvalidEmbeddingVectorError,
)


class FakeTransformer:
    def __init__(self, dimension=3, vectors=None):
        self.dimension = dimension
        self.vectors = vectors
        self.batch_lengths = []

    def get_sentence_embedding_dimension(self):
        return self.dimension

    def encode(self, texts, **_kwargs):
        self.batch_lengths.append(len(texts))
        if self.vectors is not None:
            return np.asarray(self.vectors, dtype=np.float32)
        return np.asarray([[3.0, 4.0, 0.0] for _ in texts], dtype=np.float32)


def test_embedding_service_encodes_batches_and_normalizes_vectors():
    model = FakeTransformer()
    service = EmbeddingService("test-model", batch_size=2, model=model)

    vectors = service.embed_texts(["biology", "chemistry", "physics"])

    assert vectors.shape == (3, 3)
    assert vectors.dtype == np.float32
    assert model.batch_lengths == [2, 1]
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert np.allclose(vectors[0], [0.6, 0.8, 0.0])


@pytest.mark.parametrize("texts", [[""], ["  \n  "]])
def test_embedding_service_rejects_empty_text(texts):
    service = EmbeddingService("test-model", model=FakeTransformer())

    with pytest.raises(EmptyEmbeddingTextError):
        service.embed_texts(texts)


def test_embedding_service_rejects_wrong_vector_dimension():
    service = EmbeddingService(
        "test-model",
        model=FakeTransformer(dimension=3, vectors=[[1.0, 0.0]]),
    )

    with pytest.raises(InvalidEmbeddingVectorError, match=r"expected \(1, 3\)"):
        service.embed_texts(["biology"])


@pytest.mark.parametrize(
    "vector",
    [
        [[float("nan"), 0.0, 1.0]],
        [[0.0, float("inf"), 1.0]],
        [[0.0, 0.0, 0.0]],
    ],
)
def test_embedding_service_rejects_nonfinite_and_zero_vectors(vector):
    service = EmbeddingService(
        "test-model",
        model=FakeTransformer(dimension=3, vectors=vector),
    )

    with pytest.raises(InvalidEmbeddingVectorError):
        service.embed_texts(["biology"])


def test_real_model_integration_is_opt_in():
    import importlib.util
    import os

    if os.environ.get("EDUTECH_RUN_MODEL_TESTS") != "1":
        pytest.skip("Set EDUTECH_RUN_MODEL_TESTS=1 to run the model-download integration check.")
    if importlib.util.find_spec("sentence_transformers") is None:
        pytest.skip("Sentence-Transformers is unavailable in this environment.")

    vectors = EmbeddingService().embed_texts(["A short sentence about biology."])
    assert vectors.shape == (1, 384)
    assert np.isclose(np.linalg.norm(vectors[0]), 1.0, atol=1e-5)
