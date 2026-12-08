import numpy as np
import pytest

from main import Chunk, chunk_text, retrieve_chunks


class FakeModel:
    def encode(self, texts, convert_to_numpy=True, normalize_embeddings=True):
        # A tiny deterministic semantic stand-in for unit testing retrieval ordering.
        vectors = {
            "question": [1.0, 0.0],
            "relevant passage": [0.9, 0.1],
            "unrelated passage": [0.0, 1.0],
        }
        return np.array([vectors.get(t, [0.5, 0.5]) for t in texts], dtype=np.float32)


def test_chunk_text_empty():
    assert chunk_text("   ") == []


def test_chunk_text_splits_long_text():
    text = "This is a sentence. " * 100
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    assert all(chunks)


def test_chunk_text_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size=100, overlap=100)


def test_retrieval_ranks_relevant_chunk_first():
    chunks = [
        Chunk("relevant passage", 1, 0),
        Chunk("unrelated passage", 2, 1),
    ]
    embeddings = np.array([[0.9, 0.1], [0.0, 1.0]], dtype=np.float32)
    results = retrieve_chunks("question", chunks, embeddings, FakeModel(), top_k=2)
    assert results[0]["chunk"].text == "relevant passage"
    assert results[0]["score"] > results[1]["score"]
