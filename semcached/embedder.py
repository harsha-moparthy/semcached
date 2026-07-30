"""Embedding backend for the semantic tier.

Uses fastembed (ONNX, CPU, no torch) with BAAI/bge-small-en-v1.5 (384-dim).
Both the stored question and the incoming question are embedded the same way
(no query/passage prefix asymmetry): paraphrase matching is a symmetric task.
Vectors are L2-normalized so cosine similarity is a dot product.
"""
from __future__ import annotations

import numpy as np

_MODEL_NAME = "BAAI/bge-small-en-v1.5"
_model = None


def get_model():
    global _model
    if _model is None:
        from fastembed import TextEmbedding

        _model = TextEmbedding(model_name=_MODEL_NAME)
    return _model


def embed(texts: list[str]) -> np.ndarray:
    """Return an (n, d) float32 array of L2-normalized embeddings."""
    vecs = np.array(list(get_model().embed(texts)), dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


def embed_one(text: str) -> np.ndarray:
    return embed([text])[0]
