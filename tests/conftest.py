"""Test fixtures.

The embedding model is replaced with a deterministic fake so tests are fast
and offline: any text containing "~" embeds to a vector determined ONLY by
the part before the "~" (so "capital of France ~a" and "capital of France ~b"
have cosine similarity 1.0), while different topics get near-orthogonal
random vectors. This makes the SEMANTIC tier maximally eager -- which is the
point: the isolation tests must pass even when similarity would say "match".
The upstream is the real mock server mounted in-process via ASGITransport.
"""
from __future__ import annotations

import hashlib

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from mock_upstream.server import app as mock_app
from semcached import embedder as embedder_mod
from semcached import proxy as proxy_mod


class FakeModel:
    def embed(self, texts):
        for t in texts:
            topic = t.split("~")[0].strip()
            seed = int(hashlib.sha256(topic.encode()).hexdigest()[:8], 16)
            rng = np.random.default_rng(seed)
            v = rng.standard_normal(384).astype(np.float32)
            yield v / np.linalg.norm(v)


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(embedder_mod, "_model", FakeModel())
    monkeypatch.setattr(proxy_mod.settings, "semantic_enabled", True)
    monkeypatch.setattr(proxy_mod.settings, "threshold", 0.9)
    monkeypatch.setattr(proxy_mod.settings, "ttl_seconds", 3600.0)
    monkeypatch.setattr(proxy_mod.settings, "max_cacheable_temperature", 0.3)
    proxy_mod.store.flush_all()
    with TestClient(proxy_mod.app) as c:
        # swap the upstream client for an in-process mount of the mock
        proxy_mod._client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=mock_app), base_url="http://mock"
        )
        yield c


def chat(client, text, *, tenant="t1", system="You are helpful.", model="gpt-4o-mini",
         version="v1", temperature=0.0, stream=False, tag="", extra=None):
    body = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": text},
        ],
        "stream": stream,
    }
    if extra:
        body.update(extra)
    headers = {"X-Tenant": tenant, "X-Cache-Version": version}
    if tag:
        headers["X-Request-Tag"] = tag
    return client.post("/v1/chat/completions", json=body, headers=headers)
