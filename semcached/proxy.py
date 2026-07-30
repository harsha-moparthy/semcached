"""The proxy itself: an OpenAI-compatible /v1/chat/completions front.

Request flow:
  1. Policy gate  - requests whose effective temperature exceeds the
     cacheable limit pass straight through (the caller asked for variety;
     serving them a cached sample would be a silent correctness bug).
  2. Exact tier   - hash of the full normalized request (tenant+version in).
  3. Semantic tier- cosine match on the final user message, searched ONLY
     inside the partition for (tenant, version, model, sampling params,
     full conversation context).
  4. Forward      - on miss, proxy to upstream; cache successful responses.

Streaming: a cached entry can be re-served as an SSE stream, and a forwarded
stream is teed to the client while being assembled for the cache.
"""
from __future__ import annotations

import json
import time
import uuid
from typing import AsyncIterator, Optional

import httpx
import numpy as np
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.concurrency import run_in_threadpool

from . import embedder
from .accounting import Ledger
from .config import settings
from .normalize import exact_key, partition_key, split_conversation
from .store import CacheEntry, CacheStore

from contextlib import asynccontextmanager


@asynccontextmanager
async def _lifespan(app: FastAPI):
    global _client
    _client = httpx.AsyncClient(base_url=settings.upstream_base, timeout=120.0)
    if settings.semantic_enabled:
        # load the ONNX model before the first request so latency numbers
        # are not polluted by a one-off model load
        await run_in_threadpool(embedder.get_model)
    yield
    if _client:
        await _client.aclose()


app = FastAPI(title="semcached", lifespan=_lifespan)
store = CacheStore(ttl_seconds=settings.ttl_seconds, max_entries=settings.max_entries)
ledger = Ledger()
_client: Optional[httpx.AsyncClient] = None


# ---------------------------------------------------------------- helpers
def _effective_temperature(body: dict) -> float:
    t = body.get("temperature")
    return 1.0 if t is None else float(t)  # OpenAI default is 1.0


def _hit_headers(tier: str, entry: CacheEntry, similarity: float | None) -> dict:
    h = {
        "X-Semcache-Status": f"hit-{tier}",
        "X-Semcache-Matched-Tag": entry.tag,
        "X-Semcache-Key": entry.exact_key[:16],
    }
    if similarity is not None:
        h["X-Semcache-Similarity"] = f"{similarity:.4f}"
    return h


def _as_sse(response: dict) -> list[str]:
    """Re-serve a stored non-streaming response as OpenAI-style SSE chunks."""
    rid = response.get("id", f"chatcmpl-{uuid.uuid4().hex[:12]}")
    model = response.get("model", "")
    content = response["choices"][0]["message"]["content"] or ""
    words = content.split(" ")
    frames = []
    base = {"id": rid, "object": "chat.completion.chunk", "model": model}
    frames.append(json.dumps({**base, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}))
    for i, w in enumerate(words):
        piece = w if i == 0 else " " + w
        frames.append(json.dumps({**base, "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}))
    frames.append(json.dumps({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": response.get("usage")}))
    return [f"data: {f}\n\n" for f in frames] + ["data: [DONE]\n\n"]


def _serve_hit(body: dict, entry: CacheEntry, tier: str, similarity: float | None) -> Response:
    ledger.record_hit(tier, entry.model, entry.usage)
    headers = _hit_headers(tier, entry, similarity)
    if body.get("stream"):
        async def gen() -> AsyncIterator[str]:
            for frame in _as_sse(entry.response):
                yield frame
        return StreamingResponse(gen(), media_type="text/event-stream", headers=headers)
    return JSONResponse(entry.response, headers=headers)


def _store_response(
    *, body: dict, tenant: str, version: str, tag: str,
    response: dict, vec: Optional[np.ndarray],
) -> str:
    key = exact_key(tenant, version, body)
    now = time.time()
    ctx_partition = partition_key(tenant, version, body)
    entry = CacheEntry(
        exact_key=key,
        partition=ctx_partition,
        question=split_conversation(body)[1],
        response=response,
        usage=response.get("usage") or {},
        model=body.get("model", ""),
        tenant=tenant,
        tag=tag,
        created_at=now,
        expires_at=now + settings.ttl_seconds,
        embedding=vec,
    )
    store.put(entry)
    return key


# ---------------------------------------------------------------- endpoint
@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    body = await request.json()
    tenant = request.headers.get("X-Tenant", "public")
    version = request.headers.get("X-Cache-Version", "v1")
    tag = request.headers.get("X-Request-Tag", "")
    bypass = request.headers.get("X-Semcache-Bypass") == "1"
    stream = bool(body.get("stream"))

    cacheable = (
        not bypass
        and _effective_temperature(body) <= settings.max_cacheable_temperature
    )

    vec: Optional[np.ndarray] = None
    if cacheable:
        # 1) exact tier
        key = exact_key(tenant, version, body)
        entry = store.get_exact(key)
        if entry is not None:
            return _serve_hit(body, entry, "exact", None)

        # 2) semantic tier
        _, question = split_conversation(body)
        if settings.semantic_enabled and question:
            vec = await run_in_threadpool(embedder.embed_one, question)
            match = store.get_semantic(
                partition_key(tenant, version, body), vec, settings.threshold
            )
            if match is not None:
                return _serve_hit(body, match.entry, "semantic", match.similarity)

    # 3) forward to upstream
    assert _client is not None
    if stream:
        return await _forward_streaming(body, tenant, version, tag, vec, cacheable)
    try:
        upstream = await _client.post("/v1/chat/completions", json=body)
    except httpx.HTTPError as exc:
        ledger.record_error()
        return JSONResponse({"error": {"message": f"upstream unreachable: {exc}"}}, status_code=502)
    if upstream.status_code != 200:
        ledger.record_error()
        return Response(upstream.content, status_code=upstream.status_code,
                        media_type="application/json",
                        headers={"X-Semcache-Status": "upstream-error"})
    data = upstream.json()
    ledger.record_miss(body.get("model", ""), data.get("usage") or {})
    headers = {"X-Semcache-Status": "miss"}
    if cacheable and (data.get("usage") is not None):
        headers["X-Semcache-Key"] = _store_response(
            body=body, tenant=tenant, version=version, tag=tag,
            response=data, vec=vec,
        )[:16]
    return JSONResponse(data, headers=headers)


async def _forward_streaming(
    body: dict, tenant: str, version: str, tag: str,
    vec: Optional[np.ndarray], cacheable: bool,
) -> Response:
    """Tee the upstream SSE stream to the client while assembling it, and
    cache the assembled response only after a clean finish."""
    assert _client is not None
    req = _client.build_request("POST", "/v1/chat/completions", json=body)
    try:
        upstream = await _client.send(req, stream=True)
    except httpx.HTTPError as exc:
        ledger.record_error()
        return JSONResponse({"error": {"message": f"upstream unreachable: {exc}"}}, status_code=502)
    if upstream.status_code != 200:
        content = await upstream.aread()
        await upstream.aclose()
        ledger.record_error()
        return Response(content, status_code=upstream.status_code,
                        headers={"X-Semcache-Status": "upstream-error"})

    async def gen() -> AsyncIterator[bytes]:
        pieces: list[str] = []
        usage: Optional[dict] = None
        finish: Optional[str] = None
        rid, model = None, body.get("model", "")
        clean = False
        try:
            async for line in upstream.aiter_lines():
                if line.startswith("data: "):
                    payload = line[6:]
                    if payload.strip() == "[DONE]":
                        clean = True
                    else:
                        try:
                            chunk = json.loads(payload)
                            rid = chunk.get("id", rid)
                            model = chunk.get("model", model)
                            if chunk.get("usage"):
                                usage = chunk["usage"]
                            for ch in chunk.get("choices", []):
                                delta = ch.get("delta", {})
                                if delta.get("content"):
                                    pieces.append(delta["content"])
                                if ch.get("finish_reason"):
                                    finish = ch["finish_reason"]
                        except json.JSONDecodeError:
                            pass
                yield (line + "\n").encode()
        finally:
            await upstream.aclose()
        if clean and finish == "stop" and usage is not None:
            assembled = {
                "id": rid or f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "".join(pieces)},
                    "finish_reason": "stop",
                }],
                "usage": usage,
            }
            ledger.record_miss(model, usage)
            if cacheable:
                _store_response(body=body, tenant=tenant, version=version,
                                tag=tag, response=assembled, vec=vec)
        else:
            ledger.record_error() if not clean else ledger.record_miss(model, usage or {})

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"X-Semcache-Status": "miss"})


# ---------------------------------------------------------------- admin
@app.get("/admin/stats")
async def stats() -> dict:
    return {"ledger": ledger.snapshot(), "store": store.stats(),
            "threshold": settings.threshold}


@app.post("/admin/flush")
async def flush(tenant: Optional[str] = None) -> dict:
    n = store.flush_tenant(tenant) if tenant else store.flush_all()
    return {"flushed": n, "tenant": tenant}


@app.post("/admin/purge-expired")
async def purge() -> dict:
    return {"purged": store.purge_expired()}
