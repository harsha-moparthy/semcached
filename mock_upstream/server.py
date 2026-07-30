"""A deterministic OpenAI-compatible mock upstream.

Exists so the whole system runs end-to-end with zero API keys. It answers
each question with a deterministic function of the question text, reports
realistic token usage, supports SSE streaming (with usage in the final
chunk, like `stream_options: {"include_usage": true}`), and can simulate
per-request latency via the SEMCACHED_MOCK_DELAY_MS env var so cache-hit
latency wins are visible in the replay numbers.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

app = FastAPI(title="mock-upstream")
DELAY_MS = float(os.environ.get("SEMCACHED_MOCK_DELAY_MS", "120"))


def _est_tokens(text: str) -> int:
    # ~4 chars/token; deterministic and good enough for accounting demos
    return max(1, len(text) // 4)


def _answer(question: str) -> str:
    h = hashlib.sha256(question.encode()).hexdigest()[:8]
    return (
        f"[mock-{h}] Here is a considered answer to your question: "
        f"\"{question[:120]}\". The key points are (1) definitions matter, "
        f"(2) trade-offs are context dependent, and (3) measure before assuming."
    )


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    if DELAY_MS:
        await asyncio.sleep(DELAY_MS / 1000)
    messages = body.get("messages", [])
    question = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            c = m.get("content")
            question = c if isinstance(c, str) else json.dumps(c)
            break
    content = _answer(question)
    prompt_tokens = sum(_est_tokens(str(m.get("content", ""))) for m in messages)
    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": _est_tokens(content),
        "total_tokens": prompt_tokens + _est_tokens(content),
    }
    rid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    model = body.get("model", "mock")

    if body.get("stream"):
        async def gen():
            base = {"id": rid, "object": "chat.completion.chunk", "model": model}
            yield "data: " + json.dumps({**base, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}) + "\n\n"
            words = content.split(" ")
            for i, w in enumerate(words):
                piece = w if i == 0 else " " + w
                yield "data: " + json.dumps({**base, "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}) + "\n\n"
            yield "data: " + json.dumps({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": usage}) + "\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")

    return JSONResponse({
        "id": rid,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
        }],
        "usage": usage,
    })
