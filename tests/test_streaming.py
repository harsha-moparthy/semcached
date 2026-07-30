"""Streaming: pass-through on miss (and cached afterwards), SSE re-serve on hit."""
import json

from tests.conftest import chat

TOPIC = "explain the CAP theorem ~"


def _collect_sse(resp):
    frames = []
    for line in resp.iter_lines():
        if line.startswith("data: "):
            frames.append(line[6:])
    return frames


def test_stream_miss_then_nonstream_hit(client):
    r = chat(client, TOPIC + "one", stream=True)
    assert r.headers["X-Semcache-Status"] == "miss"
    frames = _collect_sse(r)
    assert frames[-1] == "[DONE]"
    content = "".join(
        json.loads(f)["choices"][0]["delta"].get("content", "")
        for f in frames[:-1] if json.loads(f).get("choices")
    )
    assert "mock-" in content
    # assembled stream must now be cached
    r2 = chat(client, TOPIC + "one")
    assert r2.headers["X-Semcache-Status"] == "hit-exact"
    assert r2.json()["choices"][0]["message"]["content"] == content
    assert r2.json()["usage"]["total_tokens"] > 0


def test_nonstream_miss_then_stream_hit(client):
    r1 = chat(client, TOPIC + "one")
    assert r1.headers["X-Semcache-Status"] == "miss"
    body = r1.json()
    r2 = chat(client, TOPIC + "two", stream=True)
    assert r2.headers["X-Semcache-Status"] == "hit-semantic"
    frames = _collect_sse(r2)
    assert frames[-1] == "[DONE]"
    parsed = [json.loads(f) for f in frames[:-1]]
    content = "".join(p["choices"][0]["delta"].get("content", "") for p in parsed)
    assert content == body["choices"][0]["message"]["content"]
    # final chunk carries finish_reason and usage, like include_usage
    assert parsed[-1]["choices"][0]["finish_reason"] == "stop"
    assert parsed[-1]["usage"]["total_tokens"] > 0
