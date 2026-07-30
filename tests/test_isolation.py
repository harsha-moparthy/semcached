"""Isolation: the cache must NEVER serve across tenant / system prompt /
model / version boundaries, even when the fake embedder reports perfect
similarity (identical topic => cosine 1.0). These tests prove segregation
is structural, not a lucky consequence of the threshold."""
from tests.conftest import chat

TOPIC = "what is the capital of France ~"


def test_same_everything_semantic_hit(client):
    r1 = chat(client, TOPIC + "one")
    assert r1.headers["X-Semcache-Status"] == "miss"
    r2 = chat(client, TOPIC + "two")
    assert r2.headers["X-Semcache-Status"] == "hit-semantic"
    assert float(r2.headers["X-Semcache-Similarity"]) > 0.99


def test_different_tenant_must_miss(client):
    chat(client, TOPIC + "one", tenant="alice")
    r = chat(client, TOPIC + "one", tenant="bob")  # byte-identical request!
    assert r.headers["X-Semcache-Status"] == "miss"


def test_different_system_prompt_must_miss(client):
    chat(client, TOPIC + "one", system="Answer in English.")
    r = chat(client, TOPIC + "two", system="Answer in French.")
    assert r.headers["X-Semcache-Status"] == "miss"


def test_different_model_must_miss(client):
    chat(client, TOPIC + "one", model="gpt-4o-mini")
    r = chat(client, TOPIC + "two", model="gpt-4o")
    assert r.headers["X-Semcache-Status"] == "miss"


def test_different_version_tag_must_miss(client):
    chat(client, TOPIC + "one", version="v1")
    r = chat(client, TOPIC + "one", version="v2")
    assert r.headers["X-Semcache-Status"] == "miss"


def test_different_conversation_history_must_miss(client):
    extra1 = {"messages": [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Context question A"},
        {"role": "assistant", "content": "Answer A"},
        {"role": "user", "content": TOPIC + "one"},
    ]}
    extra2 = {"messages": [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Context question B"},
        {"role": "assistant", "content": "Answer B"},
        {"role": "user", "content": TOPIC + "two"},
    ]}
    r1 = chat(client, "ignored", extra=extra1)
    assert r1.headers["X-Semcache-Status"] == "miss"
    r2 = chat(client, "ignored", extra=extra2)
    assert r2.headers["X-Semcache-Status"] == "miss"


def test_same_conversation_history_can_hit(client):
    history = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Context question A"},
        {"role": "assistant", "content": "Answer A"},
    ]
    chat(client, "ignored", extra={"messages": history + [
        {"role": "user", "content": TOPIC + "one"}]})
    r = chat(client, "ignored", extra={"messages": history + [
        {"role": "user", "content": TOPIC + "two"}]})
    assert r.headers["X-Semcache-Status"] == "hit-semantic"


def test_high_temperature_is_never_cached(client):
    r1 = chat(client, TOPIC + "one", temperature=0.9)
    r2 = chat(client, TOPIC + "one", temperature=0.9)
    assert r1.headers["X-Semcache-Status"] == "miss"
    assert r2.headers["X-Semcache-Status"] == "miss"
