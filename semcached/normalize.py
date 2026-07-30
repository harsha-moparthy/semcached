"""Request normalization and the exact-tier cache key.

The exact tier must hit when two requests would *provably* produce the same
distribution of upstream answers, and must never conflate requests that could
differ. Normalization therefore only removes byte-level noise that the model
never sees semantically differently (unicode normal form, whitespace runs,
JSON key order) and keeps everything that changes model behaviour (model name,
every message, temperature, tools, response_format).
"""
from __future__ import annotations

import hashlib
import json
import unicodedata
from typing import Any

# Fields of a chat-completions request that affect the answer. Anything not
# listed (e.g. `stream`, `user`, request ids) is excluded from the key: a
# streamed and a non-streamed request for the same prompt share one entry.
_SEMANTIC_FIELDS = (
    "model",
    "messages",
    "temperature",
    "top_p",
    "max_tokens",
    "tools",
    "tool_choice",
    "response_format",
    "seed",
    "stop",
    "n",
    "logit_bias",
    "presence_penalty",
    "frequency_penalty",
)


def normalize_text(text: str) -> str:
    """Unicode NFKC + collapse whitespace runs + strip. Nothing more.

    Deliberately does NOT lowercase or strip punctuation: "What is X?" and
    "what is x" may legitimately elicit different answers, and conflating them
    is the semantic tier's job, where the risk is measured.
    """
    text = unicodedata.normalize("NFKC", text)
    return " ".join(text.split())


def _normalize_content(content: Any) -> Any:
    if isinstance(content, str):
        return normalize_text(content)
    if isinstance(content, list):  # multimodal parts
        out = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                part = {**part, "text": normalize_text(part.get("text", ""))}
            out.append(part)
        return out
    return content


def normalize_messages(messages: list[dict]) -> list[dict]:
    norm = []
    for m in messages:
        entry: dict[str, Any] = {
            "role": m.get("role"),
            "content": _normalize_content(m.get("content")),
        }
        # tool calls / names are part of meaning
        for k in ("name", "tool_calls", "tool_call_id"):
            if k in m:
                entry[k] = m[k]
        norm.append(entry)
    return norm


def canonical_request(body: dict) -> dict:
    """The canonicalized view of a request used for exact-key hashing."""
    canon: dict[str, Any] = {}
    for field in _SEMANTIC_FIELDS:
        if field not in body or body[field] is None:
            continue
        value = body[field]
        if field == "messages":
            value = normalize_messages(value)
        elif field == "temperature" and isinstance(value, (int, float)):
            # 0.70000001 and 0.7 are the same request
            value = round(float(value), 4)
        canon[field] = value
    return canon


def _digest(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def exact_key(tenant: str, version: str, body: dict) -> str:
    """Exact-tier key: tenant and version are hashed IN, so cross-tenant or
    cross-version exact collisions are impossible by construction."""
    return _digest({"tenant": tenant, "version": version, "req": canonical_request(body)})


def split_conversation(body: dict) -> tuple[list[dict], str]:
    """Split a request into (context, final_user_text).

    The semantic tier only matches on the FINAL user message; every preceding
    turn (system prompt, tools, prior conversation) is context and is hashed
    into the partition key. Two requests can only be semantic neighbours if
    their entire context is byte-identical after normalization.
    """
    messages = normalize_messages(body.get("messages", []))
    if not messages or messages[-1]["role"] != "user":
        return messages, ""
    final = messages[-1]
    content = final["content"]
    if isinstance(content, list):
        text = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    else:
        text = content or ""
    return messages[:-1], text


def partition_key(tenant: str, version: str, body: dict) -> str:
    """Partition for the semantic tier.

    tenant | version | model | sampling params | full context hash.
    Semantic search never crosses a partition boundary, so a same-words
    question under a different system prompt, model, tenant, or version tag
    CANNOT be served from the wrong bucket -- isolation is structural, not a
    property of the similarity threshold.
    """
    canon = canonical_request(body)
    context, _ = split_conversation(body)
    return _digest(
        {
            "tenant": tenant,
            "version": version,
            "model": canon.get("model"),
            "sampling": {
                k: canon.get(k)
                for k in ("temperature", "top_p", "max_tokens", "tools", "tool_choice",
                           "response_format", "seed", "stop")
                if k in canon
            },
            "context": context,
        }
    )
