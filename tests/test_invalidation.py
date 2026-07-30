"""TTL expiry, version-tag invalidation, and tenant flush."""
import time

from semcached import proxy as proxy_mod
from tests.conftest import chat

TOPIC = "how do I reverse a linked list ~"


def test_ttl_expiry(client, monkeypatch):
    chat(client, TOPIC + "one")
    r = chat(client, TOPIC + "one")
    assert r.headers["X-Semcache-Status"] == "hit-exact"
    # force-expire everything
    for e in proxy_mod.store._entries.values():
        e.expires_at = time.time() - 1
    # the semantic index must not serve the expired entry either
    r = chat(client, TOPIC + "two")
    assert r.headers["X-Semcache-Status"] == "miss"
    # "one" may semantic-hit the FRESH "two" entry (correct), but the
    # expired exact entry for "one" must be unreachable
    r = chat(client, TOPIC + "one")
    assert r.headers["X-Semcache-Status"] != "hit-exact"


def test_purge_expired_endpoint(client):
    chat(client, TOPIC + "one")
    for e in proxy_mod.store._entries.values():
        e.expires_at = time.time() - 1
    purged = client.post("/admin/purge-expired").json()["purged"]
    assert purged >= 1
    assert proxy_mod.store.stats()["entries"] == 0


def test_version_bump_invalidates(client):
    chat(client, TOPIC + "one", version="prompt-v1")
    r = chat(client, TOPIC + "one", version="prompt-v2")
    assert r.headers["X-Semcache-Status"] == "miss"
    # old version still hits for old-version callers until TTL
    r = chat(client, TOPIC + "one", version="prompt-v1")
    assert r.headers["X-Semcache-Status"] == "hit-exact"


def test_flush_tenant_only_touches_that_tenant(client):
    chat(client, TOPIC + "one", tenant="alice")
    chat(client, TOPIC + "one", tenant="bob")
    n = client.post("/admin/flush", params={"tenant": "alice"}).json()["flushed"]
    assert n == 1
    assert chat(client, TOPIC + "one", tenant="alice").headers["X-Semcache-Status"] == "miss"
    assert chat(client, TOPIC + "one", tenant="bob").headers["X-Semcache-Status"] == "hit-exact"
