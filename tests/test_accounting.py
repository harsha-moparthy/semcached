"""Cost accounting: hits credit exactly the stored upstream usage."""
from semcached import proxy as proxy_mod
from semcached.accounting import price_usage
from tests.conftest import chat

TOPIC = "what is a bloom filter ~"


def test_hit_credits_stored_usage(client):
    before = proxy_mod.ledger.snapshot()
    r1 = chat(client, TOPIC + "one")
    usage = r1.json()["usage"]
    chat(client, TOPIC + "two")   # semantic hit
    chat(client, TOPIC + "one")   # exact hit
    after = proxy_mod.ledger.snapshot()
    assert after["exact_hits"] - before["exact_hits"] == 1
    assert after["semantic_hits"] - before["semantic_hits"] == 1
    assert after["tokens_saved"] - before["tokens_saved"] == 2 * usage["total_tokens"]
    expected_usd = 2 * price_usage("gpt-4o-mini", usage)
    assert abs((after["usd_saved"] - before["usd_saved"]) - expected_usd) < 1e-9


def test_stats_endpoint_shape(client):
    chat(client, TOPIC + "one")
    s = client.get("/admin/stats").json()
    assert {"ledger", "store", "threshold"} <= set(s)
    assert s["ledger"]["requests"] >= 1
