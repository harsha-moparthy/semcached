# semcached

**A semantic caching proxy for LLM APIs that treats the wrong-hit rate as a
first-class, measured number — and makes cross-tenant / cross-prompt cache
pollution structurally impossible rather than merely unlikely.**

## Why this project exists

LLM calls are expensive and much real traffic is near-duplicate: the same
question phrased slightly differently. Caching by *meaning* (embedding
similarity) instead of exact bytes can cut real bills substantially — this is
what Portkey, LiteLLM, Helicone, and Cloudflare's AI Gateway all ship. The
catch is that a wrong semantic hit silently serves someone an answer to a
*different* question. The engineering problem is not the cache; it is the
correctness accounting around the cache.

## The credibility problem this design solves

Any semantic cache can advertise a hit rate. The two questions a reader should
ask are *how many of those hits were wrong* and *what stops a hit from crossing
a tenant or prompt boundary*. Both get first-class answers here:

**1. The wrong-hit rate is measured against human labels, not asserted.**
Replay traffic is built from the Quora Question Pairs dataset, where humans
labeled whether two questions mean the same thing. Duplicate clusters are the
connected components over `is_duplicate=1` edges; `is_duplicate=0` pairs are
kept in the traffic as *hard negatives* — lexically close, semantically
different, exactly the pairs that punish a loose threshold. A semantic hit is
counted **wrong** iff the matched cached question lives in a different cluster
than the incoming one. No LLM judge, no self-grading.

**2. Isolation is structural, not a property of the threshold.** The semantic
index is partitioned by `(tenant, cache-version, model, sampling params,
hash of the full conversation context)`. Similarity search never crosses a
partition. A byte-identical question under a different system prompt, model,
tenant, or version tag *cannot* be served from the wrong bucket even at
threshold 0 — and the test suite proves it with a deliberately over-eager fake
embedder that reports cosine 1.0 for every paraphrase pair.

## Architecture

```
client ──► semcached proxy ──► upstream (OpenAI-compatible)
              │
              ├─ policy gate     temperature > 0.3 ⇒ pass-through (caller
              │                  asked for variety; caching would be a bug)
              ├─ tier 1: exact   SHA-256 of the normalized request
              │                  (unicode NFKC, whitespace, key order,
              │                  float noise — tenant+version hashed in)
              ├─ tier 2: semantic
              │                  bge-small-en-v1.5 (ONNX, CPU) embedding of
              │                  the FINAL user message; brute-force cosine
              │                  inside the partition only
              └─ miss: forward   cache successful responses; streaming
                                 responses are teed to the client while
                                 being assembled for the cache
```

Design decisions worth defending:

- **Semantic matching applies only to the final user message.** All preceding
  turns (system prompt, tools, prior conversation) are hashed into the
  partition key, so they must match *exactly*. Cross-conversation semantic
  matching is where wrong hits explode; this draws the line explicitly.
- **Brute-force cosine, not ANN.** Partitions are small by construction. The
  threshold is the correctness knob, and approximate search would stack
  unmeasured recall error on top of it.
- **Requests with temperature > 0.3 are never cached, in either direction.**
  Serving a cached sample to a caller who asked for a high-entropy
  distribution is a correctness bug, not a savings.
- **Savings are credited from upstream-reported usage**, stored per entry at
  creation time — no token-count heuristics in the accounting path.
- **Streamed and non-streamed requests share one cache entry.** A stream miss
  is assembled and cached on clean `finish_reason: stop` only; a hit can be
  re-served as OpenAI-style SSE chunks with usage in the final chunk.

## Measured results (QQP replay, 3,658 requests, 2,098 clusters)

Offline sweep across 15 thresholds (`results/sweep.json`), rendered in
`results/tradeoff_curve.png`:

| threshold | semantic hit rate | overall hit rate | wrong hits / semantic hits |
|-----------|------------------:|-----------------:|---------------------------:|
| 0.80      | 39.4%             | 48.4%            | 20.7%                       |
| 0.86      | 33.4%             | 43.0%            | 13.8%                       |
| 0.90      | 26.7%             | 36.8%            | 8.7%                        |
| **0.92**  | **22.4%**         | **33.1%**        | **6.0%**                    |
| 0.95      | 14.7%             | 26.3%            | 3.5%                        |
| 0.97      | 9.7%              | 21.8%            | 1.7%                        |
| 0.99      | 3.9%              | 16.6%            | 0.7%                        |

There is no free lunch and the curve says so out loud: on this workload you
buy hit rate with wrong answers. 0.92 is the shipped default; a customer-facing
product should probably run 0.95–0.97 and take the smaller savings.

**Live replay through the real HTTP proxy at 0.92** (`results/live_replay.json`)
reproduced the offline simulation *exactly* — 393 exact hits, 818 semantic
hits (49 wrong), 2,447 misses, 0 upstream errors — which is the point of
sharing one store/embedder implementation between the proxy and the simulator.

| outcome        | p50     | p95     |
|----------------|--------:|--------:|
| exact hit      | 1.4 ms  | 3.0 ms  |
| semantic hit   | 7.3 ms  | 11.8 ms |
| miss (forward) | 133.6 ms| 140.7 ms|

Cost accounting on the replay (gpt-4o-mini list prices, usage as reported by
the upstream): **$0.0451 saved on $0.1391 of would-be spend — a 32.4% cost
reduction**, with every credited token traceable to a stored upstream usage
record.

What the wrong hits look like (why the threshold cannot save you alone):
`"What are the differences between a girl and a lady?"` matched a
different-cluster neighbour at 0.9485; embeddings simply cannot distinguish
some question pairs that humans labeled as different. That is the honest
argument for the strict-threshold end of the curve — and for measuring.

Caveats stated plainly: QQP labels are noisy (some "wrong" hits are
arguably fine answers and vice versa); the mock upstream's 120 ms latency is
simulated; prompt-token savings on a semantic hit are approximated by the
stored entry's usage (bounded by paraphrase length differences).

## Run it

```bash
uv sync
uv run pytest                 # 24 tests, offline, no model download
bash scripts/run_all.sh       # traffic -> sweep -> live replay -> plots
```

The pipeline downloads QQP (58 MB) and the bge-small ONNX model (~130 MB) on
first run, spins up the mock upstream (`:9200`) and the proxy (`:9100`), and
writes everything under `results/`. No API keys required anywhere.

Point it at a real backend by setting `SEMCACHED_UPSTREAM` to any
OpenAI-compatible base URL:

```bash
SEMCACHED_UPSTREAM=https://api.openai.com \
SEMCACHED_THRESHOLD=0.95 \
uv run uvicorn semcached.proxy:app --port 9100
```

Client contract: send normal chat-completion requests, plus optional headers
`X-Tenant`, `X-Cache-Version` (bump to invalidate after a prompt change),
`X-Semcache-Bypass: 1`. Responses carry `X-Semcache-Status`
(`hit-exact | hit-semantic | miss`), `X-Semcache-Similarity`, and
`X-Semcache-Matched-Tag`. Admin: `GET /admin/stats`,
`POST /admin/flush[?tenant=]`, `POST /admin/purge-expired`.

## Repository map

```
semcached/          the proxy: normalize.py (keys), store.py (two tiers),
                    embedder.py, accounting.py, proxy.py (FastAPI app)
mock_upstream/      deterministic OpenAI-compatible upstream (SSE + usage)
replay/             build_traffic.py (QQP), sweep.py, run_live.py, plot.py
tests/              isolation / normalization / invalidation / streaming /
                    accounting suites (fake embedder, in-process upstream)
results/            sweep.json, live_replay.json, tradeoff_curve.png
```

## Known limitations

- In-memory store only; a production deployment wants Redis/SQLite behind the
  same `CacheStore` interface, plus single-flight de-duplication of
  concurrent identical misses.
- Eviction is oldest-first at a max-entry cap; no LRU or size accounting.
- Tool-calling responses are cached like text; function-call arguments would
  deserve their own equivalence rules before caching them semantically.
