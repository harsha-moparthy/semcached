"""End-to-end replay through the running proxy (HTTP), at one threshold.

Validates that the real serving path (FastAPI + httpx + SSE + accounting)
reproduces the offline simulation, and adds what the simulation cannot
measure: latency by outcome and dollar accounting from /admin/stats.

Assumes mock upstream on :9200 and proxy on :9100 (scripts/run_all.sh
orchestrates this). Every request carries X-Request-Tag = "qid:cluster" so
wrong hits are identified from the X-Semcache-Matched-Tag response header.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys
import time

import httpx

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
RESULTS = pathlib.Path(__file__).resolve().parent.parent / "results"


def pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy", default="http://127.0.0.1:9100")
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--stream-every", type=int, default=7,
                    help="send every Nth request as a streaming request")
    args = ap.parse_args()

    requests = [json.loads(l) for l in open(DATA / "traffic.jsonl", encoding="utf-8")]
    if args.limit:
        requests = requests[: args.limit]

    client = httpx.Client(base_url=args.proxy, timeout=120.0)
    client.post("/admin/flush")

    lat: dict[str, list[float]] = {"hit-exact": [], "hit-semantic": [], "miss": []}
    n_wrong = 0
    wrong_examples = []
    statuses: dict[str, int] = {}

    t_start = time.time()
    for i, req in enumerate(requests):
        stream = args.stream_every and (i % args.stream_every == 0)
        body = {
            "model": "gpt-4o-mini",
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": "You answer questions concisely."},
                {"role": "user", "content": req["text"]},
            ],
            "stream": stream,
        }
        headers = {"X-Tenant": "replay", "X-Request-Tag": f"{req['qid']}:{req['cluster']}"}
        t0 = time.perf_counter()
        if stream:
            with client.stream("POST", "/v1/chat/completions", json=body, headers=headers) as r:
                status = r.headers.get("X-Semcache-Status", "?")
                matched = r.headers.get("X-Semcache-Matched-Tag", "")
                for _ in r.iter_lines():
                    pass
        else:
            r = client.post("/v1/chat/completions", json=body, headers=headers)
            status = r.headers.get("X-Semcache-Status", "?")
            matched = r.headers.get("X-Semcache-Matched-Tag", "")
        ms = (time.perf_counter() - t0) * 1000
        statuses[status] = statuses.get(status, 0) + 1
        lat.setdefault(status, []).append(ms)
        if status == "hit-semantic" and matched:
            src_cluster = matched.split(":", 1)[1]
            if src_cluster != req["cluster"]:
                n_wrong += 1
                if len(wrong_examples) < 25:
                    wrong_examples.append({
                        "query": req["text"], "query_cluster": req["cluster"],
                        "matched_tag": matched,
                        "similarity": r.headers.get("X-Semcache-Similarity"),
                    })
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(requests)}", file=sys.stderr)
    wall = time.time() - t_start

    stats = client.get("/admin/stats").json()
    n = len(requests)
    sem = statuses.get("hit-semantic", 0)
    report = {
        "requests": n,
        "wall_seconds": round(wall, 1),
        "statuses": statuses,
        "overall_hit_rate": (statuses.get("hit-exact", 0) + sem) / n,
        "semantic_hit_rate": sem / n,
        "wrong_hits": n_wrong,
        "wrong_hit_rate_of_semantic_hits": n_wrong / sem if sem else 0.0,
        "wrong_hit_rate_of_traffic": n_wrong / n,
        "latency_ms": {
            k: {"p50": round(pct(v, 50), 1), "p95": round(pct(v, 95), 1),
                "mean": round(statistics.mean(v), 1) if v else 0.0, "n": len(v)}
            for k, v in lat.items() if v
        },
        "proxy_stats": stats,
        "wrong_hit_examples": wrong_examples,
    }
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "live_replay.json", "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "wrong_hit_examples"}, indent=2))
    print(f"wrote {RESULTS/'live_replay.json'}", file=sys.stderr)


if __name__ == "__main__":
    main()
