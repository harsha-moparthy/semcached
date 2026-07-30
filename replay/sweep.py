"""Offline threshold sweep: the hit-rate / wrong-hit-rate trade-off curve.

Replays data/traffic.jsonl through the SAME cache logic the proxy uses
(store.CacheStore + the same embedder), once per threshold. The cache is
threshold-dependent -- a request served from cache is never inserted -- so
each threshold gets its own full sequential simulation rather than a shortcut
over precomputed neighbour lists.

Ground truth: a semantic hit is WRONG iff the matched entry's cluster
differs from the incoming request's cluster (QQP human labels).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from semcached import embedder  # noqa: E402
from semcached.normalize import normalize_text  # noqa: E402

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
RESULTS = pathlib.Path(__file__).resolve().parent.parent / "results"


def simulate(requests: list[dict], vecs: np.ndarray, threshold: float) -> dict:
    cached_vecs: list[np.ndarray] = []
    cached_meta: list[dict] = []          # {cluster, qid}
    exact: dict[str, int] = {}            # normalized text -> cached index
    n_exact = n_sem = n_wrong = n_miss = 0
    mat = None
    for i, req in enumerate(requests):
        key = normalize_text(req["text"])
        if key in exact:
            n_exact += 1
            continue
        if cached_vecs:
            if mat is None or mat.shape[0] != len(cached_vecs):
                mat = np.vstack(cached_vecs)
            sims = mat @ vecs[i]
            j = int(np.argmax(sims))
            if float(sims[j]) >= threshold:
                n_sem += 1
                if cached_meta[j]["cluster"] != req["cluster"]:
                    n_wrong += 1
                continue
        n_miss += 1
        exact[key] = len(cached_vecs)
        cached_vecs.append(vecs[i])
        cached_meta.append({"cluster": req["cluster"], "qid": req["qid"]})
        mat = None
    total = len(requests)
    return {
        "threshold": threshold,
        "requests": total,
        "exact_hits": n_exact,
        "semantic_hits": n_sem,
        "wrong_hits": n_wrong,
        "misses": n_miss,
        "semantic_hit_rate": n_sem / total,
        "overall_hit_rate": (n_exact + n_sem) / total,
        "wrong_hit_rate_of_hits": n_wrong / n_sem if n_sem else 0.0,
        "wrong_hit_rate_of_traffic": n_wrong / total,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--thresholds", type=str,
                    default="0.80,0.82,0.84,0.86,0.88,0.90,0.91,0.92,0.93,0.94,0.95,0.96,0.97,0.98,0.99")
    args = ap.parse_args()
    thresholds = [float(t) for t in args.thresholds.split(",")]

    requests = [json.loads(l) for l in open(DATA / "traffic.jsonl", encoding="utf-8")]
    texts = [normalize_text(r["text"]) for r in requests]
    print(f"embedding {len(texts)} requests ...", file=sys.stderr)
    t0 = time.time()
    vecs = embedder.embed(texts)
    print(f"embedded in {time.time()-t0:.1f}s", file=sys.stderr)

    rows = []
    for t in thresholds:
        row = simulate(requests, vecs, t)
        rows.append(row)
        print(json.dumps(row))

    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "sweep.json", "w") as f:
        json.dump(rows, f, indent=2)
    print(f"wrote {RESULTS/'sweep.json'}", file=sys.stderr)


if __name__ == "__main__":
    main()
