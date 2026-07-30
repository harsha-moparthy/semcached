"""Build replay traffic from the Quora Question Pairs dataset.

Why QQP: it is real user traffic (questions people actually asked) with
HUMAN LABELS for whether two questions mean the same thing. That gives a
ground-truth wrong-hit measurement -- a semantic cache hit is *wrong* iff
the matched question lives in a different duplicate-cluster -- which is far
stronger evidence than judging equivalence with another LLM.

Construction:
  * duplicate clusters = connected components over is_duplicate=1 edges
  * positive traffic  = up to 3 paraphrases from each sampled cluster
  * hard negatives    = is_duplicate=0 pairs (lexically close, semantically
    different -- exactly the pairs that punish a loose threshold)
  * exact resends     = a fraction of requests duplicated verbatim
Output: data/traffic.jsonl with {qid, cluster, text} per line, shuffled.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import pathlib
import random
import sys
import urllib.request

QQP_URL = "https://qim.fs.quoracdn.net/quora_duplicate_questions.tsv"
DATA = pathlib.Path(__file__).resolve().parent.parent / "data"


class DSU:
    def __init__(self):
        self.parent: dict[int, int] = {}

    def find(self, x: int) -> int:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def download(path: pathlib.Path) -> None:
    print(f"downloading QQP -> {path} ...", file=sys.stderr)
    # the CDN 403s the default urllib user-agent
    req = urllib.request.Request(QQP_URL, headers={"User-Agent": "curl/8.4.0"})
    with urllib.request.urlopen(req) as resp, open(path, "wb") as out:
        while chunk := resp.read(1 << 20):
            out.write(chunk)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clusters", type=int, default=900, help="duplicate clusters to sample")
    ap.add_argument("--negatives", type=int, default=600, help="hard-negative pairs")
    ap.add_argument("--resend-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    DATA.mkdir(exist_ok=True)
    tsv = DATA / "quora_duplicate_questions.tsv"
    if not tsv.exists():
        download(tsv)

    texts: dict[int, str] = {}
    dsu = DSU()
    neg_pairs: list[tuple[int, int]] = []
    csv.field_size_limit(10_000_000)
    with open(tsv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            try:
                q1, q2 = int(row["qid1"]), int(row["qid2"])
                dup = row["is_duplicate"] == "1"
            except (ValueError, KeyError, TypeError):
                continue
            t1 = (row["question1"] or "").strip()
            t2 = (row["question2"] or "").strip()
            if not t1 or not t2:
                continue
            texts[q1] = t1
            texts[q2] = t2
            if dup:
                dsu.union(q1, q2)
            else:
                neg_pairs.append((q1, q2))

    clusters: dict[int, list[int]] = collections.defaultdict(list)
    for qid in texts:
        clusters[dsu.find(qid)].append(qid)

    # positive clusters: >=2 DISTINCT question texts
    positive = [
        (root, members) for root, members in clusters.items()
        if len({texts[m] for m in members}) >= 2
    ]
    rng.shuffle(positive)
    positive = positive[: args.clusters]

    requests: list[dict] = []
    for root, members in positive:
        uniq: dict[str, int] = {}
        for m in members:
            uniq.setdefault(texts[m], m)
        sample = rng.sample(list(uniq.values()), min(3, len(uniq)))
        for qid in sample:
            requests.append({"qid": qid, "cluster": f"c{dsu.find(qid)}", "text": texts[qid]})

    # hard negatives: both sides in different clusters (transitively)
    rng.shuffle(neg_pairs)
    used = 0
    for q1, q2 in neg_pairs:
        if used >= args.negatives:
            break
        if dsu.find(q1) == dsu.find(q2):
            continue  # transitively duplicates despite this pair's 0-label
        for qid in (q1, q2):
            requests.append({"qid": qid, "cluster": f"c{dsu.find(qid)}", "text": texts[qid]})
        used += 1

    # exact resends
    resends = rng.sample(requests, int(len(requests) * args.resend_frac))
    requests.extend(dict(r) for r in resends)
    rng.shuffle(requests)

    out = DATA / "traffic.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in requests:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_clusters = len({r["cluster"] for r in requests})
    print(f"wrote {len(requests)} requests over {n_clusters} clusters -> {out}")


if __name__ == "__main__":
    main()
