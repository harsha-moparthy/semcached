"""Render the trade-off curve from results/sweep.json."""
from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = pathlib.Path(__file__).resolve().parent.parent / "results"


def main() -> None:
    rows = json.load(open(RESULTS / "sweep.json"))
    thr = [r["threshold"] for r in rows]
    hit = [100 * r["semantic_hit_rate"] for r in rows]
    overall = [100 * r["overall_hit_rate"] for r in rows]
    wrong = [100 * r["wrong_hit_rate_of_hits"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    ax1.plot(wrong, hit, "o-", color="#2563eb")
    for r in rows:
        if r["threshold"] in (0.80, 0.86, 0.90, 0.92, 0.94, 0.97, 0.99):
            ax1.annotate(f'{r["threshold"]:.2f}',
                         (100 * r["wrong_hit_rate_of_hits"], 100 * r["semantic_hit_rate"]),
                         textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax1.set_xlabel("wrong-hit rate among semantic hits (%)")
    ax1.set_ylabel("semantic hit rate (% of traffic)")
    ax1.set_title("Hit rate vs wrong-hit rate (threshold annotated)")
    ax1.grid(alpha=0.3)

    ax2.plot(thr, overall, "o-", label="overall hit rate", color="#16a34a")
    ax2.plot(thr, hit, "o-", label="semantic hit rate", color="#2563eb")
    ax2.plot(thr, wrong, "o-", label="wrong-hit rate (of hits)", color="#dc2626")
    ax2.set_xlabel("cosine similarity threshold")
    ax2.set_ylabel("%")
    ax2.set_title("Rates vs threshold")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    out = RESULTS / "tradeoff_curve.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
