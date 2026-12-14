"""Collect the latest result per experiment and split into one comparison table.

Writes evals/results/SUMMARY-<split>.md: retrieval metrics per experiment, generation
metrics where a full run exists, and the latest cold-latency table (evals/latency.py).
Per-experiment retrieval timings are not shown: they depend on what the rerank and
embedding caches already held, so only the cold measurement is comparable.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RETRIEVAL = ["recall@5", "recall@10", "recall@20", "mrr", "ndcg@10"]
GENERATION = ["correctness", "completeness", "benchmark_score", "faithfulness"]
# Settings that change what is retrieved; judge or generator changes do not.
RETRIEVAL_KEYS = ["corpus_config", "chunker", "embedder", "sparse", "retriever"]


def runs(results: Path, split: str, mode: str) -> dict[str, list[dict]]:
    """All reports per experiment, oldest first (file names sort by timestamp)."""
    found: dict[str, list[dict]] = {}
    for path in sorted(results.glob(f"*/{split}-{mode}-*.json")):
        report = json.loads(path.read_text())
        found.setdefault(report["experiment"], []).append(report)
    return found


def retrieval_setup(report: dict) -> dict:
    cfg = report["config"]
    setup = {k: cfg.get(k) for k in RETRIEVAL_KEYS}
    rr = setup["retriever"]
    # k only sets how many chunks reach the generator; retrieval metrics use their own ks.
    setup["retriever"] = {k: v for k, v in rr.items() if k != "k"}
    return setup


def describe(cfg: dict) -> str:
    r = cfg["retriever"]
    parts = [cfg["chunker"]["strategy"] + ("+header" if cfg["chunker"].get("header") else "")]
    parts.append(cfg["embedder"]["short_name"])
    parts.append(r["mode"] + (" exact" if r.get("dense_exact") and r["mode"] != "bm25" else ""))
    if r.get("rerank"):
        parts.append(f"rerank {r['rerank']['model'].split('/')[-1]} @{r['rerank']['depth']}")
    parts.append(f"k={r['k']}")
    return " · ".join(parts)


def fmt(v) -> str:
    return "–" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("evals/results"))
    parser.add_argument("--split", default="dev")
    args = parser.parse_args()

    retrieval = runs(args.results, args.split, "retrieval")
    full = runs(args.results, args.split, "full")
    cols = RETRIEVAL + GENERATION + ["answer_ms_p50", "prompt_tokens_mean"]
    lines = [
        f"# Experiments · {args.split}",
        "",
        "| experiment | setup | " + " | ".join(cols) + " |",
        "|---|---|" + "---|" * len(cols),
    ]
    notes = []
    for name in sorted(set(retrieval) | set(full)):
        last_full = full[name][-1] if name in full else None
        rep = last_full or retrieval[name][-1]
        label = name
        if last_full and name in retrieval:
            if retrieval_setup(last_full) != retrieval_setup(retrieval[name][-1]):
                label = f"{name} †"
                notes.append(
                    f"† {name}: generation columns come from a full run whose retrieval setup "
                    "differs from the retrieval-only run; rerun the full eval to align them."
                )
        row = {**(retrieval[name][-1] if name in retrieval else rep)["retrieval"]}
        if last_full:
            row |= last_full["generation"]
            row["prompt_tokens_mean"] = last_full["system"].get("prompt_tokens_mean")
            # Latest full run that generated answers rather than reading them from cache.
            fresh = [r for r in full[name] if r["system"].get("n_uncached_answers")]
            if fresh:
                row["answer_ms_p50"] = fresh[-1]["system"].get("answer_ms_p50")
        cells = " | ".join(fmt(row.get(c)) for c in cols)
        lines.append(f"| {label} | {describe(rep['config'])} | {cells} |")
    lines += [
        "",
        "answer_ms_p50: generation latency from the latest run with uncached answers; "
        "it excludes cold reranking (see below).",
    ]
    lines += [""] + notes if notes else []
    latency = sorted((args.results / "latency").glob(f"{args.split}-latency-*.md"))
    if latency:
        lines += ["", "#" + latency[-1].read_text().strip()]
    out = args.results / f"SUMMARY-{args.split}.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
