"""Collect the latest result per experiment and split into one comparison table.

Writes evals/results/SUMMARY-<split>.md: retrieval metrics, plus generation metrics and
latency where a full run exists.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RETRIEVAL = ["recall@5", "recall@10", "recall@20", "mrr", "ndcg@10"]
GENERATION = ["correctness", "completeness", "benchmark_score", "faithfulness"]


def latest(results: Path, split: str, mode: str) -> dict[str, dict]:
    found: dict[str, dict] = {}
    for path in sorted(results.glob(f"*/{split}-{mode}-*.json")):
        report = json.loads(path.read_text())
        found[report["experiment"]] = report  # sorted by timestamp, so the last one wins
    return found


def describe(cfg: dict) -> str:
    r = cfg["retriever"]
    parts = [cfg["chunker"]["strategy"] + ("+header" if cfg["chunker"].get("header") else "")]
    parts.append(cfg["embedder"]["short_name"])
    parts.append(r["mode"] + (" exact" if r.get("dense_exact") and r["mode"] != "bm25" else ""))
    if r.get("rerank"):
        parts.append(f"rerank {r['rerank']['model'].split('/')[-1]} @{r['rerank']['depth']}")
    return " · ".join(parts)


def fmt(v) -> str:
    return "–" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("evals/results"))
    parser.add_argument("--split", default="dev")
    args = parser.parse_args()

    retrieval = latest(args.results, args.split, "retrieval")
    full = latest(args.results, args.split, "full")
    names = sorted(set(retrieval) | set(full))
    cols = RETRIEVAL + ["retrieve_ms_p50"] + GENERATION + ["answer_ms_p50"]
    lines = [
        f"# Experiments · {args.split}",
        "",
        "| experiment | setup | " + " | ".join(cols) + " |",
        "|---|---|" + "---|" * len(cols),
    ]
    notes = []
    for name in names:
        rep = full.get(name) or retrieval[name]
        label = name
        if name in full and name in retrieval:
            a = {k: v for k, v in full[name]["config"].items() if k != "eval"}
            b = {k: v for k, v in retrieval[name]["config"].items() if k != "eval"}
            if a != b:
                label = f"{name} †"
                notes.append(
                    f"† {name}: generation columns come from an earlier full run whose config "
                    "differs from the retrieval run; rerun `make eval` to align them."
                )
        ret = (retrieval.get(name) or rep)["retrieval"]
        row = {**ret, **rep.get("generation", {}), **rep["system"]}
        if name in retrieval:
            row["retrieve_ms_p50"] = retrieval[name]["system"]["retrieve_ms_p50"]
        cells = " | ".join(fmt(row.get(c)) for c in cols)
        lines.append(f"| {label} | {describe(rep['config'])} | {cells} |")
    lines += [""] + notes if notes else []
    out = args.results / f"SUMMARY-{args.split}.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
