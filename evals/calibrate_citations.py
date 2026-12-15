"""Calibrate the citation judge against hand grades, one (claim, cited passage) pair per row.

export: sample pairs from a cited full-run result into a CSV, balanced between pairs the judge
        called relevant and not relevant, so both error directions are measured.
agree:  compare your grades with the judge: percent agreement and Cohen's kappa.
rejudge: re-run the current citation judge on just the graded answers, then compare. A quick
        check of a judge change before re-judging a whole run.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from entsearch.config import ExperimentConfig
from entsearch.eval.judge import judge_citations
from entsearch.eval.metrics import cohen_kappa
from entsearch.generate.llm import OllamaChat
from entsearch.models import Chunk, Claim, RetrievedChunk

FIELDS = ["question_id", "claim_no", "passage_no", "claim", "passage", "your_relevant"]


def load_chunks(collection: str, ids: set[str], chunks_dir: Path) -> dict[str, dict]:
    found = {}
    with (chunks_dir / f"{collection}.jsonl").open() as fh:
        for line in fh:
            c = json.loads(line)
            if c["chunk_id"] in ids:
                found[c["chunk_id"]] = c
    return found


def chunk_texts(collection: str, ids: set[str], chunks_dir: Path) -> dict[str, str]:
    return {k: c["text"] for k, c in load_chunks(collection, ids, chunks_dir).items()}


def pairs(report: dict) -> list[dict]:
    out = []
    for r in report["records"]:
        if r["correct"] is None:
            continue
        for ci, (claim, flags) in enumerate(
            zip(r["claims"], r["citations_relevant"], strict=True), 1
        ):
            for n, relevant in zip(claim["citations"], flags, strict=True):
                out.append(
                    {
                        "question_id": r["question_id"],
                        "claim_no": ci,
                        "passage_no": n,
                        "claim": claim["text"],
                        "chunk_id": r["context_chunk_ids"][n - 1],
                        "judge_relevant": relevant,
                    }
                )
    return out


def export(result: Path, out: Path, n: int, seed: int, chunks_dir: Path) -> None:
    report = json.loads(result.read_text())
    every = pairs(report)
    rng = random.Random(seed)
    yes = [p for p in every if p["judge_relevant"]]
    no = [p for p in every if not p["judge_relevant"]]
    take_no = min(len(no), n // 2)
    picked = rng.sample(no, take_no) + rng.sample(yes, min(len(yes), n - take_no))
    rng.shuffle(picked)
    texts = chunk_texts(report["collection"], {p["chunk_id"] for p in picked}, chunks_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for p in picked:
            row = {k: p[k] for k in FIELDS if k in p}
            writer.writerow(row | {"passage": texts[p["chunk_id"]], "your_relevant": ""})
    print(f"wrote {len(picked)} pairs to {out} (from {len(every)} cited pairs)")
    print("Fill your_relevant with y/n: does the passage support at least part of the claim?")


def yes(value: str) -> bool:
    return value.strip().lower() in {"y", "yes", "1", "true"}


def agree(grades: Path, result: Path, report: dict | None = None) -> None:
    judge = {
        (p["question_id"], p["claim_no"], p["passage_no"]): p["judge_relevant"]
        for p in pairs(report or json.loads(result.read_text()))
    }
    rows = [r for r in csv.DictReader(grades.open()) if r["your_relevant"].strip()]
    if not rows:
        raise SystemExit("no graded rows: fill in your_relevant first")
    mine = [yes(r["your_relevant"]) for r in rows]
    theirs = [judge[(r["question_id"], int(r["claim_no"]), int(r["passage_no"]))] for r in rows]
    report = {
        "n": len(rows),
        "agreement": round(sum(a == b for a, b in zip(mine, theirs, strict=True)) / len(rows), 3),
        "kappa": round(cohen_kappa(mine, theirs), 3),
        "judge_stricter": sum(a and not b for a, b in zip(mine, theirs, strict=True)),
        "judge_more_lenient": sum(b and not a for a, b in zip(mine, theirs, strict=True)),
    }
    print(json.dumps(report, indent=2))


def rejudge(grades: Path, result: Path, config: Path, chunks_dir: Path) -> None:
    """Re-judge the graded answers with the current judge code, then report agreement."""
    report = json.loads(result.read_text())
    graded = {r["question_id"] for r in csv.DictReader(grades.open()) if r["your_relevant"].strip()}
    records = [r for r in report["records"] if r["question_id"] in graded]
    ids = {cid for r in records for cid in r["context_chunk_ids"]}
    chunks = load_chunks(report["collection"], ids, chunks_dir)
    judge = OllamaChat(ExperimentConfig.from_yaml(config).eval.judge)
    for i, r in enumerate(records, 1):
        passages = [
            RetrievedChunk(chunk=Chunk(**chunks[cid]), score=0.0, rank=n, retriever="eval")
            for n, cid in enumerate(r["context_chunk_ids"], 1)
        ]
        verdict = judge_citations(judge, [Claim(**c) for c in r["claims"]], passages)
        r["claims_supported"] = verdict.claims_supported
        r["citations_relevant"] = verdict.citations_relevant
        print(
            f"{i}/{len(records)} {r['question_id']} mismatch={verdict.count_mismatch}", flush=True
        )
    agree(grades, result, {"records": records})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export")
    ex.add_argument("result", type=Path)
    ex.add_argument("--out", type=Path, default=Path("data/calibration/citation_grades.csv"))
    ex.add_argument("--n", type=int, default=25)
    ex.add_argument("--seed", type=int, default=7)
    ex.add_argument("--chunks-dir", type=Path, default=Path("data/chunks"))
    ag = sub.add_parser("agree")
    ag.add_argument("grades", type=Path)
    ag.add_argument("result", type=Path)
    rj = sub.add_parser("rejudge")
    rj.add_argument("grades", type=Path)
    rj.add_argument("result", type=Path)
    rj.add_argument("config", type=Path, help="experiment config whose eval.judge to use")
    rj.add_argument("--chunks-dir", type=Path, default=Path("data/chunks"))
    args = parser.parse_args()
    if args.cmd == "export":
        export(args.result, args.out, args.n, args.seed, args.chunks_dir)
    elif args.cmd == "agree":
        agree(args.grades, args.result)
    else:
        rejudge(args.grades, args.result, args.config, args.chunks_dir)


if __name__ == "__main__":
    main()
