"""Calibrate the LLM judge against hand grades.

export: sample judged answers from a full-run result into a CSV for hand grading. The sample is
        balanced between judge-correct and judge-incorrect answers, so both error directions
        are measured.
agree:  compare the hand grades in that CSV with the judge: percent agreement and Cohen's kappa.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from entsearch.eval.dataset import load_split
from entsearch.eval.grades import parse_facts
from entsearch.eval.metrics import cohen_kappa

FIELDS = [
    "question_id",
    "question_type",
    "question",
    "gold_answer",
    "answer_facts",
    "answer",
    "your_correct",
    "your_abstained",
    "your_facts_supported",
]


def export(result: Path, evalset_dir: Path, out: Path, n: int, seed: int) -> None:
    report = json.loads(result.read_text())
    questions = {q.question_id: q for q in load_split(evalset_dir / f"{report['split']}.jsonl")}
    judged = sorted(
        (r for r in report["records"] if r["correct"] is not None), key=lambda r: r["question_id"]
    )
    rng = random.Random(seed)
    yes = [r for r in judged if r["correct"]]
    no = [r for r in judged if not r["correct"]]
    take_no = min(len(no), n // 2)
    picked = rng.sample(no, take_no) + rng.sample(yes, min(len(yes), n - take_no))
    rng.shuffle(picked)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        for r in picked:
            q = questions[r["question_id"]]
            writer.writerow(
                {
                    "question_id": q.question_id,
                    "question_type": q.question_type,
                    "question": q.question,
                    "gold_answer": q.gold_answer,
                    "answer_facts": "\n".join(f"{i}. {f}" for i, f in enumerate(q.answer_facts, 1)),
                    "answer": r["answer"],
                    "your_correct": "",
                    "your_abstained": "",
                    "your_facts_supported": "",
                }
            )
    print(f"wrote {len(picked)} rows to {out}")
    print("Fill your_correct and your_abstained with y/n.")
    print("Optional: your_facts_supported as fact numbers, e.g. 1,3, or none.")
    print("Leave it blank only to skip fact grading for that row.")


def yes(value: str) -> bool:
    return value.strip().lower() in {"y", "yes", "1", "true"}


def agree(grades: Path, result: Path) -> None:
    records = {r["question_id"]: r for r in json.loads(result.read_text())["records"]}
    rows = [r for r in csv.DictReader(grades.open()) if r["your_correct"].strip()]
    if not rows:
        raise SystemExit("no graded rows: fill in your_correct first")
    report: dict[str, dict] = {}
    for field in ("correct", "abstained"):
        mine = [yes(r[f"your_{field}"]) for r in rows]
        judge = [bool(records[r["question_id"]][field]) for r in rows]
        report[field] = {
            "n": len(rows),
            "agreement": round(
                sum(a == b for a, b in zip(mine, judge, strict=True)) / len(rows), 3
            ),
            "kappa": round(cohen_kappa(mine, judge), 3),
            "disagreements": [
                r["question_id"] for r, a, b in zip(rows, mine, judge, strict=True) if a != b
            ],
        }
    fact_rows = [
        (r, listed) for r in rows if (listed := parse_facts(r["your_facts_supported"])) is not None
    ]
    if fact_rows:
        mine_f, judge_f = [], []
        for r, listed in fact_rows:
            supported = records[r["question_id"]]["facts_supported"]
            mine_f += [i in listed for i in range(1, len(supported) + 1)]
            judge_f += supported
        report["facts"] = {
            "n_facts": len(mine_f),
            "agreement": round(
                sum(a == b for a, b in zip(mine_f, judge_f, strict=True)) / len(mine_f), 3
            ),
            "kappa": round(cohen_kappa(mine_f, judge_f), 3),
        }
    print(json.dumps(report, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export")
    ex.add_argument("result", type=Path)
    ex.add_argument("--evalset-dir", type=Path, default=Path("data/evalsets/v1"))
    ex.add_argument("--out", type=Path, default=Path("data/calibration/judge_grades.csv"))
    ex.add_argument("--n", type=int, default=25)
    ex.add_argument("--seed", type=int, default=7)
    ag = sub.add_parser("agree")
    ag.add_argument("grades", type=Path)
    ag.add_argument("result", type=Path)
    args = parser.parse_args()
    if args.cmd == "export":
        export(args.result, args.evalset_dir, args.out, args.n, args.seed)
    else:
        agree(args.grades, args.result)


if __name__ == "__main__":
    main()
