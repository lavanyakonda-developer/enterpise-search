"""Split the benchmark questions into dev and test: data/evalsets/<name>/{dev,test}.jsonl."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from entsearch.eval.dataset import EvalSetConfig, load_benchmark_questions, split_questions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--out-root", type=Path, default=Path("data/evalsets"))
    args = parser.parse_args()

    config = EvalSetConfig.from_yaml(args.config)
    questions = split_questions(load_benchmark_questions(config.question_file), config)
    out = args.out_root / config.name
    out.mkdir(parents=True, exist_ok=True)
    for split in ("dev", "test"):
        rows = [q for q in questions if q.split == split]
        (out / f"{split}.jsonl").write_text("".join(q.model_dump_json() + "\n" for q in rows))
        print(f"{split}: {len(rows)}")
    table = Counter((q.question_type, q.split) for q in questions)
    for qtype in sorted({q.question_type for q in questions}):
        print(f"  {qtype:<26} dev {table[(qtype, 'dev')]:>3}  test {table[(qtype, 'test')]:>3}")


if __name__ == "__main__":
    main()
