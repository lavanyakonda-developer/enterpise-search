"""Benchmark questions and the stratified dev/test split."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel

NO_ANSWER_TYPE = "info_not_found"


class EvalQuestion(BaseModel):
    question_id: str
    question: str
    question_type: str
    source_types: list[str]
    gold_doc_ids: list[str]
    gold_answer: str
    answer_facts: list[str]
    split: Literal["dev", "test"] | None = None

    @property
    def answerable(self) -> bool:
        return self.question_type != NO_ANSWER_TYPE


class EvalSetConfig(BaseModel):
    name: str
    question_file: Path
    dev_size: int
    min_dev_per_type: int
    seed: int

    @classmethod
    def from_yaml(cls, path: Path) -> EvalSetConfig:
        return cls.model_validate(yaml.safe_load(path.read_text()))


def load_benchmark_questions(path: Path, id_prefix: str = "") -> list[EvalQuestion]:
    questions = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        questions.append(
            EvalQuestion(
                question_id=id_prefix + row["question_id"],
                question=row["question"],
                question_type=row["question_type"],
                source_types=row["source_types"],
                gold_doc_ids=row["expected_doc_ids"],
                gold_answer=row["gold_answer"],
                answer_facts=row["answer_facts"],
            )
        )
    return questions


def dev_quotas(type_counts: dict[str, int], dev_size: int, min_per_type: int) -> dict[str, int]:
    """Proportional dev share per type (largest remainder), raised to a per-type minimum."""
    total = sum(type_counts.values())
    exact = {t: dev_size * n / total for t, n in type_counts.items()}
    quota = {t: int(x) for t, x in exact.items()}
    leftover = dev_size - sum(quota.values())
    for t in sorted(exact, key=lambda t: (exact[t] - quota[t], t), reverse=True)[:leftover]:
        quota[t] += 1
    return {t: min(type_counts[t], max(q, min_per_type)) for t, q in quota.items()}


def split_questions(questions: list[EvalQuestion], config: EvalSetConfig) -> list[EvalQuestion]:
    by_type: dict[str, list[EvalQuestion]] = defaultdict(list)
    for q in questions:
        by_type[q.question_type].append(q)
    quotas = dev_quotas(
        {t: len(qs) for t, qs in by_type.items()}, config.dev_size, config.min_dev_per_type
    )
    rng = random.Random(config.seed)
    out: list[EvalQuestion] = []
    for qtype in sorted(by_type):
        pool = sorted(by_type[qtype], key=lambda q: q.question_id)
        dev_ids = {q.question_id for q in rng.sample(pool, quotas[qtype])}
        for q in pool:
            out.append(
                q.model_copy(update={"split": "dev" if q.question_id in dev_ids else "test"})
            )
    return sorted(out, key=lambda q: q.question_id)


def load_split(path: Path) -> list[EvalQuestion]:
    return [
        EvalQuestion.model_validate_json(line) for line in path.read_text().splitlines() if line
    ]
