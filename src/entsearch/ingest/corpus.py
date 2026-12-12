"""Corpus definitions: which documents from the release zip an index is built from."""

from __future__ import annotations

import json
import random
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import yaml
from pydantic import BaseModel

DOC_PATH_RE = re.compile(r"^(?P<source>[a-z_]+)/(?:.+/)?(?P<doc_id>dsid_[0-9a-f]{32})__.+\.txt$")


class CorpusConfig(BaseModel):
    name: str
    release_zip: Path
    question_files: list[Path]
    distractors: int | None = None  # None means the full corpus
    seed: int = 0
    include_paths: list[str] = []  # always included, on top of gold docs and the sample

    @classmethod
    def from_yaml(cls, path: Path) -> CorpusConfig:
        return cls.model_validate(yaml.safe_load(path.read_text()))


def gold_doc_ids(question_files: list[Path]) -> set[str]:
    ids: set[str] = set()
    for path in question_files:
        for line in path.read_text().splitlines():
            if line.strip():
                ids.update(json.loads(line)["expected_doc_ids"])
    return ids


def proportional_sample(
    by_source: dict[str, list[str]], total: int, rng: random.Random
) -> list[str]:
    """Sample `total` paths, giving each source a share equal to its share of the pool."""
    pool = sum(len(paths) for paths in by_source.values())
    if total >= pool:
        return sorted(p for paths in by_source.values() for p in paths)
    exact = {s: total * len(paths) / pool for s, paths in by_source.items()}
    quota = {s: int(x) for s, x in exact.items()}
    # Hand the remainder to the largest fractional parts so quotas sum to `total` exactly.
    for s in sorted(exact, key=lambda s: exact[s] - quota[s], reverse=True)[
        : total - sum(quota.values())
    ]:
        quota[s] += 1
    picked: list[str] = []
    for source in sorted(by_source):
        picked.extend(rng.sample(sorted(by_source[source]), quota[source]))
    return sorted(picked)


def select_paths(config: CorpusConfig) -> tuple[list[str], int]:
    """Return (sorted zip paths in the corpus, number of gold files among them)."""
    gold = gold_doc_ids(config.question_files)
    gold_paths: list[str] = []
    others: dict[str, list[str]] = defaultdict(list)
    with zipfile.ZipFile(config.release_zip) as zf:
        for name in zf.namelist():
            m = DOC_PATH_RE.match(name)
            if not m:
                continue
            if m["doc_id"] in gold:
                gold_paths.append(name)
            else:
                others[m["source"]].append(name)
    if config.distractors is None:
        rest = sorted(p for paths in others.values() for p in paths)
    else:
        rest = proportional_sample(others, config.distractors, random.Random(config.seed))
    return sorted(set(gold_paths + rest + config.include_paths)), len(gold_paths)


def load_paths(paths_file: Path) -> list[str]:
    """Read a paths.txt from build_corpus.py: one zip path per line; names may hold spaces."""
    return [line for line in paths_file.read_text().splitlines() if line]
