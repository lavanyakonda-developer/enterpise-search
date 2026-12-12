"""Write the list of zip paths for a corpus config to data/corpora/<name>/paths.txt."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from entsearch.ingest.corpus import CorpusConfig, select_paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--out-root", type=Path, default=Path("data/corpora"))
    args = parser.parse_args()

    config = CorpusConfig.from_yaml(args.config)
    paths, n_gold = select_paths(config)
    out = args.out_root / config.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "paths.txt").write_text("\n".join(paths) + "\n")
    by_source = dict(Counter(p.split("/", 1)[0] for p in paths).most_common())
    summary = {
        "name": config.name,
        "docs": len(paths),
        "gold_files": n_gold,
        "by_source": by_source,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
