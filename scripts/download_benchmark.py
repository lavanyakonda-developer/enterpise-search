"""Download the EnterpriseRAG-Bench release files into data/raw/<tag>/.

Files already present with the expected size are skipped.
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
from pathlib import Path

REPO = "onyx-dot-app/EnterpriseRAG-Bench"
TAG = "v1.0.0"
# Expected byte sizes from the v1.0.0 release listing.
FILES: dict[str, int] = {
    "all_documents.zip": 1_256_181_062,
    "questions.jsonl": 764_927,
    "extra_questions.jsonl": 57_726,
}


def download(name: str, size: int, out_dir: Path) -> Path:
    dest = out_dir / name
    if dest.exists() and dest.stat().st_size == size:
        print(f"skip {name} (already downloaded)")
        return dest
    url = f"https://github.com/{REPO}/releases/download/{TAG}/{name}"
    print(f"get  {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as resp, tmp.open("wb") as fh:
        shutil.copyfileobj(resp, fh, length=1 << 20)
    if tmp.stat().st_size != size:
        raise RuntimeError(f"{name}: expected {size} bytes, got {tmp.stat().st_size}")
    tmp.rename(dest)
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/raw") / TAG)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, size in FILES.items():
        download(name, size, args.out)


if __name__ == "__main__":
    main()
