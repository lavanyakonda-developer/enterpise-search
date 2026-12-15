"""Load test: N concurrent users against a running API, latency percentiles per endpoint.

Each scenario runs on its own: every user sends its requests one after another, and all users
start together. A configured share of requests repeats a question already asked in the run, so
cold (new question) and repeated (cache) latency are reported separately. For the streaming
answer endpoint, time to the first event (the passages) is reported next to the total time.

Writes evals/results/load/<name>-<UTC timestamp>.{json,md}.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
import numpy as np
import yaml

from entsearch.eval.dataset import load_split

PERCENTILES = (50, 95, 99)


def pick(rng: random.Random, pool: list[str], answered: list[str], repeat_share: float):
    """A question and whether it repeats one already answered in this run (a cache hit)."""
    if answered and (rng.random() < repeat_share or not pool):
        return rng.choice(answered), True
    return pool.pop(), False


async def search(client: httpx.AsyncClient, question: str) -> dict:
    t0 = time.perf_counter()
    r = await client.post("/search", json={"question": question})
    return {"ok": r.status_code == 200, "total_ms": (time.perf_counter() - t0) * 1000}


async def answer_stream(client: httpx.AsyncClient, question: str) -> dict:
    t0 = time.perf_counter()
    first_ms = None
    event = None
    ok = False
    cached = None
    async with client.stream("POST", "/answer/stream", json={"question": question}) as r:
        async for line in r.aiter_lines():
            if line.startswith("event: "):
                event = line[7:]
                if first_ms is None:
                    first_ms = (time.perf_counter() - t0) * 1000
            elif line.startswith("data: ") and event == "answer":
                ok = True
                cached = json.loads(line[6:]).get("cached")
    return {
        "ok": ok and r.status_code == 200,
        "first_event_ms": first_ms,
        "total_ms": (time.perf_counter() - t0) * 1000,
        "generation_cached": cached,
    }


ENDPOINTS = {"search": search, "answer_stream": answer_stream}


async def run_scenario(spec: dict, scenario: dict, questions: list[str]) -> dict:
    rng = random.Random(spec["seed"])
    pool = questions[:]
    rng.shuffle(pool)
    answered: list[str] = []  # questions whose first request finished: repeats can hit cache
    call = ENDPOINTS[scenario["endpoint"]]
    rows: list[dict] = []
    limits = httpx.Limits(max_connections=spec["users"])

    async with httpx.AsyncClient(
        base_url=spec["base_url"], timeout=spec["timeout_s"], limits=limits
    ) as client:

        async def user(uid: int) -> None:
            for _ in range(scenario["requests_per_user"]):
                question, repeat = pick(rng, pool, answered, spec["repeat_share"])
                try:
                    row = await call(client, question)
                except httpx.HTTPError as err:
                    row = {"ok": False, "error": repr(err), "total_ms": None}
                if not repeat:
                    answered.append(question)
                rows.append(row | {"user": uid, "repeat": repeat})

        t0 = time.perf_counter()
        await asyncio.gather(*(user(u) for u in range(spec["users"])))
        wall_s = time.perf_counter() - t0

    def stats(key: str, subset: list[dict]) -> dict:
        values = [r[key] for r in subset if r.get("ok") and r.get(key) is not None]
        if not values:
            return {"n": 0}
        pct = np.percentile(values, PERCENTILES)
        return {"n": len(values)} | {
            f"p{p}": round(float(v), 1) for p, v in zip(PERCENTILES, pct, strict=True)
        }

    keys = ["total_ms"] + (["first_event_ms"] if scenario["endpoint"] == "answer_stream" else [])
    groups = {
        "all": rows,
        "new": [r for r in rows if not r["repeat"]],
        "repeat": [r for r in rows if r["repeat"]],
    }
    return {
        "endpoint": scenario["endpoint"],
        "requests": len(rows),
        "errors": sum(not r["ok"] for r in rows),
        "wall_s": round(wall_s, 1),
        "throughput_rps": round(len(rows) / wall_s, 3),
        "latency": {g: {k: stats(k, rs) for k in keys} for g, rs in groups.items()},
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="e.g. configs/load/dev_10users.yaml")
    parser.add_argument("--out-root", type=Path, default=Path("evals/results/load"))
    args = parser.parse_args()

    spec = yaml.safe_load(args.config.read_text())
    questions = [
        q.question for q in load_split(Path(spec["evalset_dir"]) / f"{spec['split']}.jsonl")
    ]
    health = httpx.get(f"{spec['base_url']}/health", timeout=30).json()
    results = []
    for scenario in spec["scenarios"]:
        print(f"{scenario['endpoint']}: {spec['users']} users", flush=True)
        results.append(asyncio.run(run_scenario(spec, scenario, questions)))

    created = datetime.now(UTC)
    report = {
        "name": spec["name"],
        "created_utc": created.isoformat(timespec="seconds"),
        "config": spec,
        "server": health,
        "scenarios": results,
    }
    lines = [
        f"# Load test · {spec['name']} · {health['experiment']} · {health['collection']}",
        "",
        f"{spec['users']} concurrent users; {int(spec['repeat_share'] * 100)}% of requests "
        "repeat an earlier question (served from the caches). Times in ms.",
        "",
        "| endpoint | requests | metric | group | n | p50 | p95 | p99 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in results:
        for group, metrics in s["latency"].items():
            for metric, st in metrics.items():
                if st["n"]:
                    lines.append(
                        f"| {s['endpoint']} | {s['requests']} | {metric} | {group} | {st['n']} "
                        f"| {st['p50']} | {st['p95']} | {st['p99']} |"
                    )
    lines += [""] + [
        f"- {s['endpoint']}: {s['errors']} errors, {s['wall_s']} s wall, "
        f"{s['throughput_rps']} requests/s"
        for s in results
    ]
    args.out_root.mkdir(parents=True, exist_ok=True)
    stem = args.out_root / f"{spec['name']}-{created:%Y%m%dT%H%M%SZ}"
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2))
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
