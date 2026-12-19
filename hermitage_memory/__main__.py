"""Command line: ``python -m hermitage_memory run --engine basira``."""

from __future__ import annotations

import argparse
import json
import platform
import secrets
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .scenarios import SCENARIOS, Context, run_all

VERDICT_LABEL = {"prevented": "prevented", "anomaly": "**anomaly**",
                 "not_supported": "not supported", "error": "error"}


def make_engine(name: str):
    if name == "basira":
        from .adapters.basira import BasiraMemory
        return BasiraMemory()
    if name == "reference":
        from .adapters.reference import ReferenceMemory
        return ReferenceMemory()
    raise SystemExit(f"unknown engine: {name}")


def to_markdown(meta: dict, results: list[dict]) -> str:
    lines = [f"# {meta['engine']}: run {meta['run_id']}", "",
             f"- Started: {meta['started_at']}",
             f"- Duration: {meta['seconds']} s",
             f"- Suite version: {meta['suite_version']}",
             f"- HTTP calls: {meta.get('calls', 'n/a')}, transient refusals replayed: "
             f"{meta.get('retries', 'n/a')}", "",
             "| Test | Guarantee | Verdict | What was observed |",
             "|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['test_id']} | {r['title']} | {VERDICT_LABEL[r['verdict']]} | "
                     f"{r['detail']} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="hermitage_memory")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run the scenarios against one engine")
    run.add_argument("--engine", required=True)
    run.add_argument("--only", nargs="*", help="scenario function names",
                     choices=[s.__name__ for s in SCENARIOS])
    run.add_argument("--concurrency", type=int, default=8)
    run.add_argument("--visibility-budget", type=float, default=90.0)
    run.add_argument("--out", default="results")
    args = parser.parse_args(argv)

    engine = make_engine(args.engine)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d") + secrets.token_hex(3)
    ctx = Context(engine, run_id, concurrency=args.concurrency,
                  visibility_budget=args.visibility_budget)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    t0 = time.monotonic()
    results = [asdict(r) for r in run_all(ctx, set(args.only) if args.only else None)]
    meta = {"engine": engine.name, "run_id": run_id, "started_at": started,
            "seconds": round(time.monotonic() - t0, 1), "suite_version": __version__,
            "python": platform.python_version(),
            "calls": getattr(engine, "calls", None), "retries": getattr(engine, "retries", None)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{engine.name}-{run_id}"
    stem.with_suffix(".json").write_text(
        json.dumps({"meta": meta, "results": results}, indent=2, ensure_ascii=False) + "\n")
    stem.with_suffix(".md").write_text(to_markdown(meta, results))
    print(f"\nwrote {stem}.json and {stem}.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
