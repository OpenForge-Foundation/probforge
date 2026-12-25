"""Compare two builds by alternating between them in fresh processes.

A build is a folder made with `pip install . --no-deps --target FOLDER`.
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

from .cases import OURS

REPO_ROOT = Path(__file__).resolve().parents[2]
MIN_CHANGE_PCT = 5.0


def run_build(folder: Path, args: list[str]) -> dict:
    out = subprocess.run(
        [sys.executable, "-m", "benchmarks.suite", "run", "--json", *args],
        cwd=REPO_ROOT, env={**os.environ, "PYTHONPATH": str(folder.resolve())},
        stdout=subprocess.PIPE, text=True, check=True,
    )
    report = json.loads(out.stdout)
    if not Path(report["environment"]["build_path"]).is_relative_to(folder.resolve()):
        sys.exit(f"error: no probforge build in {folder}")
    return report


def compare(before: Path, after: Path, pairs: int, args: list[str]) -> int:
    times: dict[tuple, tuple[list[float], list[float]]] = {}
    for i in range(pairs):
        # Swap the order each time, so a machine that slowly heats up favors neither build.
        for side in (0, 1) if i % 2 == 0 else (1, 0):
            report = run_build((before, after)[side], args)
            for r in report["results"]:
                for label in OURS:
                    if label in r["seconds"]:
                        key = (r["case"], r["n"], label)
                        times.setdefault(key, ([], []))[side].append(r["seconds"][label])
        print(f"pair {i + 1} of {pairs} done", file=sys.stderr)

    print(f"{'case':<34}{'n':>11}  {'on':<15}{'before':>11}{'after':>11}{'change':>9}")
    slower = changed = 0
    for (case, n, label), (b, a) in times.items():
        verdict, change = judge(b, a)
        changed += bool(verdict)
        slower += verdict == "SLOWER"
        print(f"{case:<34}{n:>11,}  {label:<15}{statistics.median(b) * 1e6:>9.2f}us"
              f"{statistics.median(a) * 1e6:>9.2f}us{change:>+8.1f}%  {verdict}")
    print(f"\n{changed} of {len(times)} changed, {slower} slower")
    return 1 if slower else 0


def judge(before: list[float], after: list[float]) -> tuple[str, float]:
    """Call a change real only if every run of one build beat every run of the other."""
    change = (statistics.median(after) / statistics.median(before) - 1) * 100
    if abs(change) < MIN_CHANGE_PCT:
        return "", change
    if min(after) > max(before):
        return "SLOWER", change
    if max(after) < min(before):
        return "faster", change
    return "", change
