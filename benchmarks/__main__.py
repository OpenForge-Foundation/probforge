"""Benchmark probforge against the fastest alternatives.

    python -m benchmarks list
    python -m benchmarks run                       # quick check
    python -m benchmarks run --profile full --save
    python -m benchmarks run --filter Poisson
    python -m benchmarks table REPORT.json              # Markdown for BENCHMARKS.md
    python -m benchmarks compare BUILD_A BUILD_B --filter Normal
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy
import scipy

import probforge
import probforge._probforge as core

from .cases import CASES, CPU, CUDA, SCALAR, STATS
from .compare import compare
from .timing import PROFILES, Gpu, Result, measure

REPORTS_DIR = Path(__file__).resolve().parent / "reports"
GPU_FIELDS = "name,driver_version,clocks.sm,pcie.link.gen.current"


def environment() -> dict:
    """Identify the build that was timed, which may not match the checked-out commit."""
    build = Path(core.__file__)
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "probforge": probforge.__version__,
        "build_id": hashlib.sha256(build.read_bytes()).hexdigest()[:12],
        "build_path": str(build),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "cpu": _cpu_name(),
        "gpu": _gpu_state() if hasattr(core, "normal_pdf_cuda") else None,
    }


def _cpu_name() -> str:
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor() or platform.machine()


def _gpu_state() -> str:
    query = ["nvidia-smi", f"--query-gpu={GPU_FIELDS}", "--format=csv,noheader"]
    return subprocess.run(query, capture_output=True, text=True, check=True).stdout.strip()


def select(filters: list[str]):
    return [c for c in CASES if not filters or any(f.lower() in c.name.lower() for f in filters)]


def fmt_time(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    for unit, scale in (("s", 1), ("ms", 1e3), ("us", 1e6)):
        if seconds * scale >= 1:
            return f"{seconds * scale:.2f}{unit}"
    return f"{seconds * 1e9:.0f}ns"


def show(r: Result) -> None:
    rival = r.best(ours=False)
    wrong = "".join(f"  WRONG on {'gpu' if label == CUDA else 'cpu'}: off by {r.error[label]:.1e}" for label in r.wrong)
    print(f"{r.case:<34}{'call' if r.n == SCALAR else f'{r.n:,}':>11}{fmt_time(r.seconds[CPU]):>11}"
          f"{fmt_time(r.seconds.get(CUDA)):>11}{fmt_time(r.seconds[rival]):>12} {rival:<12}{r.speedup:>8.2f}x{wrong}",
          flush=True)


def run(args) -> int:
    cases = select(args.filter)
    if not cases:
        print("error: no case matches; see `python -m benchmarks list`", file=sys.stderr)
        return 2
    profile = PROFILES[args.profile]
    gpu = Gpu() if hasattr(core, "normal_pdf_cuda") else None
    env = environment()

    if not args.json:
        print(f"probforge {env['probforge']}, build {env['build_id']}, GPU: {env['gpu'] or 'none'}\n")
        print(f"{'case':<34}{'n':>11}{'cpu':>11}{'gpu':>11}{'best rival':>12} {'':<12}{'speedup':>9}")

    results = []
    for case in cases:
        for n in case.sizes(profile.sizes):
            results.append(measure(case, n, profile.budget_s, gpu))
            if not args.json:
                show(results[-1])

    report = {"environment": env, "profile": args.profile,
              "results": [{**asdict(r), "speedup": r.speedup} for r in results]}
    if args.json:
        json.dump(report, sys.stdout)
        return 0
    summarize(results)
    if args.save:
        REPORTS_DIR.mkdir(exist_ok=True)
        stamp = env["timestamp_utc"].replace("-", "").replace(":", "")[:15]
        path = REPORTS_DIR / f"{stamp}_{env['build_id']}.json"
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"saved {path}")
    return 1 if any(r.wrong for r in results) else 0


def summarize(results: list[Result]) -> None:
    against_stats = [r for r in results if STATS in r.seconds]
    wins = sum(r.speedup > 1 for r in results)
    print(f"\nfaster than the best alternative in {wins} of {len(results)} rows")
    if against_stats:
        wins = sum(r.seconds[STATS] > r.seconds[r.best(ours=True)] for r in against_stats)
        print(f"faster than scipy.stats in {wins} of {len(against_stats)} rows")
    wrong = sorted({r.case for r in results if r.wrong})
    if wrong:
        print(f"wrong answers in: {', '.join(wrong)}")


def table(path: Path) -> int:
    """Print one row per case, with the speedup over the fastest alternative at each size."""
    report = json.loads(path.read_text(encoding="utf-8"))
    env = report["environment"]
    rows: dict[str, dict[int, str]] = {}
    for r in report["results"]:
        rows.setdefault(r["case"], {})[r["n"]] = f"{r['speedup']:.2f}x" + (" (wrong)" if r["wrong"] else "")
    sizes = sorted({r["n"] for r in report["results"]})

    print(f"<!-- generated by `python -m benchmarks table {path.name}` -->")
    print(f"probforge {env['probforge']}, build `{env['build_id']}`, {env['timestamp_utc'][:10]}. CPU: {env['cpu']}. "
          f"GPU: {env['gpu'] or 'none'}. Python {env['python']}, NumPy {env['numpy']}, SciPy {env['scipy']}.\n")
    header = ["case"] + ["one call" if n == SCALAR else f"{n:,}" for n in sizes]
    body = [[f"`{case}`"] + [cells.get(n, "") for n in sizes] for case, cells in rows.items()]
    # Padded so it reads as a table in a terminal too; Markdown ignores the extra spaces.
    first, *rest = [max(map(len, column)) for column in zip(header, *body)]
    for row in [header, ["-" * first] + ["-" * (width - 1) + ":" for width in rest], *body]:
        print(f"| {row[0]:<{first}} | " + " | ".join(f"{cell:>{width}}" for cell, width in zip(row[1:], rest)) + " |")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--filter", nargs="+", default=[], help="only cases whose name contains any of these")
    shared.add_argument("--profile", choices=PROFILES, default="quick")

    commands.add_parser("list", help="list every case")
    p = commands.add_parser("run", parents=[shared], help="time the installed build")
    output = p.add_mutually_exclusive_group()
    output.add_argument("--save", action="store_true", help=f"write a report to {REPORTS_DIR.name}/")
    output.add_argument("--json", action="store_true", help="print the report as JSON instead of a table")
    p = commands.add_parser("table", help="render a saved report as Markdown")
    p.add_argument("report", type=Path)
    p = commands.add_parser("compare", parents=[shared], help="compare two builds")
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("--pairs", type=int, default=5)
    args = parser.parse_args()

    if args.command == "list":
        print("\n".join(c.name for c in CASES))
        return 0
    if args.command == "table":
        return table(args.report)
    if args.command == "compare":
        extra = ["--profile", args.profile]
        if args.filter:
            extra += ["--filter", *args.filter]
        return compare(args.before, args.after, args.pairs, extra)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
