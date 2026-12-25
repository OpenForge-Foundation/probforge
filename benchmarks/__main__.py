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
import statistics
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy
import scipy

import probforge
import probforge._probforge as core

from .cases import CASES, CPU, CUDA, SCALAR
from .compare import compare
from .timing import IDLE_S, IDLE_SIZES, PROFILES, Gpu, Result, measure, rival, speedup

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


def fmt_speedup(ratio: float | None) -> str:
    return "" if ratio is None else f"{ratio:.2f}x"


def show(r: Result) -> None:
    best = rival(r.seconds)
    wrong = "".join(f"  WRONG: {label} is off by {r.error[label]:.1e}" for label in r.wrong)
    print(f"{r.case:<31}{'call' if r.n == SCALAR else f'{r.n:,}':>11}{fmt_time(r.seconds[CPU]):>10}"
          f"{fmt_time(r.seconds.get(CUDA)):>10}{fmt_time(r.seconds[best]):>10} {best:<13}"
          f"{fmt_speedup(speedup(r.seconds, CPU)):>8}{fmt_speedup(speedup(r.seconds, CUDA)):>9}{wrong}", flush=True)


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
        print(f"{'case':<31}{'n':>11}{'cpu':>10}{'gpu':>10}{'best':>10} {'rival':<13}{'cpu win':>8}{'gpu win':>9}")

    results = []
    for case in cases:
        for n in case.sizes(profile.sizes):
            results.append(measure(case, n, profile.budget_s, gpu))
            if not args.json:
                show(results[-1])

    report = {"environment": env, "profile": args.profile, "results": [asdict(r) for r in results]}
    if gpu and args.profile == "full":
        report["gpu"] = {"first_call_s": gpu.first_call_s, "idle": [gpu.idle_cost(n) for n in IDLE_SIZES]}
    if args.json:
        json.dump(report, sys.stdout)
        return 0
    print()
    print_table(*summary(report["results"]))
    wrong = sorted({r.case for r in results if r.wrong})
    if wrong:
        print(f"\nwrong answers in: {', '.join(wrong)}")
    if args.save:
        REPORTS_DIR.mkdir(exist_ok=True)
        stamp = env["timestamp_utc"].replace("-", "").replace(":", "")[:15]
        path = REPORTS_DIR / f"{stamp}_{env['build_id']}.json"
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"saved {path}")
    return 1 if any(r.wrong for r in results) else 0


def size_name(n: int) -> str:
    return "one call" if n == SCALAR else f"{n:,}"


def summary(results: list[dict]) -> tuple[list[str], list[list[str]]]:
    """Count wins by input size, keeping CPU, GPU and random draws apart."""
    groups: dict[str, list[dict]] = {}
    for r in sorted(results, key=lambda r: ("sample" in r["case"], r["n"])):
        name = size_name(r["n"]) if "sample" not in r["case"] else "one draw" if r["n"] == SCALAR else "many draws"
        groups.setdefault(name, []).append(r["seconds"])

    rows = []
    for name, group in groups.items():
        row = [name]
        for device in (CPU, CUDA):
            ratios = [ratio for seconds in group if (ratio := speedup(seconds, device)) is not None]
            row += [f"{sum(r > 1 for r in ratios)} of {len(ratios)}",
                    fmt_speedup(statistics.median(ratios))] if ratios else ["", ""]
        rows.append(row)
    return ["input", "CPU fastest", "CPU median", "GPU fastest", "GPU median"], rows


def print_table(header: list[str], rows: list[list[str]]) -> None:
    # Padded so it reads as a table in a terminal too; Markdown ignores the extra spaces.
    first, *rest = [max(map(len, column)) for column in zip(header, *rows)]
    for row in [header, ["-" * first] + ["-" * (width - 1) + ":" for width in rest], *rows]:
        print(f"| {row[0]:<{first}} | " + " | ".join(f"{cell:>{width}}" for cell, width in zip(row[1:], rest)) + " |")


def table(path: Path) -> int:
    """Print a saved report as Markdown: a summary, then every case on the CPU and on the GPU."""
    report = json.loads(path.read_text(encoding="utf-8"))
    env, results = report["environment"], report["results"]
    print(f"<!-- generated by `python -m benchmarks table {path.name}` -->")
    print(f"probforge {env['probforge']}, build `{env['build_id']}`, {env['timestamp_utc'][:10]}. CPU: {env['cpu']}. "
          f"GPU: {env['gpu'] or 'none'}. Python {env['python']}, NumPy {env['numpy']}, SciPy {env['scipy']}.")
    print("\n### Summary\n")
    print_table(*summary(results))

    for title, device in (("CPU", CPU), ("GPU, kept busy", CUDA)):
        cells: dict[str, dict[int, str]] = {}
        for r in results:
            if device in r["seconds"]:
                note = " (wrong)" if device in r["wrong"] else ""
                cells.setdefault(r["case"], {})[r["n"]] = fmt_speedup(speedup(r["seconds"], device)) + note
        if cells:
            sizes = sorted({n for row in cells.values() for n in row})
            print(f"\n### {title}\n")
            print_table(["case", *map(size_name, sizes)],
                        [[f"`{case}`", *(row.get(n, "") for n in sizes)] for case, row in cells.items()])

    if gpu := report.get("gpu"):
        print(f"\n### GPU after {IDLE_S} seconds idle\n")
        keys = ("busy_s", "idle_best_s", "idle_worst_s", "cpu_s")
        print_table(["`Normal.pdf`", "GPU busy", "GPU idle, best", "GPU idle, worst", "CPU"],
                    [[f"{g['n']:,}", *(fmt_time(g[k]) for k in keys)] for g in gpu["idle"]])
        print(f"\nThe first GPU call in a program took {fmt_time(gpu['first_call_s'])}.")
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
