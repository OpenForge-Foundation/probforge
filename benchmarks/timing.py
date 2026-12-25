"""Timing and accuracy for one case. The rules are the same for every case."""

from __future__ import annotations

import statistics
import sys
import time
import zlib
from dataclasses import dataclass

import numpy as np

import probforge._probforge as core
from probforge import config

from .cases import CPU, CUDA, OURS, SCALAR, SCALAR_CALLS, STATS, Case

MIN_ROUND_S = 1e-3
MIN_ROUNDS = 5


@dataclass(frozen=True)
class Profile:
    sizes: tuple[int, ...]
    # Seconds spent on each implementation of each case.
    budget_s: float


PROFILES = {
    "quick": Profile((SCALAR, 10_000, 1_000_000), 0.03),
    "full": Profile((SCALAR, 1_000, 10_000, 100_000, 1_000_000, 10_000_000), 0.1),
}


@dataclass
class Result:
    case: str
    n: int
    # Best seconds per call, by implementation.
    seconds: dict[str, float]
    # Gap between the best and median round, in percent.
    noise_pct: dict[str, float]
    # Worst relative error against the reference, for probforge's own implementations.
    error: dict[str, float]
    # Implementations whose error is over the case's limit.
    wrong: list[str]

    def best(self, ours: bool) -> str:
        return min((label for label in self.seconds if (label in OURS) == ours),
                   key=lambda label: self.seconds[label])

    @property
    def speedup(self) -> float:
        """probforge's best against the fastest alternative; above 1 means probforge is faster."""
        return self.seconds[self.best(ours=False)] / self.seconds[self.best(ours=True)]


class Gpu:
    """Keeps the GPU at full clocks, which it drops within a second or so of going idle."""

    def __init__(self):
        self.x = np.random.default_rng(0).normal(size=100_000)
        self.best = float("inf")
        self.wake(at_least=2.0)

    def wake(self, at_least: float = 0.0, at_most: float = 3.0) -> None:
        start, steady = time.perf_counter(), 0
        while True:
            t = time.perf_counter()
            core.normal_pdf_cuda(self.x, 0.0, 1.0, 0.0)
            now = time.perf_counter()
            self.best = min(self.best, now - t)
            steady = steady + 1 if now - t < 1.2 * self.best else 0
            if (steady >= 5 and now - start >= at_least) or now - start >= at_most:
                return


def measure(case: Case, n: int, budget_s: float, gpu: Gpu | None) -> Result:
    # crc32 rather than hash(), which changes between processes.
    rng = np.random.default_rng([zlib.crc32(case.name.encode()), n])
    data = case.make_input(rng, SCALAR_CALLS if n == SCALAR else n)
    if n == SCALAR:
        values = data.tolist()
        calls = {label: _loop(case.impls[label], values) for label in case.labels(n)}
    else:
        calls = {label: _call(case.impls[label], data) for label in case.labels(n)}
    if gpu is None:
        calls.pop(CUDA, None)

    error = _errors(case, calls) if case.check else {}

    rounds = _interleaved({k: f for k, f in calls.items() if k != CUDA}, case, budget_s)
    if gpu and CUDA in calls:
        gpu.wake()
        rounds |= _interleaved({CUDA: calls[CUDA]}, case, budget_s)

    per_call = SCALAR_CALLS if n == SCALAR else 1
    best = {label: min(r) for label, r in rounds.items()}
    return Result(
        case=case.name, n=n,
        seconds={label: t / per_call for label, t in best.items()},
        noise_pct={label: (statistics.median(r) / best[label] - 1) * 100 for label, r in rounds.items()},
        error=error,
        wrong=[label for label, e in error.items() if e > case.rtol],
    )


def _loop(fn, values):
    return lambda: [fn(v) for v in values]


def _call(fn, data):
    return lambda: fn(data)


def _use_device(case: Case, label: str) -> None:
    if case.threshold_key and label in OURS:
        config.set_cuda_threshold(case.threshold_key, 1 if label == CUDA else sys.maxsize)


def _interleaved(calls, case: Case, budget_s: float) -> dict[str, list[float]]:
    """Alternate implementations round by round, so a slow spell hits all of them."""
    repeats = {}
    for label, fn in calls.items():
        _use_device(case, label)
        fn()
        repeats[label] = max(1, round(MIN_ROUND_S / _time(fn, 1)))

    rounds: dict[str, list[float]] = {label: [] for label in calls}
    end = time.perf_counter() + budget_s * len(calls)
    while len(next(reversed(rounds.values()))) < MIN_ROUNDS or time.perf_counter() < end:
        for label, fn in calls.items():
            _use_device(case, label)
            rounds[label].append(_time(fn, repeats[label]))
    return rounds


def _time(fn, repeats: int) -> float:
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    return (time.perf_counter() - start) / repeats


def _errors(case: Case, calls) -> dict[str, float]:
    """Compare probforge with SciPy, or with the direct formula where SciPy has none."""
    reference = STATS if STATS in calls else next(label for label in calls if label not in OURS)
    expected = np.asarray(calls[reference](), dtype=float)
    error = {}
    for label in calls:
        if label in OURS:
            _use_device(case, label)
            error[label] = _relative_error(np.asarray(calls[label](), dtype=float), expected)
    return error


def _relative_error(got: np.ndarray, expected: np.ndarray) -> float:
    if got.shape != expected.shape or not np.array_equal(np.isfinite(got), np.isfinite(expected)):
        return float("inf")
    ok = np.isfinite(expected)
    scale = np.maximum(np.abs(expected[ok]), np.finfo(float).tiny)
    return float(np.max(np.abs(got[ok] - expected[ok]) / scale, initial=0.0))
