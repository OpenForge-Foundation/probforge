import sys
from pathlib import Path

import numpy as np
import pytest

import probforge.distributions as distributions

pytest.importorskip("scipy")
sys.path.append(str(Path(__file__).resolve().parents[2]))

from benchmarks.cases import CASES, NOT_TIMED  # noqa: E402
from benchmarks.compare import judge  # noqa: E402
from benchmarks.timing import _relative_error, prepare, relative_errors  # noqa: E402

PUBLIC = {
    f"{name}.{method}"
    for name in distributions.__all__
    for method in dir(getattr(distributions, name))
    if not method.startswith("_") and callable(getattr(getattr(distributions, name), method))
}
COVERED = {method for case in CASES for method in case.covers}


def test_every_public_method_is_timed_or_excluded():
    missing = {m for m in PUBLIC - COVERED if m not in NOT_TIMED and m.split(".")[1] not in NOT_TIMED}
    assert not missing, f"add to benchmarks/cases.py: {sorted(missing)}"


def test_cases_cover_real_methods():
    assert COVERED <= PUBLIC


def test_case_names_are_unique():
    names = [case.name for case in CASES]
    assert len(names) == len(set(names))


@pytest.mark.parametrize("case", [c for c in CASES if c.check], ids=lambda c: c.name)
def test_every_implementation_agrees(case):
    for n in case.sizes((1, 1_000)):
        errors = relative_errors(case, prepare(case, n))
        assert all(e <= case.rtol for e in errors.values()), errors


def test_relative_error_catches_wrong_tiny_values():
    assert _relative_error(np.zeros(2), np.array([1e-12, 1e-300])) == 1.0


@pytest.mark.parametrize("after, verdict", [
    ([1.2, 1.3, 1.25], "SLOWER"),
    ([0.7, 0.8, 0.75], "faster"),
    ([1.01, 1.02, 1.03], ""),   # too small to matter
    ([0.99, 1.4, 1.5], ""),     # one run overlaps
])
def test_judge(after, verdict):
    assert judge([0.98, 1.0, 1.005], after)[0] == verdict
