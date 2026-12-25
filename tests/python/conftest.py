"""
Shared pytest configuration and reference implementations for the probforge suite.

The suite exercises the *real* compiled extension. Every numeric assertion is
made against an independently derived closed form or a reference implementation
written here, rather than against a value captured from a previous run, so a
regression in the C++ or CUDA backend surfaces as a test failure instead of
passing silently.
"""

import math
import sys
from pathlib import Path

# Fall back to the source tree when the package has not been pip-installed.
# This file lives at tests/python/conftest.py, so parents[2] is the repo root and
# the package root is the "python" directory beneath it (see package_dir in
# setup.py).
try:
    import probforge  # noqa: F401
except ImportError:  # pragma: no cover - exercised only in uninstalled checkouts
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))


# ----------------------------------------------------------------------------
# Numeric tolerances
# ----------------------------------------------------------------------------
# Closed-form algebra (means, variances, MGFs) is accurate to machine epsilon.
EXACT = {"rel": 1e-12, "abs": 1e-15}

# Iterative routines (regularized incomplete gamma/beta), and the lgamma-based
# references below, which lose a few digits of their own.
ITERATIVE = {"rel": 1e-10, "abs": 1e-12}


# ----------------------------------------------------------------------------
# Reference implementations
# ----------------------------------------------------------------------------

def regularized_lower_gamma(a: float, x: float) -> float:
    """
    P(a, x), the regularized lower incomplete gamma function.

        P(a, x) = x^a e^-x / Gamma(a+1) * sum_j x^j / ((a+1)...(a+j))

    Every term is positive, so this one series (DLMF 8.11.4) is a safe reference
    for all x, unlike the backend, which switches to a continued fraction.
    """
    if a <= 0.0 or x < 0.0:
        raise ValueError("a must be positive and x non-negative")
    if x == 0.0:
        return 0.0

    term = total = 1.0
    j = 0
    while term > total * 1e-17:
        j += 1
        term *= x / (a + j)
        total += term
    return total * math.exp(a * math.log(x) - x - math.lgamma(a + 1.0))


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """
    I_x(a, b), the regularized incomplete beta function.

        I_x(a, b) = x^a (1-x)^b / (a B(a, b)) * sum_j ((a+b)...(a+b+j-1) / ((a+1)...(a+j))) x^j

    The hypergeometric series of DLMF 8.17.8, whose terms are all positive. The
    backend uses a continued fraction instead, so the two share no steps.
    """
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x > 0.5:  # the series needs about 1/(1-x) terms, so reflect
        return 1.0 - regularized_incomplete_beta(b, a, 1.0 - x)

    term = total = 1.0
    j = 0
    while term > total * 1e-17:
        term *= (a + b + j) / (a + 1.0 + j) * x
        total += term
        j += 1
    log_front = (
        math.lgamma(a + b) - math.lgamma(a + 1.0) - math.lgamma(b)
        + a * math.log(x) + b * math.log1p(-x)
    )
    return total * math.exp(log_front)


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "known_bug: marks a test that documents a confirmed defect in the backend",
    )
