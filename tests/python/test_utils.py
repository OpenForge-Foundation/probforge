"""Numeric tests for the Utils statistical helpers against closed-form references."""

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from conftest import EXACT, ITERATIVE
from probforge.distributions.utils import Utils
import time


# ---------------------------------------------------------------------------
# Chebyshev bound
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("variance, k", [(4.0, 2.0), (1.0, 1.0), (9.0, 3.0), (0.25, 0.5)])
def test_chebyshev_bound_matches_closed_form(variance, k):
    """P(|X - mu| >= k) <= sigma^2 / k^2"""
    assert Utils.chebyshev_bound(variance, k) == pytest.approx(
        variance / k ** 2, **EXACT
    )


def test_chebyshev_bound_decreases_with_k():
    values = [Utils.chebyshev_bound(4.0, k) for k in (1.0, 2.0, 4.0, 8.0)]
    assert values == sorted(values, reverse=True)


# ---------------------------------------------------------------------------
# Bayes' rule
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("p_b_given_a, p_a, p_b", [
    (0.8, 0.25, 0.4),
    (0.9, 0.1, 0.2),
    (0.5, 0.5, 0.5),
])
def test_bayes_rule_matches_closed_form(p_b_given_a, p_a, p_b):
    """P(A|B) = P(B|A) P(A) / P(B)"""
    assert Utils.bayes_rule(p_b_given_a, p_a, p_b) == pytest.approx(
        p_b_given_a * p_a / p_b, **EXACT
    )


def test_bayes_rule_is_identity_when_evidence_matches_prior():
    """If P(B|A) == P(B), then A and B are independent and P(A|B) == P(A)."""
    assert Utils.bayes_rule(0.4, 0.25, 0.4) == pytest.approx(0.25, **EXACT)


# ---------------------------------------------------------------------------
# Law of total probability
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("p_a, p_b_given_a", [
    ([0.3, 0.7], [0.2, 0.5]),
    ([0.5, 0.5], [1.0, 0.0]),
    ([0.2, 0.3, 0.5], [0.1, 0.4, 0.9]),
])
def test_law_of_total_probability_matches_closed_form(p_a, p_b_given_a):
    """P(B) = sum_i P(A_i) P(B|A_i)"""
    expected = sum(a * b for a, b in zip(p_a, p_b_given_a))
    assert Utils.law_of_total_probability(p_a, p_b_given_a) == pytest.approx(
        expected, **EXACT
    )


def test_law_of_total_probability_over_a_partition_is_bounded():
    result = Utils.law_of_total_probability([0.25, 0.25, 0.5], [0.9, 0.1, 0.4])
    assert 0.0 <= result <= 1.0


# REGRESSION: the signature annotates both arguments as
# Union[Real, Sequence[Real]] but they were forwarded straight to a vector-only
# binding, so scalar inputs raised TypeError from pybind11. A scalar is the
# one-element partition P(B) = P(B|A) P(A), so it is promoted rather than
# rejected and the signature now tells the truth.
def test_law_of_total_probability_accepts_scalars():
    assert Utils.law_of_total_probability(0.3, 0.2) == pytest.approx(0.06, **EXACT)


# ---------------------------------------------------------------------------
# Sigmoid / logit
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("x", [-5.0, -1.0, 0.0, 1.0, 2.0, 5.0])
def test_sigmoid_matches_closed_form(x):
    assert Utils.sigmoid(x) == pytest.approx(1.0 / (1.0 + math.exp(-x)), **EXACT)


def test_sigmoid_at_zero_is_one_half():
    assert Utils.sigmoid(0.0) == pytest.approx(0.5, **EXACT)


@pytest.mark.parametrize("x", [-8.0, -2.0, 0.0, 2.0, 8.0])
def test_sigmoid_is_symmetric(x):
    """sigmoid(-x) == 1 - sigmoid(x)"""
    assert Utils.sigmoid(-x) == pytest.approx(1.0 - Utils.sigmoid(x), **EXACT)


@pytest.mark.parametrize("x", [-10.0, -1.0, 0.0, 1.0, 10.0])
def test_sigmoid_is_bounded(x):
    assert 0.0 < Utils.sigmoid(x) < 1.0


@pytest.mark.parametrize("p", [0.01, 0.25, 0.5, 0.75, 0.99])
def test_logit_matches_closed_form(p):
    assert Utils.logit(p) == pytest.approx(math.log(p / (1 - p)), **EXACT)


def test_logit_at_one_half_is_zero():
    assert Utils.logit(0.5) == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("p", [0.05, 0.3, 0.5, 0.8, 0.95])
def test_logit_inverts_sigmoid(p):
    """sigmoid(logit(p)) == p"""
    assert Utils.sigmoid(Utils.logit(p)) == pytest.approx(p, **ITERATIVE)


@pytest.mark.parametrize("x", [-3.0, -0.5, 0.0, 0.5, 3.0])
def test_sigmoid_inverts_logit(x):
    """logit(sigmoid(x)) == x"""
    assert Utils.logit(Utils.sigmoid(x)) == pytest.approx(x, **ITERATIVE)


@pytest.mark.parametrize("p", [0.0, 1.0, -0.5, 1.5])
def test_logit_returns_nan_outside_the_open_unit_interval(p):
    """
    The backend signals a domain error by returning NaN rather than raising.
    This pins the current contract; if it is changed to raise, update this test.
    """
    assert math.isnan(Utils.logit(p))


# RESOLVED: sigmoid was annotated Union[Real, Sequence[Real]] while its body
# called float() on the input, so a sequence raised an opaque numpy error. The
# annotation was the wrong half: the library's convention is an explicit *_cpu
# entry point for arrays, and returning an ndarray from a function annotated
# -> float would be worse than not accepting one. sigmoid is now scalar-only
# and says so, pointing at sigmoid_cpu.
def test_sigmoid_rejects_a_sequence_and_names_the_array_path():
    with pytest.raises(TypeError, match="sigmoid_cpu"):
        Utils.sigmoid([0.0, 2.0])


def test_sigmoid_cpu_handles_what_sigmoid_rejects():
    result = Utils.sigmoid_cpu([0.0, 2.0])
    np.testing.assert_allclose(result, [0.5, 1.0 / (1.0 + math.exp(-2.0))], rtol=1e-12)


# ---------------------------------------------------------------------------
# Batch sigmoid / logit
# ---------------------------------------------------------------------------

def test_sigmoid_cpu_matches_scalar_evaluation():
    xs = [-5.0, -1.0, 0.0, 1.0, 5.0]
    result = Utils.sigmoid_cpu(xs)
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.float64
    np.testing.assert_allclose(result, [Utils.sigmoid(x) for x in xs], rtol=1e-12)


def test_logit_cpu_matches_scalar_evaluation():
    ps = [0.1, 0.25, 0.5, 0.75, 0.9]
    result = Utils.logit_cpu(ps)
    assert isinstance(result, np.ndarray)
    np.testing.assert_allclose(result, [Utils.logit(p) for p in ps], rtol=1e-12)


def test_sigmoid_cpu_accepts_numpy_input():
    xs = np.array([-1.0, 0.0, 1.0])
    np.testing.assert_allclose(
        Utils.sigmoid_cpu(xs), [Utils.sigmoid(float(x)) for x in xs], rtol=1e-12
    )


def test_is_cuda_available_returns_bool():
    assert isinstance(Utils.is_cuda_available(), bool)


# ---------------------------------------------------------------------------
# Distances and similarity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("x, y, expected", [
    ([0, 0], [3, 4], 5.0),
    ([1, 2, 3], [1, 2, 3], 0.0),
    ([0, 0, 0], [1, 1, 1], math.sqrt(3)),
    ([-1, -1], [2, 3], 5.0),
])
def test_euclidean_distance_matches_closed_form(x, y, expected):
    assert Utils.euclidean_distance(x, y) == pytest.approx(expected, **EXACT)


@pytest.mark.parametrize("x, y, expected", [
    ([0, 0], [3, 4], 7.0),
    ([1, 2, 3], [1, 2, 3], 0.0),
    ([0, 0, 0], [1, 1, 1], 3.0),
    ([-1, -1], [2, 3], 7.0),
])
def test_manhattan_distance_matches_closed_form(x, y, expected):
    assert Utils.manhattan_distance(x, y) == pytest.approx(expected, **EXACT)


@pytest.mark.parametrize("x, y", [
    ([1, 2, 3], [4, 5, 6]),
    ([0, 1], [1, 0]),
    ([-3, 7, 2], [5, -1, 4]),
])
def test_euclidean_distance_matches_numpy(x, y):
    assert Utils.euclidean_distance(x, y) == pytest.approx(
        float(np.linalg.norm(np.array(x, float) - np.array(y, float))), **EXACT
    )


@pytest.mark.parametrize("x, y", [([1, 2, 3], [4, 5, 6]), ([-3, 7, 2], [5, -1, 4])])
def test_distances_are_symmetric(x, y):
    assert Utils.euclidean_distance(x, y) == pytest.approx(
        Utils.euclidean_distance(y, x), **EXACT
    )
    assert Utils.manhattan_distance(x, y) == pytest.approx(
        Utils.manhattan_distance(y, x), **EXACT
    )


@pytest.mark.parametrize("x, y", [([1, 2, 3], [4, 5, 6]), ([0, 1], [1, 0])])
def test_euclidean_never_exceeds_manhattan(x, y):
    """The L2 norm is bounded above by the L1 norm."""
    assert Utils.euclidean_distance(x, y) <= Utils.manhattan_distance(x, y) + 1e-12


@pytest.mark.parametrize("x, y, expected", [
    ([1, 0], [0, 1], 0.0),
    ([1, 2, 3], [1, 2, 3], 1.0),
    ([1, 0], [-1, 0], -1.0),
    ([1, 1], [2, 2], 1.0),
])
def test_cosine_similarity_matches_closed_form(x, y, expected):
    assert Utils.cosine_similarity(x, y) == pytest.approx(expected, **ITERATIVE)


@pytest.mark.parametrize("x, y", [([1, 2, 3], [4, 5, 6]), ([-3, 7, 2], [5, -1, 4])])
def test_cosine_similarity_matches_numpy(x, y):
    xv, yv = np.array(x, float), np.array(y, float)
    expected = float(xv @ yv / (np.linalg.norm(xv) * np.linalg.norm(yv)))
    assert Utils.cosine_similarity(x, y) == pytest.approx(expected, **ITERATIVE)


@pytest.mark.parametrize("x, y", [([1, 2, 3], [4, 5, 6]), ([0, 1], [1, 0])])
def test_cosine_similarity_is_bounded(x, y):
    assert -1.0 <= Utils.cosine_similarity(x, y) <= 1.0


def test_cosine_similarity_is_scale_invariant():
    base = Utils.cosine_similarity([1, 2, 3], [4, 5, 6])
    scaled = Utils.cosine_similarity([10, 20, 30], [4, 5, 6])
    assert base == pytest.approx(scaled, **ITERATIVE)


def test_cosine_similarity_of_a_zero_vector_is_nan():
    """The zero vector has no direction; the backend signals this with NaN."""
    assert math.isnan(Utils.cosine_similarity([0, 0], [1, 1]))


@pytest.mark.parametrize("fn", [
    Utils.euclidean_distance,
    Utils.manhattan_distance,
    Utils.cosine_similarity,
])
def test_distance_functions_reject_mismatched_lengths(fn):
    with pytest.raises(ValueError, match="x and y must have the same length"):
        fn([1, 2], [1, 2, 3])


@pytest.mark.parametrize("fn", [
    Utils.euclidean_distance,
    Utils.manhattan_distance,
    Utils.cosine_similarity,
])
def test_distance_functions_accept_numpy_input(fn):
    assert fn(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == pytest.approx(
        fn([1.0, 2.0], [3.0, 4.0]), **EXACT
    )


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mean, stddev", [(10.0, 2.0), (5.0, 5.0), (100.0, 1.0)])
def test_coefficient_of_variation_matches_closed_form(mean, stddev):
    """CV = sigma / mu"""
    assert Utils.coefficient_of_variation(mean, stddev) == pytest.approx(
        stddev / mean, **EXACT
    )


@pytest.mark.parametrize("mean_x, mean_y, e_xy", [
    (2.0, 3.0, 7.0),
    (0.0, 0.0, 1.0),
    (-1.0, 4.0, 2.0),
])
def test_covariance_matches_closed_form(mean_x, mean_y, e_xy):
    """Cov(X, Y) = E[XY] - E[X]E[Y]"""
    assert Utils.covariance(mean_x, mean_y, e_xy) == pytest.approx(
        e_xy - mean_x * mean_y, **EXACT
    )


def test_covariance_is_zero_for_independent_variables():
    """If E[XY] == E[X]E[Y] the covariance vanishes."""
    assert Utils.covariance(2.0, 3.0, 6.0) == pytest.approx(0.0, abs=1e-15)


# ---------------------------------------------------------------------------
# Combinatorics
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n, k", [(10, 3), (5, 0), (5, 5), (52, 5), (100, 50)])
def test_choose_matches_reference(n, k):
    assert Utils.choose(n, k) == pytest.approx(float(math.comb(n, k)), rel=1e-12)


@pytest.mark.parametrize("n, k", [(5, 7), (3, 10)])
def test_choose_is_zero_when_k_exceeds_n(n, k):
    assert Utils.choose(n, k) == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("n, k", [(10, 3), (52, 5), (20, 10)])
def test_choose_is_symmetric(n, k):
    """C(n, k) == C(n, n-k)"""
    assert Utils.choose(n, k) == pytest.approx(Utils.choose(n, n - k), rel=1e-12)


@pytest.mark.parametrize("n, k", [(10, 3), (5, 0), (5, 5), (20, 4)])
def test_permutation_matches_reference(n, k):
    assert Utils.permutation(n, k) == pytest.approx(
        float(math.perm(n, k)), rel=1e-12
    )


@pytest.mark.parametrize("n, k", [(10, 3), (20, 4), (52, 5)])
def test_permutation_equals_choose_times_factorial(n, k):
    """P(n, k) == C(n, k) * k!"""
    assert Utils.permutation(n, k) == pytest.approx(
        Utils.choose(n, k) * math.factorial(k), rel=1e-10
    )


@pytest.mark.parametrize("n", [0, 1, 5, 10, 20, 100, 170])
def test_factorial_matches_reference(n):
    assert Utils.factorial(n) == pytest.approx(float(math.factorial(n)), rel=1e-12)


def test_factorial_overflows_beyond_the_double_range():
    """171! exceeds the maximum finite double, so inf is the correct result."""
    assert math.isinf(Utils.factorial(171))


@pytest.mark.parametrize("n, a, b", [(3, 1.0, 2.0), (5, 2.0, 3.0), (0, 4.0, 7.0)])
def test_binomial_theorem_matches_closed_form(n, a, b):
    """The binomial theorem expands to (a + b)^n."""
    assert Utils.binomial(n, a, b) == pytest.approx((a + b) ** n, rel=1e-10)


# ---------------------------------------------------------------------------
# Special functions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("x", [0.5, 1.0, 2.0, 5.0, 7.5, 10.0])
def test_gamma_matches_reference(x):
    assert Utils.gamma(x) == pytest.approx(math.gamma(x), rel=1e-12)


@pytest.mark.parametrize("n", [1, 2, 3, 5, 8])
def test_gamma_of_an_integer_is_a_factorial(n):
    """Gamma(n) == (n-1)!"""
    assert Utils.gamma(float(n)) == pytest.approx(
        float(math.factorial(n - 1)), rel=1e-10
    )


def test_gamma_of_one_half_is_root_pi():
    assert Utils.gamma(0.5) == pytest.approx(math.sqrt(math.pi), rel=1e-12)


@pytest.mark.parametrize("x", [0.5, 1.0, 2.5, 10.0, 100.0])
def test_log_gamma_matches_reference(x):
    assert Utils.log_gamma(x) == pytest.approx(math.lgamma(x), rel=1e-12)


@pytest.mark.parametrize("x", [0.5, 1.5, 4.0, 9.0])
def test_log_gamma_is_log_of_gamma(x):
    assert Utils.log_gamma(x) == pytest.approx(math.log(Utils.gamma(x)), **ITERATIVE)


@pytest.mark.parametrize("x", [1.5, 3.0, 7.25])
def test_gamma_recurrence(x):
    """Gamma(x + 1) == x * Gamma(x)"""
    assert Utils.gamma(x + 1.0) == pytest.approx(x * Utils.gamma(x), rel=1e-10)


# ---------------------------------------------------------------------------
# Numerical edge cases
#
# Regressions for confirmed defects. Each docstring states what the backend
# did before the fix, and every expected value is derived independently -- from
# a closed form, exact rational arithmetic, or a numerically stable
# rearrangement -- rather than captured from a previous run.
# ---------------------------------------------------------------------------


def test_factorial_returns_infinity_immediately_past_overflow():
    """
    factorial kept multiplying after the product reached infinity, so an
    absurd argument burned time to no purpose. 171! is the first factorial a
    double cannot hold, so anything above that is infinity without iterating.
    """
    start = time.perf_counter()
    got = Utils.factorial(10_000_000)
    elapsed = time.perf_counter() - start
    assert math.isinf(got)
    assert elapsed < 0.5, f"took {elapsed:.2f}s; it is still multiplying past infinity"


def test_factorial_overflow_boundary():
    """170! is the largest representable factorial; 171! is not."""
    assert math.isfinite(Utils.factorial(170))
    assert math.isinf(Utils.factorial(171))
    assert Utils.factorial(20) == pytest.approx(float(math.factorial(20)), rel=1e-15)


def test_choose_reaches_the_top_of_the_double_range():
    """The product overflowed one step before the division brought it back, giving inf."""
    assert Utils.choose(1023, 511) == pytest.approx(float(math.comb(1023, 511)), rel=1e-12, abs=0.0)


def test_binomial_returns_promptly_for_huge_n():
    """The term-by-term sum was quadratic in n and never came back; (0.5 + 0.5)^n is 1."""
    assert Utils.binomial(2 ** 32 - 1, 0.5, 0.5) == 1.0


@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_distances_survive_extreme_magnitudes(scale):
    """Squaring overflowed to inf or underflowed to 0 although the distance is representable."""
    assert Utils.euclidean_distance([3 * scale, 0.0], [0.0, 4 * scale]) == pytest.approx(5 * scale, rel=1e-14, abs=0.0)
    assert Utils.cosine_similarity([scale, scale], [scale, 0.0]) == pytest.approx(math.sqrt(0.5), rel=1e-14, abs=0.0)


def test_cosine_similarity_never_leaves_its_range():
    """Rounding put parallel vectors just past 1, where acos() is NaN."""
    rng = np.random.default_rng(0)
    for _ in range(500):
        x = rng.normal(size=5)
        assert -1.0 <= Utils.cosine_similarity(x.tolist(), (x * -rng.random()).tolist()) <= 1.0


def test_impossible_probabilities_give_nan():
    """P(B) below P(B|A) P(A), or a partition summing past 1, once returned a "probability" above 1."""
    assert math.isnan(Utils.bayes_rule(0.9, 0.9, 0.1))
    assert math.isnan(Utils.law_of_total_probability([0.9, 0.9], [1.0, 1.0]))


def test_law_of_total_probability_allows_rounding():
    """Ten priors of 0.1 sum to just under or over 1, which is still a partition."""
    assert Utils.law_of_total_probability([0.1] * 10, [1.0] * 10) == pytest.approx(1.0, rel=1e-15, abs=0.0)


@pytest.mark.parametrize("view", [np.s_[::2], np.s_[::-1]])
def test_batch_functions_accept_strided_views(view):
    """Slices share memory with their base array, and were refused as "not contiguous"."""
    x = np.linspace(-3.0, 3.0, 12)[view]
    assert Utils.sigmoid_cpu(x).tolist() == [Utils.sigmoid(v) for v in x]


@pytest.mark.skipif(not Utils.is_cuda_available(), reason="needs a CUDA build and device")
@pytest.mark.parametrize("arrange", [np.asfortranarray, lambda a: a[::-1], lambda a: a[::2, ::2]])
def test_cuda_distances_respect_memory_layout(arrange):
    """The rows were read as if packed in C order, so other layouts gave wrong values or read past the array."""
    rng = np.random.default_rng(0)
    x, y = arrange(rng.normal(size=(8, 6))), arrange(rng.normal(size=(8, 6)))
    want = [Utils.euclidean_distance(a.tolist(), b.tolist()) for a, b in zip(x, y)]
    assert Utils.euclidean_distance_cuda(x, y).tolist() == pytest.approx(want, rel=1e-14)


@pytest.mark.skipif(not Utils.is_cuda_available(), reason="needs a CUDA build and device")
def test_cuda_matches_cpu_at_extreme_magnitudes():
    """The GPU distances overflow, underflow and clamp exactly as the CPU ones do."""
    x, y = [[3e200, 0.0], [1e-200, 2e-200]], [[0.0, 4e200], [2e-200, 1e-200]]
    for gpu, cpu in ((Utils.euclidean_distance_cuda, Utils.euclidean_distance),
                     (Utils.cosine_similarity_cuda, Utils.cosine_similarity)):
        want = [cpu(a, b) for a, b in zip(x, y)]
        assert gpu(np.array(x), np.array(y)).tolist() == pytest.approx(want, rel=1e-14, abs=0.0)


CUDA_DISTANCES = [(getattr(Utils, f"{name}_cuda"), getattr(Utils, name))
                  for name in ("euclidean_distance", "manhattan_distance", "cosine_similarity")]


def _rows(fn, x, y):
    return [fn(a.tolist(), b.tolist()) for a, b in zip(x, y)]


@pytest.mark.skipif(not Utils.is_cuda_available(), reason="needs a CUDA build and device")
@pytest.mark.parametrize("dims", [1, 3, 31, 32, 33, 100, 1000])
@pytest.mark.parametrize("pairs", [1, 9, 300])
@pytest.mark.parametrize("gpu, cpu", CUDA_DISTANCES)
def test_cuda_distances_match_cpu_at_any_length(gpu, cpu, dims, pairs):
    """Vectors of 32 or more are split across a warp, shorter ones are not."""
    x, y = np.random.default_rng(dims).uniform(0.1, 1.0, size=(2, pairs, dims))
    assert gpu(x, y).tolist() == pytest.approx(_rows(cpu, x, y), rel=1e-13)


@pytest.mark.skipif(not Utils.is_cuda_available(), reason="needs a CUDA build and device")
@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("dims", [5, 70])
@pytest.mark.parametrize("gpu, cpu", CUDA_DISTANCES)
def test_cuda_distances_only_spoil_the_bad_row(gpu, cpu, dims, bad):
    x, y = np.random.default_rng(1).uniform(0.1, 1.0, size=(2, 4, dims))
    x[1, -1] = y[2, dims // 2] = bad
    got = gpu(x, y)
    assert np.isnan(got).tolist() == [False, True, True, False]
    assert got[[0, 3]].tolist() == pytest.approx(_rows(cpu, x[[0, 3]], y[[0, 3]]), rel=1e-13)


@pytest.mark.skipif(not Utils.is_cuda_available(), reason="needs a CUDA build and device")
@pytest.mark.parametrize("scale", [1e200, 1e-200])
def test_long_cuda_distances_survive_extreme_magnitudes(scale):
    x, y = scale * np.random.default_rng(2).uniform(0.1, 1.0, size=(2, 3, 100))
    for gpu, cpu in CUDA_DISTANCES:
        assert gpu(x, y).tolist() == pytest.approx(_rows(cpu, x, y), rel=1e-13, abs=0.0)


@pytest.mark.skipif(not Utils.is_cuda_available(), reason="needs a CUDA build and device")
def test_cuda_distances_share_buffers_safely_between_threads():
    rng = np.random.default_rng(3)
    jobs = [(gpu, *rng.uniform(0.1, 1.0, size=(2, pairs, 64)))
            for pairs in (10, 5_000, 200, 20_000) for gpu, _ in CUDA_DISTANCES] * 4
    want = [gpu(x, y) for gpu, x, y in jobs]
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda job: job[0](job[1], job[2]), jobs))
    assert all(np.array_equal(a, b) for a, b in zip(got, want))
