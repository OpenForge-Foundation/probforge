"""Every benchmark case, declared once.

A case names the public method it covers, builds its input, and lists every way
to compute the answer. Timing, accuracy checks and reports all read this list.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import special as sp, stats as sps

import probforge._probforge as core
from probforge import (Bernoulli, Beta, Binomial, ChiSquare, DiscreteUniform, Exponential, Gamma, Geometric,
                       Hypergeometric, NegativeBinomial, Normal, Poisson, Uniform, Utils)

CPU, CUDA = "probforge", "probforge-cuda"
DIRECT, STATS = "direct", "scipy.stats"
OURS = (CPU, CUDA)

SCALAR = 1
SCALAR_CALLS = 200
PAIR_DIM = 128


@dataclass(frozen=True)
class Case:
    name: str
    covers: tuple[str, ...]
    impls: dict[str, Callable]
    make_input: Callable[[np.random.Generator, int], object]
    scalar: bool = True
    array: bool = True
    max_n: int = 10_000_000
    # config key whose CPU/GPU threshold decides which device the public method uses.
    threshold_key: str | None = None
    # False for random draws, which have no single right answer.
    check: bool = True
    rtol: float = 1e-9

    def sizes(self, wanted) -> list[int]:
        return [n for n in wanted if n <= self.max_n and (self.scalar if n == SCALAR else self.array)]

    def labels(self, n: int) -> list[str]:
        return [label for label in self.impls if not (n == SCALAR and label == CUDA)]


def _name(method: str, variant: str) -> str:
    return f"{method}[{variant}]" if variant else method


def batch(method, fn, make_input, direct, stats=None, variant="", **kw) -> Case:
    """A public method that takes a number or an array, on the CPU or the GPU."""
    key = method.lower().replace(".", "_")
    impls = {CPU: fn}
    if hasattr(core, f"{key}_cuda"):
        impls[CUDA] = fn
    impls[DIRECT] = direct
    if stats:
        impls[STATS] = stats
    return Case(_name(method, variant), (method,), impls, make_input, threshold_key=key, **kw)


def scalar(method, fn, make_input, direct, stats=None, variant="", **kw) -> Case:
    """A public method that only takes one value per call."""
    impls = {CPU: fn, DIRECT: direct}
    if stats:
        impls[STATS] = stats
    return Case(_name(method, variant), (method,), impls, make_input, array=False, **kw)


def split(name, cpu, cuda_name, cuda, make_input, direct) -> Case:
    """A Utils function whose CPU and GPU versions have separate names."""
    impls = {CPU: cpu}
    if hasattr(core, cuda_name):
        impls[CUDA] = cuda
    impls[DIRECT] = direct
    return Case(f"Utils.{name}", (f"Utils.{name}", f"Utils.{cuda_name}"), impls, make_input, scalar=False)


def distance(name, direct) -> Case:
    """The CPU version takes one pair of vectors, the GPU version a whole batch."""
    one_pair, many = getattr(Utils, name), getattr(Utils, f"{name}_cuda")
    return split(name, lambda xy: [one_pair(a, b) for a, b in zip(*xy)],
                 f"{name}_cuda", lambda xy: many(*xy), pairs, direct)


def draws(method, sample, numpy_draw) -> list[Case]:
    """One draw at a time, then a whole array, which probforge can only do in a loop."""
    generator = np.random.default_rng(11)
    return [
        Case(_name(method, "single"), (method,),
             {CPU: lambda _: sample(), DIRECT: lambda _: numpy_draw(generator, None)},
             lambda rng, n: np.zeros(n), array=False, check=False),
        Case(_name(method, "bulk"), (method,),
             {CPU: lambda n: [sample() for _ in range(n)], DIRECT: lambda n: numpy_draw(generator, n)},
             lambda rng, n: n, scalar=False, max_n=10_000, check=False),
    ]


# Inputs
def z(rng, n): return rng.normal(size=n)
def positive(rng, n): return np.abs(rng.normal(3.0, 1.5, n)) + 0.05
def unit(rng, n): return rng.uniform(0.01, 0.99, n)
def lower_unit(rng, n): return rng.uniform(0.01, 0.4, n)
def small_t(rng, n): return rng.uniform(0.05, 0.3, n)
def near_zero(rng, n): return rng.uniform(1e-10, 1e-8, n)
def bits(rng, n): return rng.integers(0, 2, n)
def whole(low, high): return lambda rng, n: rng.integers(low, high + 1, n)
def counts(rate): return lambda rng, n: rng.poisson(rate, n)
def pairs(rng, n): return rng.uniform(size=(2, max(1, n // PAIR_DIM), PAIR_DIM))


SQRT_2PI = math.sqrt(2.0 * math.pi)
HYPER = dict(M=500, n=60, N=50)


def hyper_pmf(k): return math.comb(60, k) * math.comb(440, 50 - k) / math.comb(500, 50)
def hyper_mgf(t): return sum(math.exp(t * k) * hyper_pmf(k) for k in range(51))
def poisson_pmf(rate): return lambda k: np.exp(sp.xlogy(k, rate) - rate - sp.gammaln(k + 1.0))


normal, expon, bern = Normal(0, 1), Exponential(2), Bernoulli(0.3)
wide, uniform01 = Uniform(-3, 3), Uniform(0, 1)
poisson, busy = Poisson(4), Poisson(1000)
beta, binom, chi2 = Beta(2, 5), Binomial(40, 0.3), ChiSquare(6)
dice, gamma, big_gamma = DiscreteUniform(1, 6), Gamma(3, 2), Gamma(1e6, 1)
geom, nbinom, hyper = Geometric(0.3), NegativeBinomial(5, 0.3), Hypergeometric(500, 60, 50)

CASES: list[Case] = [
    batch("Normal.pdf", normal.pdf, z, lambda x: np.exp(-0.5 * x * x) / SQRT_2PI, sps.norm.pdf),
    batch("Normal.logpdf", normal.logpdf, z, lambda x: -0.5 * x * x - math.log(SQRT_2PI), sps.norm.logpdf),
    batch("Normal.cdf", normal.cdf, z, sp.ndtr, sps.norm.cdf),
    batch("Normal.cdf", normal.cdf, lambda rng, n: rng.uniform(-35, -6, n), sp.ndtr, sps.norm.cdf, "far tail"),
    batch("Normal.mgf", normal.mgf, small_t, lambda t: np.exp(0.5 * t * t)),
    batch("Normal.cgf", normal.cgf, small_t, lambda t: 0.5 * t * t),

    batch("Exponential.pdf", expon.pdf, positive, lambda x: 2.0 * np.exp(-2.0 * x),
          lambda x: sps.expon.pdf(x, scale=0.5)),
    batch("Exponential.cdf", expon.cdf, positive, lambda x: -np.expm1(-2.0 * x),
          lambda x: sps.expon.cdf(x, scale=0.5)),
    batch("Exponential.cdf", expon.cdf, near_zero, lambda x: -np.expm1(-2.0 * x),
          lambda x: sps.expon.cdf(x, scale=0.5), "near zero"),
    batch("Exponential.mgf", expon.mgf, small_t, lambda t: 2.0 / (2.0 - t)),
    batch("Exponential.cgf", expon.cgf, small_t, lambda t: -np.log1p(-0.5 * t)),

    batch("Uniform.pdf", wide.pdf, z, lambda x: np.where((x >= -3) & (x <= 3), 1 / 6, 0.0),
          lambda x: sps.uniform.pdf(x, -3, 6)),
    batch("Uniform.cdf", wide.cdf, z, lambda x: np.clip((x + 3) / 6, 0, 1), lambda x: sps.uniform.cdf(x, -3, 6)),
    batch("Uniform.mgf", uniform01.mgf, small_t, lambda t: np.expm1(t) / t),
    batch("Uniform.mgf", uniform01.mgf, near_zero, lambda t: np.expm1(t) / t, variant="near zero"),
    batch("Uniform.cgf", uniform01.cgf, small_t, lambda t: np.log(np.expm1(t) / t)),

    batch("Poisson.pmf", poisson.pmf, counts(4), poisson_pmf(4.0), lambda k: sps.poisson.pmf(k, 4)),
    batch("Poisson.pmf", busy.pmf, counts(1000), poisson_pmf(1000.0), lambda k: sps.poisson.pmf(k, 1000), "rate=1000"),
    batch("Poisson.cdf", poisson.cdf, counts(4), lambda k: sp.pdtr(k, 4.0), lambda k: sps.poisson.cdf(k, 4)),
    batch("Poisson.cdf", busy.cdf, counts(1000), lambda k: sp.pdtr(k, 1000.0), lambda k: sps.poisson.cdf(k, 1000),
          "rate=1000", max_n=10_000),
    batch("Poisson.mgf", poisson.mgf, small_t, lambda t: np.exp(4.0 * np.expm1(t))),
    batch("Poisson.cgf", poisson.cgf, small_t, lambda t: 4.0 * np.expm1(t)),
    batch("Poisson.cgf", poisson.cgf, near_zero, lambda t: 4.0 * np.expm1(t), variant="near zero"),

    batch("Bernoulli.pmf", bern.pmf, bits, lambda k: np.where(k == 1, 0.3, 0.7), lambda k: sps.bernoulli.pmf(k, 0.3)),
    batch("Bernoulli.cdf", bern.cdf, bits, lambda k: np.where(k >= 1, 1.0, 0.7), lambda k: sps.bernoulli.cdf(k, 0.3)),
    batch("Bernoulli.mgf", bern.mgf, small_t, lambda t: 0.7 + 0.3 * np.exp(t)),
    batch("Bernoulli.cgf", bern.cgf, small_t, lambda t: np.log1p(0.3 * np.expm1(t))),

    split("sigmoid_cpu", Utils.sigmoid_cpu, "sigmoid_cuda", Utils.sigmoid_cuda, z, sp.expit),
    split("logit_cpu", Utils.logit_cpu, "logit_cuda", Utils.logit_cuda, lower_unit, sp.logit),
    distance("euclidean_distance", lambda xy: np.linalg.norm(xy[0] - xy[1], axis=1)),
    distance("manhattan_distance", lambda xy: np.abs(xy[0] - xy[1]).sum(axis=1)),
    distance("cosine_similarity", lambda xy: (xy[0] * xy[1]).sum(axis=1)
             / (np.linalg.norm(xy[0], axis=1) * np.linalg.norm(xy[1], axis=1))),

    scalar("Beta.pdf_scalar", beta.pdf_scalar, unit, lambda x: 30 * x * (1 - x) ** 4, lambda x: sps.beta.pdf(x, 2, 5)),
    scalar("Beta.cdf_scalar", beta.cdf_scalar, unit, lambda x: sp.betainc(2, 5, x), lambda x: sps.beta.cdf(x, 2, 5)),

    scalar("Binomial.pmf_scalar", binom.pmf_scalar, whole(0, 40),
           lambda k: math.comb(40, k) * 0.3 ** k * 0.7 ** (40 - k), lambda k: sps.binom.pmf(k, 40, 0.3)),
    scalar("Binomial.logpmf_scalar", binom.logpmf_scalar, whole(0, 40),
           lambda k: math.log(math.comb(40, k)) + k * math.log(0.3) + (40 - k) * math.log(0.7),
           lambda k: sps.binom.logpmf(k, 40, 0.3)),
    scalar("Binomial.cdf_scalar", binom.cdf_scalar, whole(0, 40), lambda k: sp.bdtr(k, 40, 0.3),
           lambda k: sps.binom.cdf(k, 40, 0.3)),
    scalar("Binomial.mgf_scalar", binom.mgf_scalar, small_t, lambda t: (0.7 + 0.3 * math.exp(t)) ** 40),
    scalar("Binomial.cgf_scalar", binom.cgf_scalar, small_t, lambda t: 40 * math.log1p(0.3 * math.expm1(t))),

    scalar("ChiSquare.pdf", chi2.pdf, positive, lambda x: x * x * math.exp(-x / 2) / 16, lambda x: sps.chi2.pdf(x, 6)),
    scalar("ChiSquare.cdf", chi2.cdf, positive, lambda x: sp.gammainc(3, x / 2), lambda x: sps.chi2.cdf(x, 6)),
    scalar("ChiSquare.mgf_scalar", chi2.mgf_scalar, small_t, lambda t: (1 - 2 * t) ** -3),
    scalar("ChiSquare.cgf_scalar", chi2.cgf_scalar, small_t, lambda t: -3 * math.log1p(-2 * t)),

    scalar("DiscreteUniform.pmf", dice.pmf, whole(1, 6), lambda k: 1 / 6 if 1 <= k <= 6 else 0.0,
           lambda k: sps.randint.pmf(k, 1, 7)),
    scalar("DiscreteUniform.cdf", dice.cdf, whole(1, 6), lambda k: min(max(k, 0), 6) / 6,
           lambda k: sps.randint.cdf(k, 1, 7)),
    scalar("DiscreteUniform.mgf", dice.mgf, small_t, lambda t: sum(math.exp(t * k) for k in range(1, 7)) / 6),
    scalar("DiscreteUniform.cgf", dice.cgf, small_t,
           lambda t: math.log(sum(math.exp(t * k) for k in range(1, 7)) / 6)),

    scalar("Gamma.pmf_scalar", gamma.pmf_scalar, positive, lambda x: x * x * math.exp(-x / 2) / 16,
           lambda x: sps.gamma.pdf(x, 3, scale=2)),
    scalar("Gamma.cdf_scalar", gamma.cdf_scalar, positive, lambda x: sp.gammainc(3, x / 2),
           lambda x: sps.gamma.cdf(x, 3, scale=2)),
    scalar("Gamma.cdf_scalar", big_gamma.cdf_scalar, lambda rng, n: rng.normal(1e6, 1e3, n),
           lambda x: sp.gammainc(1e6, x), lambda x: sps.gamma.cdf(x, 1e6), "shape=1e6"),
    scalar("Gamma.mgf_scalar", gamma.mgf_scalar, small_t, lambda t: (1 - 2 * t) ** -3),
    scalar("Gamma.cgf_scalar", gamma.cgf_scalar, small_t, lambda t: -3 * math.log1p(-2 * t)),

    scalar("Geometric.pmf_scalar", geom.pmf_scalar, whole(1, 20), lambda k: 0.3 * 0.7 ** (k - 1),
           lambda k: sps.geom.pmf(k, 0.3)),
    scalar("Geometric.cdf_scalar", geom.cdf_scalar, whole(1, 20), lambda k: 1 - 0.7 ** k,
           lambda k: sps.geom.cdf(k, 0.3)),
    scalar("Geometric.mgf_scalar", geom.mgf_scalar, small_t, lambda t: 0.3 * math.exp(t) / (1 - 0.7 * math.exp(t))),
    scalar("Geometric.cgf_scalar", geom.cgf_scalar, small_t,
           lambda t: math.log(0.3) + t - math.log1p(-0.7 * math.exp(t))),

    scalar("NegativeBinomial.pmf_scalar", nbinom.pmf_scalar, whole(0, 40),
           lambda k: math.comb(k + 4, k) * 0.3 ** 5 * 0.7 ** k, lambda k: sps.nbinom.pmf(k, 5, 0.3)),
    scalar("NegativeBinomial.cdf_scalar", nbinom.cdf_scalar, whole(0, 40), lambda k: sp.nbdtr(k, 5, 0.3),
           lambda k: sps.nbinom.cdf(k, 5, 0.3)),
    scalar("NegativeBinomial.mgf_scalar", nbinom.mgf_scalar, small_t, lambda t: (0.3 / (1 - 0.7 * math.exp(t))) ** 5),
    scalar("NegativeBinomial.cgf_scalar", nbinom.cgf_scalar, small_t,
           lambda t: 5 * (math.log(0.3) - math.log1p(-0.7 * math.exp(t)))),

    scalar("Hypergeometric.pmf_scalar", hyper.pmf_scalar, whole(0, 20), hyper_pmf,
           lambda k: sps.hypergeom.pmf(k, **HYPER)),
    scalar("Hypergeometric.logpmf_scalar", hyper.logpmf_scalar, whole(0, 20), lambda k: math.log(hyper_pmf(k)),
           lambda k: sps.hypergeom.logpmf(k, **HYPER)),
    scalar("Hypergeometric.cdf_scalar", hyper.cdf_scalar, whole(0, 20),
           lambda k: sum(hyper_pmf(i) for i in range(k + 1)), lambda k: sps.hypergeom.cdf(k, **HYPER)),
    scalar("Hypergeometric.mgf_scalar", hyper.mgf_scalar, small_t, hyper_mgf),
    scalar("Hypergeometric.cgf_scalar", hyper.cgf_scalar, small_t, lambda t: math.log(hyper_mgf(t))),

    scalar("Utils.sigmoid", Utils.sigmoid, z, sp.expit),
    scalar("Utils.logit", Utils.logit, lower_unit, sp.logit),
    scalar("Utils.gamma", Utils.gamma, positive, math.gamma),
    scalar("Utils.log_gamma", Utils.log_gamma, lambda rng, n: rng.uniform(3, 100, n), math.lgamma),
    scalar("Utils.factorial", Utils.factorial, whole(0, 100), math.factorial),
    scalar("Utils.choose", lambda k: Utils.choose(60, k), whole(0, 60), lambda k: math.comb(60, k)),

    *draws("Bernoulli.sample", bern.sample, lambda g, n: g.binomial(1, 0.3, n)),
    *draws("Beta.sample", beta.sample, lambda g, n: g.beta(2, 5, n)),
    *draws("Binomial.sample", binom.sample, lambda g, n: g.binomial(40, 0.3, n)),
    *draws("ChiSquare.sample", chi2.sample, lambda g, n: g.chisquare(6, n)),
    *draws("DiscreteUniform.sample", dice.sample, lambda g, n: g.integers(1, 7, n)),
    *draws("Exponential.sample", expon.sample, lambda g, n: g.exponential(0.5, n)),
    *draws("Gamma.sample", gamma.sample, lambda g, n: g.gamma(3, 2, n)),
    *draws("Geometric.sample", geom.sample, lambda g, n: g.geometric(0.3, n)),
    *draws("Hypergeometric.sample", hyper.sample, lambda g, n: g.hypergeometric(60, 440, 50, n)),
    *draws("NegativeBinomial.sample", nbinom.sample, lambda g, n: g.negative_binomial(5, 0.3, n)),
    *draws("Normal.sample", normal.sample, lambda g, n: g.normal(size=n)),
    *draws("Normal.log_sample", Normal(10, 1).log_sample, lambda g, n: np.log(g.normal(10, 1, n))),
    *draws("Poisson.sample", poisson.sample, lambda g, n: g.poisson(4, n)),
    *draws("Uniform.sample", uniform01.sample, lambda g, n: g.uniform(size=n)),
]

# Public methods left out on purpose. tests/python/test_benchmark_suite.py fails for anything in neither list.
NOT_TIMED = {
    "mean": "one-line arithmetic",
    "variance": "one-line arithmetic",
    "stddev": "one-line arithmetic",
    "support": "one-line arithmetic",
    "is_cuda_available": "not a computation",
    "Normal.z_score": "one-line arithmetic",
    "Utils.bayes_rule": "one-line arithmetic",
    "Utils.binomial": "loops over Utils.choose",
    "Utils.chebyshev_bound": "one-line arithmetic",
    "Utils.coefficient_of_variation": "one-line arithmetic",
    "Utils.covariance": "one-line arithmetic",
    "Utils.law_of_total_probability": "one-line arithmetic",
    "Utils.permutation": "one-line loop, like Utils.factorial",
}
