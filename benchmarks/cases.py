"""Every benchmark case, declared once.

A case names the public method it covers, builds its input, and lists every way
to compute the answer. Timing, accuracy checks and reports all read this list.

A rival is the fastest version we know of that plays by probforge's rules: it
works for any parameter values and prepares nothing before the call. It may skip
input checks, which probforge does not.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import special as sp, stats as sps

import probforge._probforge as core
from probforge import (Bernoulli, Beta, Binomial, ChiSquare, DiscreteUniform, Exponential, Gamma, Geometric,
                       Hypergeometric, NegativeBinomial, Normal, Poisson, Uniform, Utils)

CPU, CUDA = "probforge", "probforge-cuda"
DIRECT, LOOKUP, STATS = "direct", "lookup table", "scipy.stats"
OURS = (CPU, CUDA)

SCALAR = 1
SCALAR_CALLS = 200
PAIR_DIM = 128


@dataclass(frozen=True)
class Case:
    name: str
    covers: tuple[str, ...]
    make_input: Callable[[np.random.Generator, int], np.ndarray]
    # Ways to compute one value, and ways to compute a whole array.
    single: dict[str, Callable] | None = None
    array: dict[str, Callable] | None = None
    max_n: int = 10_000_000
    # config key whose CPU/GPU threshold decides which device the public method uses.
    threshold_key: str | None = None
    # False for random draws, which have no single right answer.
    check: bool = True
    rtol: float = 1e-9

    def impls(self, n: int) -> dict[str, Callable] | None:
        return self.single if n == SCALAR else self.array

    def sizes(self, wanted) -> list[int]:
        return [n for n in wanted if n <= self.max_n and self.impls(n)]


def _name(method: str, variant: str) -> str:
    return f"{method}[{variant}]" if variant else method


def _some(**impls) -> dict[str, Callable]:
    labels = dict(cpu=CPU, cuda=CUDA, direct=DIRECT, lookup=LOOKUP, stats=STATS)
    return {labels[k]: fn for k, fn in impls.items() if fn}


def batch(method, fn, make_input, one, many, stats=None, lookup=None, variant="", **kw) -> Case:
    """A public method that takes a number or an array, on the CPU or the GPU."""
    key = method.lower().replace(".", "_")
    cuda = fn if hasattr(core, f"{key}_cuda") else None
    return Case(_name(method, variant), (method,), make_input,
                single=_some(cpu=fn, direct=one, stats=stats),
                array=_some(cpu=fn, cuda=cuda, direct=many, lookup=lookup, stats=stats),
                threshold_key=key, **kw)


def scalar(method, fn, make_input, one, stats=None, variant="") -> Case:
    """A public method that only takes one value per call."""
    return Case(_name(method, variant), (method,), make_input, single=_some(cpu=fn, direct=one, stats=stats))


def split(name, cpu, cuda_name, cuda, make_input, many) -> Case:
    """A Utils function whose CPU and GPU versions have separate names."""
    return Case(f"Utils.{name}", (f"Utils.{name}", f"Utils.{cuda_name}"), make_input,
                array=_some(cpu=cpu, cuda=cuda if hasattr(core, cuda_name) else None, direct=many))


def distance(name, many) -> Case:
    """The CPU version takes one pair of vectors, the GPU version a whole batch."""
    one_pair, batched = getattr(Utils, name), getattr(Utils, f"{name}_cuda")
    return split(name, lambda xy: [one_pair(a, b) for a, b in zip(*xy)],
                 f"{name}_cuda", lambda xy: batched(*xy), pairs, many)


def draws(method, sample, one, many) -> Case:
    """One random value, or an array of them, which probforge can only fill in a loop."""
    return Case(method, (method,), lambda rng, n: np.zeros(n),
                single={CPU: lambda _: sample(), DIRECT: lambda _: one()},
                array={CPU: lambda x: [sample() for _ in range(len(x))], DIRECT: lambda x: many(len(x))},
                max_n=10_000, check=False)


# Inputs
def around_mean(rng, n): return rng.normal(MU, SIGMA, n)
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


# Parameters. Rivals read these on every call, so none gets a shortcut for easy values.
SQRT_2PI = math.sqrt(2.0 * math.pi)
MU, SIGMA = 0.5, 1.5
RATE = 2.0
LOW, HIGH = -1.0, 4.0
P = 0.3
LAM, BIG_LAM = 4.0, 1000.0
ALPHA, BETA = 2.0, 5.0
TRIALS = 40
DF = 6.0
FIRST, LAST = 1, 6
SHAPE, SCALE, BIG_SHAPE = 3.0, 2.0, 1e6
NEEDED = 5
POPULATION, MARKED, DRAWN = 500, 60, 50


# Array rivals. They write into one buffer where they can, since fresh arrays are slow to allocate.
def normal_logpdf(x):
    y = x - MU
    y *= y
    y *= -0.5 / SIGMA ** 2
    y -= math.log(SIGMA * SQRT_2PI)
    return y


def normal_pdf(x):
    y = x - MU
    y *= y
    y *= -0.5 / SIGMA ** 2
    np.exp(y, out=y)
    y *= 1 / (SIGMA * SQRT_2PI)
    return y


def normal_cdf(x):
    y = x - MU
    y /= SIGMA
    return sp.ndtr(y, out=y)


def normal_cgf(t):
    y = t * (0.5 * SIGMA ** 2)
    y += MU
    y *= t
    return y


def normal_mgf(t):
    y = normal_cgf(t)
    return np.exp(y, out=y)


def expon_pdf(x):
    y = x * -RATE
    np.exp(y, out=y)
    y *= RATE
    return y


def expon_cdf(x):
    y = x * -RATE
    np.expm1(y, out=y)
    return np.negative(y, out=y)


def expon_mgf(t):
    y = RATE - t
    return np.divide(RATE, y, out=y)


def expon_cgf(t):
    y = t * (-1 / RATE)
    np.log1p(y, out=y)
    return np.negative(y, out=y)


def uniform_cdf(x):
    y = x - LOW
    y *= 1 / (HIGH - LOW)
    return np.clip(y, 0.0, 1.0, out=y)


def uniform_mgf(t):
    w = t * (HIGH - LOW)
    y = np.expm1(w)
    y /= w
    y *= np.exp(np.multiply(t, LOW, out=w), out=w)
    return y


def uniform_cgf(t):
    w = t * (HIGH - LOW)
    y = np.expm1(w)
    y /= w
    np.log(y, out=y)
    y += np.multiply(t, LOW, out=w)
    return y


def poisson_pmf(k, rate):
    y = k * math.log(rate)
    y -= rate
    y -= sp.gammaln(k + 1.0)
    return np.exp(y, out=y)


def poisson_cgf(t):
    y = np.expm1(t)
    y *= LAM
    return y


def poisson_mgf(t):
    y = poisson_cgf(t)
    return np.exp(y, out=y)


def by_count(fn, rate):
    """Counts repeat, so work out each distinct one once and look the rest up."""
    return lambda k: fn(np.arange(k.max() + 1), rate)[k]


def bernoulli_mgf(t):
    y = np.exp(t)
    y *= P
    y += 1 - P
    return y


def bernoulli_cgf(t):
    y = np.expm1(t)
    y *= P
    return np.log1p(y, out=y)


def euclidean(xy):
    d = xy[0] - xy[1]
    return np.sqrt(np.vecdot(d, d))


def manhattan(xy):
    d = xy[0] - xy[1]
    return np.abs(d, out=d).sum(axis=1)


def cosine(xy):
    x, y = xy
    return np.vecdot(x, y) / np.sqrt(np.vecdot(x, x) * np.vecdot(y, y))


# Single-value rivals too long for one line.
def log_choose(n, k): return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def hyper_logpmf(k):
    return log_choose(MARKED, k) + log_choose(POPULATION - MARKED, DRAWN - k) - log_choose(POPULATION, DRAWN)


def hyper_sum(top, weight=1.0):
    """Sum pmf(k) * weight**k up to top, stepping from each term to the next."""
    k = max(0, DRAWN - (POPULATION - MARKED))
    term = total = math.exp(hyper_logpmf(k)) * weight ** k
    while k < min(top, MARKED, DRAWN):
        term *= weight * (MARKED - k) * (DRAWN - k) / ((k + 1) * (POPULATION - MARKED - DRAWN + k + 1))
        total += term
        k += 1
    return total


def dice_cgf(t):
    n = LAST - FIRST + 1
    return FIRST * t + math.log(math.expm1(n * t) / (n * math.expm1(t)))


def gamma_pdf(x, shape, scale):
    return math.exp((shape - 1) * math.log(x) - x / scale - math.lgamma(shape) - shape * math.log(scale))


def beta_pdf(x):
    return math.exp((ALPHA - 1) * math.log(x) + (BETA - 1) * math.log1p(-x)
                    + math.lgamma(ALPHA + BETA) - math.lgamma(ALPHA) - math.lgamma(BETA))


GEN = np.random.default_rng(11)
HYPER = dict(M=POPULATION, n=MARKED, N=DRAWN)

normal, expon, bern, flat = Normal(MU, SIGMA), Exponential(RATE), Bernoulli(P), Uniform(LOW, HIGH)
poisson, busy = Poisson(LAM), Poisson(BIG_LAM)
beta, binom, chi2 = Beta(ALPHA, BETA), Binomial(TRIALS, P), ChiSquare(int(DF))
dice, gamma, big_gamma = DiscreteUniform(FIRST, LAST), Gamma(SHAPE, SCALE), Gamma(BIG_SHAPE, 1)
geom, nbinom, hyper = Geometric(P), NegativeBinomial(NEEDED, P), Hypergeometric(POPULATION, MARKED, DRAWN)

CASES: list[Case] = [
    batch("Normal.pdf", normal.pdf, around_mean,
          lambda x: math.exp(-0.5 * ((x - MU) / SIGMA) ** 2) / (SIGMA * SQRT_2PI), normal_pdf,
          lambda x: sps.norm.pdf(x, MU, SIGMA)),
    batch("Normal.logpdf", normal.logpdf, around_mean,
          lambda x: -0.5 * ((x - MU) / SIGMA) ** 2 - math.log(SIGMA * SQRT_2PI), normal_logpdf,
          lambda x: sps.norm.logpdf(x, MU, SIGMA)),
    batch("Normal.cdf", normal.cdf, around_mean, lambda x: sp.ndtr((x - MU) / SIGMA), normal_cdf,
          lambda x: sps.norm.cdf(x, MU, SIGMA)),
    batch("Normal.cdf", normal.cdf, lambda rng, n: rng.uniform(-50, -9, n), lambda x: sp.ndtr((x - MU) / SIGMA),
          normal_cdf, lambda x: sps.norm.cdf(x, MU, SIGMA), variant="far tail"),
    batch("Normal.mgf", normal.mgf, small_t, lambda t: math.exp(t * (MU + 0.5 * SIGMA ** 2 * t)), normal_mgf),
    batch("Normal.cgf", normal.cgf, small_t, lambda t: t * (MU + 0.5 * SIGMA ** 2 * t), normal_cgf),

    batch("Exponential.pdf", expon.pdf, positive, lambda x: RATE * math.exp(-RATE * x), expon_pdf,
          lambda x: sps.expon.pdf(x, scale=1 / RATE)),
    batch("Exponential.cdf", expon.cdf, positive, lambda x: -math.expm1(-RATE * x), expon_cdf,
          lambda x: sps.expon.cdf(x, scale=1 / RATE)),
    batch("Exponential.cdf", expon.cdf, near_zero, lambda x: -math.expm1(-RATE * x), expon_cdf,
          lambda x: sps.expon.cdf(x, scale=1 / RATE), variant="near zero"),
    batch("Exponential.mgf", expon.mgf, small_t, lambda t: RATE / (RATE - t), expon_mgf),
    batch("Exponential.cgf", expon.cgf, small_t, lambda t: -math.log1p(-t / RATE), expon_cgf),

    batch("Uniform.pdf", flat.pdf, z, lambda x: 1 / (HIGH - LOW) if LOW <= x <= HIGH else 0.0,
          lambda x: np.where((x >= LOW) & (x <= HIGH), 1 / (HIGH - LOW), 0.0),
          lambda x: sps.uniform.pdf(x, LOW, HIGH - LOW)),
    batch("Uniform.cdf", flat.cdf, z,
          lambda x: 0.0 if x <= LOW else 1.0 if x >= HIGH else (x - LOW) / (HIGH - LOW), uniform_cdf,
          lambda x: sps.uniform.cdf(x, LOW, HIGH - LOW)),
    batch("Uniform.mgf", flat.mgf, small_t,
          lambda t: math.exp(LOW * t) * math.expm1((HIGH - LOW) * t) / ((HIGH - LOW) * t), uniform_mgf),
    batch("Uniform.mgf", flat.mgf, near_zero,
          lambda t: math.exp(LOW * t) * math.expm1((HIGH - LOW) * t) / ((HIGH - LOW) * t), uniform_mgf,
          variant="near zero"),
    batch("Uniform.cgf", flat.cgf, small_t,
          lambda t: LOW * t + math.log(math.expm1((HIGH - LOW) * t) / ((HIGH - LOW) * t)), uniform_cgf),

    batch("Poisson.pmf", poisson.pmf, counts(LAM), lambda k: math.exp(k * math.log(LAM) - LAM - math.lgamma(k + 1)),
          lambda k: poisson_pmf(k, LAM), lambda k: sps.poisson.pmf(k, LAM), by_count(poisson_pmf, LAM)),
    batch("Poisson.pmf", busy.pmf, counts(BIG_LAM),
          lambda k: math.exp(k * math.log(BIG_LAM) - BIG_LAM - math.lgamma(k + 1)),
          lambda k: poisson_pmf(k, BIG_LAM), lambda k: sps.poisson.pmf(k, BIG_LAM), by_count(poisson_pmf, BIG_LAM),
          variant="rate=1000"),
    batch("Poisson.cdf", poisson.cdf, counts(LAM), lambda k: sp.pdtr(k, LAM), lambda k: sp.pdtr(k, LAM),
          lambda k: sps.poisson.cdf(k, LAM), by_count(sp.pdtr, LAM)),
    batch("Poisson.cdf", busy.cdf, counts(BIG_LAM), lambda k: sp.pdtr(k, BIG_LAM), lambda k: sp.pdtr(k, BIG_LAM),
          lambda k: sps.poisson.cdf(k, BIG_LAM), by_count(sp.pdtr, BIG_LAM), variant="rate=1000", max_n=1_000_000),
    batch("Poisson.mgf", poisson.mgf, small_t, lambda t: math.exp(LAM * math.expm1(t)), poisson_mgf),
    batch("Poisson.cgf", poisson.cgf, small_t, lambda t: LAM * math.expm1(t), poisson_cgf),
    batch("Poisson.cgf", poisson.cgf, near_zero, lambda t: LAM * math.expm1(t), poisson_cgf, variant="near zero"),

    batch("Bernoulli.pmf", bern.pmf, bits, lambda k: P if k == 1 else 1 - P if k == 0 else 0.0,
          lambda k: np.where(k == 1, P, 1 - P), lambda k: sps.bernoulli.pmf(k, P)),
    batch("Bernoulli.cdf", bern.cdf, bits, lambda k: 1.0 if k >= 1 else 1 - P if k >= 0 else 0.0,
          lambda k: np.where(k >= 1, 1.0, 1 - P), lambda k: sps.bernoulli.cdf(k, P)),
    batch("Bernoulli.mgf", bern.mgf, small_t, lambda t: 1 - P + P * math.exp(t), bernoulli_mgf),
    batch("Bernoulli.cgf", bern.cgf, small_t, lambda t: math.log1p(P * math.expm1(t)), bernoulli_cgf),

    split("sigmoid_cpu", Utils.sigmoid_cpu, "sigmoid_cuda", Utils.sigmoid_cuda, z, sp.expit),
    split("logit_cpu", Utils.logit_cpu, "logit_cuda", Utils.logit_cuda, lower_unit, sp.logit),
    distance("euclidean_distance", euclidean),
    distance("manhattan_distance", manhattan),
    distance("cosine_similarity", cosine),

    scalar("Beta.pdf_scalar", beta.pdf_scalar, unit, beta_pdf, lambda x: sps.beta.pdf(x, ALPHA, BETA)),
    scalar("Beta.cdf_scalar", beta.cdf_scalar, unit, lambda x: sp.betainc(ALPHA, BETA, x),
           lambda x: sps.beta.cdf(x, ALPHA, BETA)),

    scalar("Binomial.pmf_scalar", binom.pmf_scalar, whole(0, TRIALS),
           lambda k: math.comb(TRIALS, k) * P ** k * (1 - P) ** (TRIALS - k), lambda k: sps.binom.pmf(k, TRIALS, P)),
    scalar("Binomial.logpmf_scalar", binom.logpmf_scalar, whole(0, TRIALS),
           lambda k: math.log(math.comb(TRIALS, k)) + k * math.log(P) + (TRIALS - k) * math.log1p(-P),
           lambda k: sps.binom.logpmf(k, TRIALS, P)),
    scalar("Binomial.cdf_scalar", binom.cdf_scalar, whole(0, TRIALS), lambda k: sp.bdtr(k, TRIALS, P),
           lambda k: sps.binom.cdf(k, TRIALS, P)),
    scalar("Binomial.mgf_scalar", binom.mgf_scalar, small_t, lambda t: (1 - P + P * math.exp(t)) ** TRIALS),
    scalar("Binomial.cgf_scalar", binom.cgf_scalar, small_t, lambda t: TRIALS * math.log1p(P * math.expm1(t))),

    scalar("ChiSquare.pdf", chi2.pdf, positive, lambda x: gamma_pdf(x, DF / 2, 2.0), lambda x: sps.chi2.pdf(x, DF)),
    scalar("ChiSquare.cdf", chi2.cdf, positive, lambda x: sp.gammainc(DF / 2, x / 2), lambda x: sps.chi2.cdf(x, DF)),
    scalar("ChiSquare.mgf_scalar", chi2.mgf_scalar, small_t, lambda t: (1 - 2 * t) ** (-DF / 2)),
    scalar("ChiSquare.cgf_scalar", chi2.cgf_scalar, small_t, lambda t: -DF / 2 * math.log1p(-2 * t)),

    scalar("DiscreteUniform.pmf", dice.pmf, whole(FIRST, LAST),
           lambda k: 1 / (LAST - FIRST + 1) if FIRST <= k <= LAST else 0.0,
           lambda k: sps.randint.pmf(k, FIRST, LAST + 1)),
    scalar("DiscreteUniform.cdf", dice.cdf, whole(FIRST, LAST),
           lambda k: 0.0 if k < FIRST else 1.0 if k >= LAST else (k - FIRST + 1) / (LAST - FIRST + 1),
           lambda k: sps.randint.cdf(k, FIRST, LAST + 1)),
    scalar("DiscreteUniform.mgf", dice.mgf, small_t, lambda t: math.exp(dice_cgf(t))),
    scalar("DiscreteUniform.cgf", dice.cgf, small_t, dice_cgf),

    scalar("Gamma.pmf_scalar", gamma.pmf_scalar, positive, lambda x: gamma_pdf(x, SHAPE, SCALE),
           lambda x: sps.gamma.pdf(x, SHAPE, scale=SCALE)),
    scalar("Gamma.cdf_scalar", gamma.cdf_scalar, positive, lambda x: sp.gammainc(SHAPE, x / SCALE),
           lambda x: sps.gamma.cdf(x, SHAPE, scale=SCALE)),
    scalar("Gamma.cdf_scalar", big_gamma.cdf_scalar, lambda rng, n: rng.normal(BIG_SHAPE, 1e3, n),
           lambda x: sp.gammainc(BIG_SHAPE, x), lambda x: sps.gamma.cdf(x, BIG_SHAPE), "shape=1e6"),
    scalar("Gamma.mgf_scalar", gamma.mgf_scalar, small_t, lambda t: (1 - SCALE * t) ** -SHAPE),
    scalar("Gamma.cgf_scalar", gamma.cgf_scalar, small_t, lambda t: -SHAPE * math.log1p(-SCALE * t)),

    scalar("Geometric.pmf_scalar", geom.pmf_scalar, whole(1, 20), lambda k: P * (1 - P) ** (k - 1),
           lambda k: sps.geom.pmf(k, P)),
    scalar("Geometric.cdf_scalar", geom.cdf_scalar, whole(1, 20), lambda k: -math.expm1(k * math.log1p(-P)),
           lambda k: sps.geom.cdf(k, P)),
    scalar("Geometric.mgf_scalar", geom.mgf_scalar, small_t, lambda t: P / (math.exp(-t) - (1 - P))),
    scalar("Geometric.cgf_scalar", geom.cgf_scalar, small_t, lambda t: math.log(P / (math.exp(-t) - (1 - P)))),

    scalar("NegativeBinomial.pmf_scalar", nbinom.pmf_scalar, whole(0, 40),
           lambda k: math.comb(k + NEEDED - 1, k) * P ** NEEDED * (1 - P) ** k,
           lambda k: sps.nbinom.pmf(k, NEEDED, P)),
    scalar("NegativeBinomial.cdf_scalar", nbinom.cdf_scalar, whole(0, 40), lambda k: sp.nbdtr(k, NEEDED, P),
           lambda k: sps.nbinom.cdf(k, NEEDED, P)),
    scalar("NegativeBinomial.mgf_scalar", nbinom.mgf_scalar, small_t,
           lambda t: (P / (1 - (1 - P) * math.exp(t))) ** NEEDED),
    scalar("NegativeBinomial.cgf_scalar", nbinom.cgf_scalar, small_t,
           lambda t: NEEDED * math.log(P / (1 - (1 - P) * math.exp(t)))),

    scalar("Hypergeometric.pmf_scalar", hyper.pmf_scalar, whole(0, 20), lambda k: math.exp(hyper_logpmf(k)),
           lambda k: sps.hypergeom.pmf(k, **HYPER)),
    scalar("Hypergeometric.logpmf_scalar", hyper.logpmf_scalar, whole(0, 20), hyper_logpmf,
           lambda k: sps.hypergeom.logpmf(k, **HYPER)),
    scalar("Hypergeometric.cdf_scalar", hyper.cdf_scalar, whole(0, 20), hyper_sum,
           lambda k: sps.hypergeom.cdf(k, **HYPER)),
    scalar("Hypergeometric.mgf_scalar", hyper.mgf_scalar, small_t, lambda t: hyper_sum(DRAWN, math.exp(t))),
    scalar("Hypergeometric.cgf_scalar", hyper.cgf_scalar, small_t, lambda t: math.log(hyper_sum(DRAWN, math.exp(t)))),

    scalar("Utils.sigmoid", Utils.sigmoid, z, sp.expit),
    scalar("Utils.logit", Utils.logit, lower_unit, sp.logit),
    scalar("Utils.gamma", Utils.gamma, positive, math.gamma),
    scalar("Utils.log_gamma", Utils.log_gamma, lambda rng, n: rng.uniform(3, 100, n), math.lgamma),
    scalar("Utils.factorial", Utils.factorial, whole(0, 100), math.factorial),
    scalar("Utils.choose", lambda k: Utils.choose(60, k), whole(0, 60), lambda k: math.comb(60, k)),

    draws("Bernoulli.sample", bern.sample, lambda: random.random() < P, lambda n: GEN.random(n) < P),
    draws("Beta.sample", beta.sample, lambda: GEN.beta(ALPHA, BETA), lambda n: GEN.beta(ALPHA, BETA, n)),
    draws("Binomial.sample", binom.sample, lambda: GEN.binomial(TRIALS, P), lambda n: GEN.binomial(TRIALS, P, n)),
    draws("ChiSquare.sample", chi2.sample, lambda: GEN.chisquare(DF), lambda n: GEN.chisquare(DF, n)),
    draws("DiscreteUniform.sample", dice.sample, lambda: FIRST + int(random.random() * (LAST - FIRST + 1)),
          lambda n: GEN.integers(FIRST, LAST + 1, n)),
    draws("Exponential.sample", expon.sample, lambda: random.expovariate(RATE), lambda n: GEN.exponential(1 / RATE, n)),
    draws("Gamma.sample", gamma.sample, lambda: random.gammavariate(SHAPE, SCALE),
          lambda n: GEN.gamma(SHAPE, SCALE, n)),
    draws("Geometric.sample", geom.sample,
          lambda: 1 + int(math.log(1.0 - random.random()) / math.log1p(-P)), lambda n: GEN.geometric(P, n)),
    draws("Hypergeometric.sample", hyper.sample, lambda: GEN.hypergeometric(MARKED, POPULATION - MARKED, DRAWN),
          lambda n: GEN.hypergeometric(MARKED, POPULATION - MARKED, DRAWN, n)),
    draws("NegativeBinomial.sample", nbinom.sample, lambda: GEN.negative_binomial(NEEDED, P),
          lambda n: GEN.negative_binomial(NEEDED, P, n)),
    draws("Normal.sample", normal.sample, lambda: random.gauss(MU, SIGMA), lambda n: GEN.normal(MU, SIGMA, n)),
    draws("Normal.log_sample", Normal(10, 1).log_sample, lambda: math.log(random.gauss(10, 1)),
          lambda n: np.log(GEN.normal(10, 1, n))),
    draws("Poisson.sample", poisson.sample, lambda: GEN.poisson(LAM), lambda n: GEN.poisson(LAM, n)),
    draws("Uniform.sample", flat.sample, lambda: random.uniform(LOW, HIGH), lambda n: GEN.uniform(LOW, HIGH, n)),
]

# Public methods left out on purpose. tests/python/test_benchmarks.py fails for anything in neither list.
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
