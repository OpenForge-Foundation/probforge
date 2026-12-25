# Changelog

All notable changes to this project are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). The version is defined once, in the `project()`
call in `CMakeLists.txt`.

---

## [Unreleased]

### Fixed

- `beta_cdf_scalar` was wrong at every point, not only at the extremes: 0.0015 against a true 0.1143 for
  Beta(2, 5) at x = 0.1, and values outside [0, 1] such as -147 for Beta(0.01, 0.01) at x = 0.5. It is now
  the modified-Lentz continued fraction with the standard reflection, and agrees with SciPy to ~1e-12.
- `gamma_cdf_scalar` and `chi_square_cdf_scalar` returned probabilities above 1.0 (Gamma(1.5, 1).cdf(2.5)
  gave 1.000498). A unary minus applied to an unsigned loop index wrapped to 2^32 - i inside the continued
  fraction. Separately, the series stopped at 100 iterations and silently truncated for large shapes (off
  by 0.16 at alpha = 10000); the ceiling is now 1000.
- `beta_pdf_scalar`, `gamma_pdf_scalar` and `chi_square_pdf_scalar` returned `nan` or `inf` once a shape
  parameter passed ~171 (k above ~342 for chi-square), because the normalizing constants overflowed
  `std::tgamma`. All three are now evaluated in log space.
- `negative_binomial_pmf_scalar` returned `inf` at k = 170 and `nan` beyond it, taking the CDF with it, for
  the same reason. It is now evaluated in log space.
- `binomial_cdf_scalar`, `poisson_cdf_scalar` and `negative_binomial_cdf_scalar` could exceed `1.0`
  through accumulated rounding, which also made the binomial CDF non-monotonic. All three now clamp to
  `1.0`.
- `beta_sample` did not validate its parameters, and `std::gamma_distribution` has undefined behavior for
  a non-positive shape. It now returns `nan` for invalid input, like every other continuous sampler.
- Python setters: `Beta.beta` and `Binomial.p` raised `TypeError` for every value, valid or not;
  `DiscreteUniform.b` recursed until `RecursionError`; `DiscreteUniform.a` changed the attribute's type to
  `float`; and the `Uniform` and `DiscreteUniform` setters accepted a bound that violated `a < b`, after
  which every method silently returned `nan`.
- `Utils.law_of_total_probability` rejected scalar arguments despite its signature. Scalars are now
  treated as a one-element partition, and sequences of different lengths raise `ValueError`.
- An `ImportError` raised while loading a distribution module, such as a missing numpy, was reported as a
  missing C++ core. The original exception is now chained, and the message says how to build the
  extension.
- `poisson_cdf_scalar` returned `exp(-lambda)` instead of `1.0` for any x at or above 2^31 — 0.0067
  against a true 1.0 at x = 3e9, lambda = 5. The summation limit was converted to `int`, which is
  undefined for a double that large and wrapped to `INT_MIN`, skipping the loop. The limit is now a
  double.
- `discrete_uniform_*` formed the support size as `b - a + 1` in `int`, which wraps for any range wider
  than `INT_MAX`. Over the full `int` range the PMF was `inf` and the variance was *negative*
  (-0.083 against a true 1.54e18). The subtraction is now widened first.
- `beta_mean`, `beta_variance` and `beta_stddev` validated nothing at all, so invalid shapes produced
  plausible-looking numbers instead of `nan`: `beta_variance(-1, -2)` returned -0.111, a negative
  variance. They now validate like every other entry point.
- `gamma_cgf_scalar` and `negative_binomial_cgf_scalar` were computed as `log(MGF)`. The MGF raises its
  base to a large power and overflows to infinity, so both returned `nan` for cumulants that are
  ordinary numbers — `gamma_cgf(0.99, alpha=1000)` should be 4605. Both now use the closed form.
- `geometric_cdf_scalar` used `1 - (1-p)^k`, which cancels catastrophically for small p: at p = 1e-15
  three of the four significant digits were wrong. It now uses `-expm1(k * log1p(-p))`.
- `uniform_mgf_scalar` and `discrete_uniform_mgf_scalar` subtracted exponentials that are both near 1
  for small t, losing up to twelve digits at t = 1e-13. Both now use `expm1`, and the discrete form no
  longer raises `e^t` to the n-th power, which squared its rounding error.
- `binomial_cdf_scalar`, `poisson_cdf_scalar` and `negative_binomial_cdf_scalar` summed PMF terms all
  the way to their argument with no early exit. `poisson_cdf(2e9, 5)` took 1.8 seconds to return a
  number it had after six terms. They now stop once a term past the mode no longer moves the total.
- `factorial` and `permutation` kept multiplying after the product reached infinity, so an absurd
  argument burned milliseconds to no purpose. 171! is the first factorial a double cannot hold.
- `negative_binomial_*` accepted p = 1 in `mean` and `variance` but rejected it in the PMF, CDF and
  MGF. At p = 1 the failure count is 0 with certainty, which is what SciPy reports, so the whole
  distribution now accepts it.
- `z_score` divided unchecked, so a zero sigma returned infinity and a negative sigma silently flipped
  the sign of the score. It now validates like the rest of the normal distribution.
- `geometric_sample` and `negative_binomial_sample` passed p = 1 to standard library distributions
  that are only defined for p < 1, which is undefined behavior. Both now return the certain value.
- The C++ RNG tests failed in about 7.7% of runs because their tolerances sat near 2σ of the estimator's
  own noise (#2).
- The CUDA backend did not compile on Windows. `nvcc` 12.x's front end crashes on MSVC's C++20
  standard-library headers, and every `.cu` file was compiled a second time into the Python module
  target, which built as C++20. CUDA sources are now compiled once, as C++17.
- The CUDA extension could not be imported on Windows, because it depended on `cudart64_*.dll` and
  Python does not search `PATH` for extension dependencies. Once imported, its first GPU call crashed
  with an access violation, because the wrapper released the GIL before touching the input and output
  arrays. The CUDA runtime is now linked statically, and the GIL is released only around the device
  work.
- `normal_cdf` lost all relative precision in the lower tail: Phi(-8) was off by 1.8%, and Phi(-10)
  returned exactly 0 instead of 7.6e-24. `exponential_cdf` did the same for small arguments,
  returning 0 at x = 1e-17. Both now use `erfc` and `expm1` respectively, on the CPU and GPU paths.
- `gamma_cdf_scalar`, `chi_square_cdf_scalar` and `beta_cdf_scalar` returned a truncated sum for large
  shapes: Gamma(1e6).cdf(1e6) was off by 25%, and Gamma(1e9).cdf(1e9) gave 0.0126 against a true 0.5000.
  They now run to convergence, with an asymptotic form for gamma shapes of 1e8 and up.
- `hypergeometric_cdf_scalar` returned 0 whenever the first term of its support underflowed, which is most
  populations past a few thousand. It now sums outward from its argument.
- These held the GIL for minutes or never returned, and now take under a millisecond: the binomial, negative
  binomial and Poisson CDFs near a large mean, the hypergeometric CDF and MGF for large populations,
  `binomial(n, a, b)` for large n, and `negative_binomial_sample` and `poisson_sample` for large means.
- `geometric_sample`, `negative_binomial_sample` and `poisson_sample` returned wrapped, often negative
  counts past 2^31. They now return 64-bit integers.
- `beta_sample` returned `nan` for small shapes (23% of draws at alpha = beta = 0.001), where both of its
  Gamma draws underflow.
- The CGF of both uniform distributions, the Bernoulli and the binomial returned `inf` or `nan` once the MGF
  overflowed, and every CGF except the gamma and normal lost most of its digits for t near 0.
- The Poisson, binomial, negative binomial, hypergeometric and gamma densities lost digits as their
  parameters grew, from subtracting `lgamma` values: up to 5e-9 relative at 1e6. They now use Loader's
  method, and stayed within 5e-12 of 50-digit arithmetic for parameters up to 1e9.
- `Bernoulli.pmf` and `Bernoulli.cdf` truncated non-integer arrays, so 1.7 was treated as 1, and wrapped
  values past 32 bits. Both now raise. A large `step_size` could also wrap back onto 0 or 1.
- `NegativeBinomial` accepted p = 0, after which every method returned `nan`, and `Uniform` accepted bounds
  whose width overflows, after which every sample was `inf`. Both now raise `ValueError`.
- `Utils.choose` returned `inf` for some coefficients that fit in a double, such as C(1023, 511).
- `Utils.euclidean_distance` and `Utils.cosine_similarity` overflowed or underflowed for values beyond about
  1e154 or below 1e-154, and cosine similarity could land just outside [-1, 1].
- `Utils.bayes_rule` and `Utils.law_of_total_probability` could return a "probability" above 1 for
  inconsistent inputs. They now return `nan`.
- `Utils.sigmoid_cpu` and `Utils.logit_cpu` refused strided and reversed views such as `x[::2]`.
- `import probforge` failed if `config.json` held valid JSON that was not the expected shape, or if there was
  no home directory. Bad entries are now ignored. `set_cuda_threshold` also accepted `nan`, and
  `get_cuda_threshold` raised `KeyError` instead of the documented `ValueError`.
- Forked processes inherited the parent's random state, so `multiprocessing` workers on Linux all drew the
  same samples. Each child now reseeds itself from entropy, as Python's own `random` does.
- The CUDA distance functions read every array as if it were packed in C order. Fortran-ordered, transposed
  and sliced arrays gave wrong distances, and a reversed view such as `x[::-1]` read outside the array.
- A failed copy, launch or synchronization on the GPU was never reported, so the call returned uninitialized
  memory as its result. It now raises. Inputs too large for the kernels' 32-bit indices are refused.
- The CUDA Poisson CDF converted its argument to `int` and summed up from 0, a loop that could not end at
  2^31 - 1. It now sums outward from its argument, with an asymptotic form past 1e5.
- The CUDA uniform MGF and CGF, Bernoulli, exponential and Poisson CGFs, cosine similarity and Euclidean
  distance had the cancellation and overflow problems described above, and an integer `step_size` could
  overflow. All of them now match the CPU.
- `setup.py` no longer hardcodes the `Visual Studio 17 2022` CMake generator. CMake selects the newest
  Visual Studio present, so builds work on machines with a different version installed. Set
  `CMAKE_GENERATOR` to pin one.
- `Bernoulli.mgf` and `Bernoulli.cgf` truncated array inputs to integers, so t = 0.9 was evaluated as
  t = 0 on both the CPU and GPU paths. Scalar inputs were unaffected.
- Calling the same CUDA function from several threads could crash the process, because one call could free
  the device buffers another was still using. Each function's buffers are now guarded by a lock.
- A pending CUDA error reset the whole device and then carried on using the freed buffers. It now raises
  `RuntimeError`.

### Added

- `Hypergeometric`, counting successes in a draw made without replacement. It is the exact null
  distribution behind Fisher's exact test and behind enrichment tests, and the only discrete
  distribution here that does not assume independent trials. Parameters are named `population`,
  `successes` and `draws` rather than following SciPy's `hypergeom(M, n, N)`, whose ordering is easy
  to transpose silently. Provides `logpmf_scalar`, `pmf_scalar`, `cdf_scalar`, `support`, `mean`,
  `variance`, `stddev`, `mgf_scalar`, `cgf_scalar` and `sample`. The MGF has no elementary closed
  form, so it is summed over the finite support in a way that keeps the CGF finite where the MGF
  overflows. CPU only; there is no CUDA path for it yet.
- `probforge.seed(value)` and `probforge.seed_from_entropy()`, with C++ equivalents `seed_rng` and
  `seed_rng_from_entropy` in `probforge/math/rng.h`. Every sampler now draws from one shared thread-local
  Mersenne Twister, seeded through `std::seed_seq`, and any signed 64-bit value is accepted. A seed
  reproduces a run on one platform and toolchain, and applies to the calling thread only.
- A benchmark suite, run with `python -m benchmarks`. It times the public API on the CPU and, when built,
  CUDA, against the fastest NumPy or SciPy alternative, and checks relative error before timing. It can
  compare two builds by alternating between them in fresh processes. Results are in `BENCHMARKS.md`.
- Type stubs for the compiled extension (`_probforge.pyi`), with a CI check that keeps them in step with the
  bindings.
- A PyPI release workflow using Trusted Publishing, with a TestPyPI dry-run option. Only a tag matching the
  project version can publish to PyPI, and the job holding the credential installs nothing.
- Cross-platform wheel building in CI via `cibuildwheel` — Linux x86_64, Windows AMD64, and macOS
  x86_64 + arm64, for CPython 3.10 through 3.14.
- An install-from-sdist check in CI, exercising the source path an end user takes on any platform without
  a prebuilt wheel.
- `MANIFEST.in`, so the source distribution actually contains the C++ sources, headers and `CMakeLists.txt`
  it needs to build. Previously the sdist shipped Python files only and could not be built from.
- CTest integration: `enable_testing()` plus one test entry per C++ test file, so failures are isolated and
  `ctest -R <name>` works. `probforge_tests` accepts test names as arguments.
- `py.typed`, so type checkers honour the package's annotations.
- `CONTRIBUTING.md`, `CHANGELOG.md` and `SECURITY.md`.

### Changed

- **Renamed from `fastdist` to `probforge`.** The old name belongs to an unrelated project on PyPI, so
  this one could not be published under it. The rename is total: the Python package, the `_probforge`
  extension module, the `probforge::math` C++ namespace, the `include/probforge/` header tree, the
  `PROBFORGE_*` macros, CMake targets, and the C API prefix, which is `pf_` instead of `fd_`. The project now lives under the OpenForge Foundation at
  https://github.com/OpenForge-Foundation/probforge.

  There is no compatibility shim: `import fastdist` will not work. Since nothing was ever published
  under the old name, no installed version can break -- update imports to `import probforge`.

- **Performance.** The Poisson, binomial and negative binomial CDFs sum their terms by recurrence instead
  of re-deriving each one, and the batch paths hoist parameter validation and loop-invariant terms out of
  their loops. On the reference machine in `BENCHMARKS.md`, `poisson_cdf` over 100k values went from
  43.5 ms to 1.3 ms (from 0.15x SciPy's speed to 4.8x), `normal_logpdf` got 80% faster, and the uniform and
  normal CDF paths got 22–29% faster.
- `Utils.sigmoid` is scalar-only and raises a `TypeError` naming `Utils.sigmoid_cpu` when given a sequence.
  Its annotation previously advertised sequences, which never worked.
- Annotations use `typing.SupportsFloat` rather than `numbers.Real`, which mypy cannot check, so correct
  code such as `Normal(0.0, 1.0)` no longer reports errors. The package now type-checks cleanly.
- The C API spells `pf_discrete_uniform_cdf`, `pf_geometric_cdf` and `pf_poisson_cdf` correctly (they ended in
  `_cmf`), and now covers the hypergeometric distribution.
- The incomplete gamma and beta functions, previously adapted from *Numerical Recipes*, whose license does not
  allow redistribution, are reimplemented from the formulas in the NIST DLMF.
- The `exponential` and `poisson` bindings name their rate keyword `lambda_`. The old name, `lambda`, is a
  Python keyword and could never be passed by name.
- The sampling tests are seeded and deterministic, with tolerances at about 5× the estimator's standard
  error, and CI no longer retries failed C++ tests.
- `requirements.txt` is now `requirements-dev.txt`. Runtime dependencies are declared only in the package
  metadata.
- CUDA transfers go through reusable pinned host memory.
- The CUDA distance functions keep their GPU buffers between calls instead of allocating them every time, and
  split vectors of 32 or more elements across 32 threads.
- CUDA builds target the installed GPU by default on CMake 3.24+. Pass `-DCMAKE_CUDA_ARCHITECTURES=<arch>`
  to build for other hardware.
- Package metadata moved from `setup.py` into `pyproject.toml`.
- `NDEBUG` is undefined for the `probforge_tests` target, so its `assert()`-based checks stay live in Release
  builds. They were previously compiled away, meaning the suite reported success without testing anything.
- Repository layout: bindings moved from `python/bindings` to `src/bindings`; tests split into `tests/cpp`
  and `tests/python`; the showcase notebook moved to `examples/`.
- `python_requires` lowered to `>=3.10` and reconciled with the CMake Python requirement, which previously
  disagreed with it.
- `cmake` and `ninja` are declared as build dependencies, so an install from source no longer requires
  CMake to be installed beforehand.

### Known issues

- Sampling draws one variate per call, which makes bulk generation 30–100x slower than numpy. There is no
  batch sampling entry point yet.
- `hypergeometric_sample` takes time proportional to `draws`, which is seconds once that reaches a billion.
- The `*_cpu` bindings do not expose the `step_size` default that the C++ headers declare, and `step_size`
  is a `double` for the continuous distributions but an `int` for the discrete ones.
- CI compiles the CUDA backend (on Linux, in the type-stub job) but has no GPU runner, so the CUDA
  kernels are not exercised there.

---

## [0.1.0] — 2026-09-01

Initial pre-release, establishing the core architecture, API surface and build system.

### Added

- **Distributions** — Bernoulli, Beta, Binomial, Chi-square, Discrete Uniform, Exponential, Gamma,
  Geometric, Negative Binomial, Normal, Poisson, Uniform. All provide PDF/PMF and CDF; MGFs are available
  for the subset with closed forms.
- **Statistical utilities** — Chebyshev's inequality, Bayes' theorem, law of total probability, sigmoid and
  logit, Euclidean and Manhattan distance, cosine similarity, coefficient of variation, covariance,
  combinatorics (`choose`, `factorial`, binomial theorem), and gamma / log-gamma.
- **CUDA backend (early support)** — GPU-accelerated computation and RNG, with clustered and batched
  workflows. Covers Normal, Uniform, Exponential and Bernoulli, plus the distance, cosine-similarity,
  sigmoid and logit utilities.
- **Python bindings** — pybind11 resolved from the build environment.
- **Testing and CI** — unit tests covering core functionality, with GitHub Actions pipelines.

[Unreleased]: https://github.com/OpenForge-Foundation/probforge/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/OpenForge-Foundation/probforge/releases/tag/v0.1.0
