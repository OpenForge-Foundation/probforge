// Negative binomial distribution. See include/probforge/math/negative_binomial.h.
#include <algorithm>
#include <cmath>
#include <limits>
#include <probforge/math/negative_binomial.h>
#include <probforge/math/poisson.h>
#include <probforge/math/rng.h>
#include <random>
#include "special.h"

namespace probforge::math {

    double negative_binomial_pmf_scalar(const int k, const int r, const double p) {
        if (!std::isfinite(p) || p <= 0.0 || p > 1.0 || r <= 0) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        // Outside support
        if (k < 0) {
            return 0.0;
        }

        // C(k+r-1, k) = C(k+r, r) * r / (k+r), which makes this a rescaled binomial term.
        const double successes = r;
        const double failures = k;
        return std::exp(detail::log_binomial_kernel(successes, failures, p, 1.0 - p)) *
               (successes / (successes + failures));
    }

    double negative_binomial_cdf_scalar(const int k, const int r, const double p) {
        if (!std::isfinite(p) || p <= 0.0 || p > 1.0 || r <= 0) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        if (k < 0) {
            return 0.0;
        }

        // P(i) = P(i-1) * ((i + r - 1) / i) * (1 - p), so the sum costs one exp.
        // P(0) = p^r underflows for small p with large r, and the sum is long when the
        // mean is large; there the CDF is the incomplete beta I_p(r, k+1).
        const double log_p0 = static_cast<double>(r) * std::log(p);
        constexpr double MIN_RECURRENCE_LOG = -700.0;
        constexpr double MAX_RECURRENCE_MEAN = 1000.0;

        // Terms only shrink past the mode, so one that no longer moves the sum
        // there means every later term is negligible too. k is unbounded above.
        const double mode = (static_cast<double>(r) - 1.0) * (1.0 - p) / p;

        if (log_p0 > MIN_RECURRENCE_LOG && r * (1.0 - p) / p < MAX_RECURRENCE_MEAN) {
            const double q = 1.0 - p;
            double term = std::exp(log_p0);
            double sum = term;
            for (int i = 1; i <= k; ++i) {
                term *= ((static_cast<double>(i) + r - 1.0) / static_cast<double>(i)) * q;
                const double next = sum + term;
                if (static_cast<double>(i) > mode && next == sum) break;
                sum = next;
            }
            // Accumulated rounding can leave the total a few ULP above 1.
            return std::min(sum, 1.0);
        }

        return detail::incomplete_beta(r, k + 1.0, p, 1.0 - p, false);
    }

    double negative_binomial_mean(const int r, const double p) {
        if (!std::isfinite(p) || p <= 0.0 || p > 1.0 || r <= 0) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return r * (1.0 - p) / p;
    }

    double negative_binomial_variance(const int r, const double p) {
        if (!std::isfinite(p) || p <= 0.0 || p > 1.0 || r <= 0) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return r * (1.0 - p) / (p * p);
    }

    double negative_binomial_stddev(const int r, const double p) {
        double var = negative_binomial_variance(r, p);
        return std::sqrt(var);
    }

    double negative_binomial_mgf_scalar(const double t, const int r, const double p) {
        if (!std::isfinite(t) || !std::isfinite(p) || p <= 0.0 || p > 1.0 || r <= 0) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        return std::exp(negative_binomial_cgf_scalar(t, r, p));
    }

    double negative_binomial_cgf_scalar(const double t, const int r, const double p) {
        if (!std::isfinite(t) || !std::isfinite(p) || p <= 0.0 || p > 1.0 || r <= 0) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        // log(p / (1 - (1-p)e^t)), rearranged so that nothing cancels for small t.
        const double scaled = (1.0 - p) / p * std::expm1(t);
        if (scaled >= 1.0) return std::numeric_limits<double>::quiet_NaN();

        return -r * std::log1p(-scaled);
    }

    std::int64_t negative_binomial_sample(const int r, const double p) {
        if (!std::isfinite(p) || p <= 0.0 || p > 1.0 || r <= 0) {
            return -1; // invalid input
        }

        if (p == 1.0) return 0;

        // A Poisson whose rate is itself Gamma(r) distributed.
        const double rate = std::gamma_distribution<double>(r, 1.0)(rng()) * ((1.0 - p) / p);
        return rate > 0.0 ? poisson_sample(rate) : 0;
    }

} // namespace probforge::math
