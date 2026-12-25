// Poisson distribution. See include/probforge/math/poisson.h.
#include <algorithm>
#include <cmath>
#include <limits>
#include <probforge/math/poisson.h>
#include <probforge/math/rng.h>
#include <random>
#include "special.h"

namespace probforge::math {
    double poisson_pmf_scalar(const double x, const double lambda) {
        if (!std::isfinite(x) || !std::isfinite(lambda) || lambda <= 0.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        // Defined on the non-negative integers only.
        if (x < 0.0 || std::floor(x) != x) {
            return 0.0;
        }

        return std::exp(detail::log_poisson_kernel(x, lambda, std::log(lambda)));
    }

    double poisson_cdf_scalar(const double x, const double lambda) {
        if (!std::isfinite(x) || !std::isfinite(lambda) || lambda <= 0.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        if (x < 0.0) {
            return 0.0;
        }

        // Stays a double: x need only be finite, so it can exceed INT_MAX, where
        // the conversion is undefined. It wrapped to INT_MIN and skipped the loop.
        const double k = std::floor(x);

        // P(i) = P(i-1) * lambda / i, so the sum costs one exp. It starts from
        // P(0) = exp(-lambda), which underflows for large lambda and would collapse
        // the whole sum; there the CDF is the incomplete gamma Q(k+1, lambda).
        constexpr double MAX_RECURRENCE_LAMBDA = 700.0;

        if (lambda <= MAX_RECURRENCE_LAMBDA) {
            double term = std::exp(-lambda);
            double sum = term;
            for (double i = 1.0; i <= k; i += 1.0) {
                term *= lambda / i;
                const double next = sum + term;
                // Terms only shrink past the mode at lambda, so one that no longer
                // moves the sum there means every later term is negligible too.
                if (i > lambda && next == sum) break;
                sum = next;
            }
            // Accumulated rounding can leave the total a few ULP above 1.
            return std::min(sum, 1.0);
        }

        return detail::incomplete_gamma(k + 1.0, lambda, true);
    }

    double poisson_mean(const double lambda) {
        if (!std::isfinite(lambda) || lambda <= 0.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return lambda;
    }

    double poisson_variance(const double lambda) {
        if (!std::isfinite(lambda) || lambda <= 0.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return lambda;
    }

    double poisson_stddev(const double lambda) {
        if (!std::isfinite(lambda) || lambda <= 0.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return std::sqrt(lambda);
    }

    double poisson_mgf_scalar(const double t, const double lambda) {
        if (!std::isfinite(t) || !std::isfinite(lambda) || lambda <= 0.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return std::exp(lambda * std::expm1(t));
    }

    double poisson_cgf_scalar(const double t, const double lambda) {
        if (!std::isfinite(t) || !std::isfinite(lambda) || lambda <= 0.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return lambda * std::expm1(t);
    }

    std::int64_t poisson_sample(const double lambda) {
        if (!std::isfinite(lambda) || lambda <= 0.0) {
            return -1; // signal invalid input
        }

        // Past this the skew is 1e-6 of a standard deviation, so a rounded normal is
        // indistinguishable, and the standard sampler starts losing precision.
        constexpr double NORMAL_LIMIT = 1e12;
        if (lambda >= NORMAL_LIMIT) {
            const double draw = std::round(std::normal_distribution<double>(lambda, std::sqrt(lambda))(rng()));
            return draw >= 9.2e18 ? std::numeric_limits<std::int64_t>::max() : static_cast<std::int64_t>(draw);
        }

        std::poisson_distribution<long long> dist(lambda);
        return dist(rng());
    }

    // Invalid parameters make every output NaN; a non-finite input only its own.
    void poisson_pmf_batch(const double* x_data, double* output, const size_t n, const double lambda,
                           const int stepSize) {
        // lambda is fixed across the array, so validate and take its log once.
        if (!std::isfinite(lambda) || lambda <= 0.0) {
            std::fill_n(output, n, std::numeric_limits<double>::quiet_NaN());
            return;
        }

        const double log_lambda = std::log(lambda);

        for (size_t i = 0; i < n; i++) {
            const double x = x_data[i] + stepSize * static_cast<double>(i);
            if (!std::isfinite(x)) {
                output[i] = std::numeric_limits<double>::quiet_NaN();
                continue;
            }
            if (x < 0.0 || std::floor(x) != x) {
                output[i] = 0.0;
                continue;
            }
            output[i] = std::exp(detail::log_poisson_kernel(x, lambda, log_lambda));
        }
    }
    void poisson_cdf_batch(const double* x_data, double* output, const size_t n, const double lambda,
                           const int stepSize) {
        for (size_t i = 0; i < n; i++) {
            output[i] = poisson_cdf_scalar(x_data[i] + stepSize * static_cast<double>(i), lambda);
        }
    }

    void poisson_mgf_batch(const double* t_data, double* output, const size_t n, const double lambda,
                           const int stepSize) {
        for (size_t i = 0; i < n; i++) {
            output[i] = poisson_mgf_scalar(t_data[i] + stepSize * static_cast<double>(i), lambda);
        }
    }

    void poisson_cgf_batch(const double* t_data, double* output, const size_t n, const double lambda,
                           const int stepSize) {
        for (size_t i = 0; i < n; i++) {
            output[i] = poisson_cgf_scalar(t_data[i] + stepSize * static_cast<double>(i), lambda);
        }
    }

} // namespace probforge::math
