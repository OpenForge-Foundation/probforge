// Bernoulli distribution. See include/probforge/math/bernoulli.h.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <probforge/math/bernoulli.h>
#include <probforge/math/rng.h>
#include <random>

namespace probforge::math {

    double bernoulli_pmf_scalar(const int k, const double p) {
        if (!std::isfinite(p) || p < 0.0 || p > 1.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        // Support is {0, 1}.
        if (k != 0 && k != 1) {
            return 0.0;
        }

        return (k == 1) ? p : (1.0 - p);
    }

    double bernoulli_cdf_scalar(const int k, const double p) {
        if (!std::isfinite(p) || p < 0.0 || p > 1.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        if (k < 0) return 0.0;
        if (k < 1) return 1.0 - p;
        return 1.0;
    }

    double bernoulli_mean(const double p) {
        if (!std::isfinite(p) || p < 0.0 || p > 1.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return p;
    }

    double bernoulli_variance(const double p) {
        if (!std::isfinite(p) || p < 0.0 || p > 1.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return p * (1.0 - p);
    }

    double bernoulli_stddev(const double p) {
        if (!std::isfinite(p) || p < 0.0 || p > 1.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return std::sqrt(p * (1.0 - p));
    }

    double bernoulli_mgf_scalar(const double t, const double p) {
        if (!std::isfinite(t) || !std::isfinite(p) || p < 0.0 || p > 1.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        return (1.0 - p) + p * std::exp(t);
    }

    double bernoulli_cgf_scalar(const double t, const double p) {
        if (!std::isfinite(t) || !std::isfinite(p) || p < 0.0 || p > 1.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        // log(1 - p + p e^t), written to avoid cancellation near t = 0 and overflow for large t.
        if (p == 0.0) return 0.0;
        if (p == 1.0) return t;
        if (t > 700.0) return t + std::log(p + (1.0 - p) * std::exp(-t));
        const double shift = p * std::expm1(t);
        return shift > -0.5 ? std::log1p(shift) : std::log((1.0 - p) + p * std::exp(t));
    }

    int bernoulli_sample(const double p) {
        if (!std::isfinite(p) || p < 0.0 || p > 1.0) {
            return -1; // signal invalid input
        }

        std::bernoulli_distribution dist(p);

        return dist(rng()) ? 1 : 0;
    }

    namespace {
        // k + step * i, formed in 64 bits because the product overflows int for a long array.
        inline int stepped(const int k, const int step, const size_t i) {
            const std::int64_t value = k + static_cast<std::int64_t>(step) * static_cast<std::int64_t>(i);
            return static_cast<int>(std::clamp<std::int64_t>(value, -1, 2)); // only 0 and 1 carry mass
        }
    } // namespace

    // Invalid parameters make every output NaN; a non-finite input only its own.
    void bernoulli_pmf_batch(const int* k_data, double* output, const size_t n, const double p, const int stepSize) {
        for (size_t i = 0; i < n; i++) {
            output[i] = bernoulli_pmf_scalar(stepped(k_data[i], stepSize, i), p);
        }
    }

    void bernoulli_cdf_batch(const int* k_data, double* output, const size_t n, const double p, const int stepSize) {
        for (size_t i = 0; i < n; i++) {
            output[i] = bernoulli_cdf_scalar(stepped(k_data[i], stepSize, i), p);
        }
    }

    void bernoulli_mgf_batch(const double* t_data, double* output, const size_t n, const double p, const int stepSize) {
        for (size_t i = 0; i < n; i++) {
            output[i] = bernoulli_mgf_scalar(t_data[i] + stepSize * static_cast<double>(i), p);
        }
    }

    void bernoulli_cgf_batch(const double* t_data, double* output, const size_t n, const double p, const int stepSize) {
        for (size_t i = 0; i < n; i++) {
            output[i] = bernoulli_cgf_scalar(t_data[i] + stepSize * static_cast<double>(i), p);
        }
    }

} // namespace probforge::math
