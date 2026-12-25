// Continuous uniform distribution. See include/probforge/math/uniform.h.
#include <algorithm>
#include <cmath>
#include <limits>
#include <probforge/math/rng.h>
#include <probforge/math/uniform.h>
#include <random>
#include "special.h"

namespace probforge::math {

    namespace {
        // The width must be finite too: bounds near +-1e308 are fine alone but overflow b - a.
        inline bool bounds_valid(const double a, const double b) { return a < b && std::isfinite(b - a); }
    } // namespace

    double uniform_pdf_scalar(const double x, const double a, const double b) {
        if (!bounds_valid(a, b) || !std::isfinite(x)) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        if (x < a || x > b) {
            return 0.0;
        }

        return 1.0 / (b - a);
    }

    double uniform_cdf_scalar(const double x, const double a, const double b) {
        if (!bounds_valid(a, b) || !std::isfinite(x)) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        if (x <= a) return 0.0;
        if (x >= b) return 1.0;

        return (x - a) / (b - a);
    }

    double uniform_mean(const double a, const double b) {
        if (!bounds_valid(a, b)) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        return 0.5 * a + 0.5 * b;
    }

    double uniform_variance(const double a, const double b) {
        if (!bounds_valid(a, b)) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        return (b - a) * (b - a) / 12.0;
    }

    double uniform_stddev(const double a, const double b) {
        if (!bounds_valid(a, b)) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        return std::sqrt((b - a) * (b - a) / 12.0);
    }

    double uniform_mgf_scalar(const double t, const double a, const double b) {
        if (!bounds_valid(a, b) || !std::isfinite(t)) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        return std::exp(uniform_cgf_scalar(t, a, b));
    }

    double uniform_cgf_scalar(const double t, const double a, const double b) {
        if (!bounds_valid(a, b) || !std::isfinite(t)) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        // log of e^(t mean) sinh(h) / h with h = t(b-a)/2, which neither cancels for small
        // t nor overflows for large t the way log(MGF) did.
        return t * uniform_mean(a, b) + detail::log_sinhc(0.5 * t * (b - a));
    }

    double uniform_sample(const double a, const double b) {
        if (!bounds_valid(a, b)) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        std::uniform_real_distribution dist(a, b);
        return dist(rng());
    }

    // Invalid parameters make every output NaN; a non-finite input only its own.
    void uniform_pdf_batch(const double* x_data, double* output, const size_t n, const double a, const double b,
                           const double stepSize) {
        // The density is constant on [a, b], so hoist it.
        if (!bounds_valid(a, b)) {
            std::fill_n(output, n, std::numeric_limits<double>::quiet_NaN());
            return;
        }

        const double density = 1.0 / (b - a);

        for (size_t i = 0; i < n; i++) {
            const double x = x_data[i] + stepSize * static_cast<double>(i);
            if (!std::isfinite(x)) {
                output[i] = std::numeric_limits<double>::quiet_NaN();
                continue;
            }
            output[i] = (x < a || x > b) ? 0.0 : density;
        }
    }
    void uniform_cdf_batch(const double* x_data, double* output, const size_t n, const double a, const double b,
                           const double stepSize) {
        if (!bounds_valid(a, b)) {
            std::fill_n(output, n, std::numeric_limits<double>::quiet_NaN());
            return;
        }

        // A division, not a reciprocal multiply, to stay bit-identical to the scalar path.
        const double range = b - a;

        for (size_t i = 0; i < n; i++) {
            const double x = x_data[i] + stepSize * static_cast<double>(i);
            if (!std::isfinite(x)) {
                output[i] = std::numeric_limits<double>::quiet_NaN();
                continue;
            }
            if (x <= a) {
                output[i] = 0.0;
            } else if (x >= b) {
                output[i] = 1.0;
            } else {
                output[i] = (x - a) / range;
            }
        }
    }

    void uniform_mgf_batch(const double* t_data, double* output, const size_t n, const double a, const double b,
                           const double stepSize) {
        for (size_t i = 0; i < n; i++) {
            output[i] = uniform_mgf_scalar(t_data[i] + stepSize * static_cast<double>(i), a, b);
        }
    }

    void uniform_cgf_batch(const double* t_data, double* output, const size_t n, const double a, const double b,
                           const double stepSize) {
        for (size_t i = 0; i < n; i++) {
            output[i] = uniform_cgf_scalar(t_data[i] + stepSize * static_cast<double>(i), a, b);
        }
    }

} // namespace probforge::math
