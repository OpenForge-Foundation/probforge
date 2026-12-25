// Geometric distribution. See include/probforge/math/geometric.h.
#include <cmath>
#include <limits>
#include <probforge/math/geometric.h>
#include <probforge/math/rng.h>
#include <random>

namespace probforge::math {

    double geometric_pmf_scalar(const int k, const double p) {
        if (!std::isfinite(p) || p <= 0.0 || p > 1.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        // Support starts at 1.
        if (k < 1) {
            return 0.0;
        }

        // log1p rather than pow(1 - p, k - 1): rounding 1 - p costs digits that a large k multiplies.
        return k == 1 ? p : p * std::exp((k - 1.0) * std::log1p(-p));
    }

    double geometric_cdf_scalar(const int k, const double p) {
        if (!std::isfinite(p) || p <= 0.0 || p > 1.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        if (k < 1) {
            return 0.0;
        }

        // 1 - (1-p)^k cancels for small p: at p = 1e-15 it cost three of four
        // correct digits. The expm1 log form keeps full precision throughout.
        return -std::expm1(static_cast<double>(k) * std::log1p(-p));
    }

    double geometric_mean(const double p) {
        if (!std::isfinite(p) || p <= 0.0 || p > 1.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return 1.0 / p;
    }

    double geometric_variance(const double p) {
        if (!std::isfinite(p) || p <= 0.0 || p > 1.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return (1.0 - p) / (p * p);
    }

    double geometric_stddev(const double p) {
        if (!std::isfinite(p) || p <= 0.0 || p > 1.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return std::sqrt((1.0 - p) / (p * p));
    }

    double geometric_mgf_scalar(const double t, const double p) {
        if (!std::isfinite(t) || !std::isfinite(p) || p <= 0.0 || p > 1.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        return std::exp(geometric_cgf_scalar(t, p));
    }

    double geometric_cgf_scalar(const double t, const double p) {
        if (!std::isfinite(t) || !std::isfinite(p) || p <= 0.0 || p > 1.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        // log(p e^t / (1 - (1-p)e^t)), rearranged so that nothing cancels for small t.
        const double scaled = (1.0 - p) / p * std::expm1(t);
        if (scaled >= 1.0) return std::numeric_limits<double>::quiet_NaN();

        return t - std::log1p(-scaled);
    }

    std::int64_t geometric_sample(const double p) {
        if (!std::isfinite(p) || p <= 0.0 || p > 1.0) {
            return -1;
        }

        // Inverse CDF, formed in double: std::geometric_distribution<int> wrapped to an
        // unrelated number once the draw passed INT_MAX. Saturates at the int64 limit.
        const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng());
        const double failures = std::floor(std::log1p(-u) / std::log1p(-p));
        if (failures >= 9.2e18) return std::numeric_limits<std::int64_t>::max();
        return static_cast<std::int64_t>(failures) + 1;
    }

} // namespace probforge::math
