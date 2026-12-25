// Gamma distribution. See include/probforge/math/gamma.h.
#include <cmath>
#include <limits>
#include <probforge/math/gamma.h>
#include <probforge/math/rng.h>
#include <random>
#include "special.h"

namespace probforge::math {

    double gamma_pdf_scalar(const double x, const double alpha, const double theta) {
        if (!std::isfinite(x) || !std::isfinite(alpha) || !std::isfinite(theta) || alpha <= 0.0 || theta <= 0.0) {
            return std::numeric_limits<double>::quiet_NaN(); // invalid params or non-finite x
        }

        if (x < 0.0) return 0.0;

        const double z = x / theta;
        if (std::isinf(z)) return 0.0;
        if (alpha >= 1.0) return std::exp(detail::log_poisson_kernel(alpha - 1.0, z, std::log(z))) / theta;

        // Shifted up by one, since the kernel needs a non-negative exponent.
        if (z == 0.0) return std::numeric_limits<double>::infinity();
        return std::exp(detail::log_poisson_kernel(alpha, z, std::log(z))) * (alpha / z) / theta;
    }

    double gamma_cdf_scalar(const double x, const double alpha, const double theta) {
        if (!std::isfinite(x) || !std::isfinite(alpha) || !std::isfinite(theta) || alpha <= 0.0 || theta <= 0.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        return detail::incomplete_gamma(alpha, x / theta, false);
    }

    double gamma_mean(const double alpha, const double theta) {
        if (!std::isfinite(alpha) || !std::isfinite(theta) || alpha <= 0.0 || theta <= 0.0)
            return std::numeric_limits<double>::quiet_NaN();
        return alpha * theta;
    }

    double gamma_variance(const double alpha, const double theta) {
        if (!std::isfinite(alpha) || !std::isfinite(theta) || alpha <= 0.0 || theta <= 0.0)
            return std::numeric_limits<double>::quiet_NaN();
        return alpha * theta * theta;
    }

    double gamma_stddev(const double alpha, const double theta) { return std::sqrt(gamma_variance(alpha, theta)); }

    double gamma_mgf_scalar(const double t, const double alpha, const double theta) {
        if (!std::isfinite(t) || !std::isfinite(alpha) || !std::isfinite(theta) || alpha <= 0.0 || theta <= 0.0 ||
            t >= 1.0 / theta) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return std::pow(1.0 - theta * t, -alpha);
    }

    // From the formula, not log(MGF): the MGF overflows for large alpha.
    double gamma_cgf_scalar(const double t, const double alpha, const double theta) {
        if (!std::isfinite(t) || !std::isfinite(alpha) || !std::isfinite(theta) || alpha <= 0.0 || theta <= 0.0 ||
            t >= 1.0 / theta) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return -alpha * std::log1p(-theta * t);
    }

    double gamma_sample(const double alpha, const double theta) {
        if (!std::isfinite(alpha) || !std::isfinite(theta) || alpha <= 0.0 || theta <= 0.0)
            return std::numeric_limits<double>::quiet_NaN();

        std::gamma_distribution dist(alpha, theta);
        return dist(rng());
    }

} // namespace probforge::math
