// Beta distribution. See include/probforge/math/beta.h.
#include <cmath>
#include <limits>
#include <probforge/math/beta.h>
#include <probforge/math/rng.h>
#include <random>
#include "special.h"

namespace probforge::math {

    double beta_pdf_scalar(const double x, const double alpha, const double beta) {
        if (!std::isfinite(x) || !std::isfinite(alpha) || !std::isfinite(beta) || alpha <= 0.0 || beta <= 0.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        // Outside support
        if (x < 0.0 || x > 1.0) {
            return 0.0;
        }

        const double y = 1.0 - x;
        if (alpha >= 1.0 && beta >= 1.0) {
            return std::exp(detail::log_binomial_kernel(alpha - 1.0, beta - 1.0, x, y)) * (alpha + beta - 1.0);
        }

        // A shape below 1 puts a pole at its endpoint. Elsewhere, shift both shapes up
        // by one, since the kernel needs non-negative exponents.
        if (x == 0.0) return alpha < 1.0 ? std::numeric_limits<double>::infinity() : (alpha == 1.0 ? beta : 0.0);
        if (y == 0.0) return beta < 1.0 ? std::numeric_limits<double>::infinity() : (beta == 1.0 ? alpha : 0.0);
        return std::exp(detail::log_binomial_kernel(alpha, beta, x, y)) * (alpha / x) * (beta / y) / (alpha + beta);
    }

    double beta_cdf_scalar(const double x, const double alpha, const double beta) {
        if (!std::isfinite(x) || !std::isfinite(alpha) || !std::isfinite(beta) || alpha <= 0.0 || beta <= 0.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        return detail::incomplete_beta(alpha, beta, x, 1.0 - x, false);
    }

    // Unguarded, a negative shape returned a plausible number: beta_variance(-1, -2)
    // gave -0.111, and a negative variance is not something a caller would catch.
    namespace {
        inline bool beta_shapes_valid(const double alpha, const double beta) {
            return std::isfinite(alpha) && std::isfinite(beta) && alpha > 0.0 && beta > 0.0;
        }
    } // namespace

    double beta_mean(const double alpha, const double beta) {
        if (!beta_shapes_valid(alpha, beta)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return alpha / (alpha + beta);
    }

    double beta_variance(const double alpha, const double beta) {
        if (!beta_shapes_valid(alpha, beta)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        const double sum = alpha + beta;
        return (alpha * beta) / (sum * sum * (sum + 1.0));
    }

    double beta_stddev(const double alpha, const double beta) { return std::sqrt(beta_variance(alpha, beta)); }

    double beta_sample(const double alpha, const double beta) {
        // std::gamma_distribution is undefined for a non-positive shape.
        if (!std::isfinite(alpha) || !std::isfinite(beta) || alpha <= 0.0 || beta <= 0.0) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        // log of a Gamma(shape, 1) draw. Below shape 1 it is drawn as Gamma(shape + 1) U^(1/shape),
        // because the direct draw underflows: for shape 0.001 about half of them are exactly 0, and
        // two zeros made this return NaN.
        const auto log_gamma_draw = [](const double shape) {
            if (shape >= 1.0) return std::log(std::gamma_distribution<double>(shape, 1.0)(rng()));
            const double boosted = std::log(std::gamma_distribution<double>(shape + 1.0, 1.0)(rng()));
            return boosted + std::log1p(-std::uniform_real_distribution<double>(0.0, 1.0)(rng())) / shape;
        };
        const double log_a = log_gamma_draw(alpha);
        const double log_b = log_gamma_draw(beta);
        return 1.0 / (1.0 + std::exp(log_b - log_a));
    }

} // namespace probforge::math
