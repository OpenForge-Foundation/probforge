// Special functions shared by the distributions. See special.h.
#include "special.h"
#include <algorithm>
#include <cmath>
#include <config.h>
#include <limits>
#include <utility>

namespace probforge::math::detail {

    namespace {
        constexpr double HALF_LOG_2PI = 0.91893853320467274178;
        constexpr double SQRT_2PI_VALUE = 2.50662827463100050242;

        // log Gamma(n+1) minus Stirling's formula. Forming lgamma itself is what loses
        // digits: near n = 1e6 it is 1.3e7, whose ULP is already 2e-9.
        double stirling_error(const double n) {
            if (n < 16.0) return std::lgamma(n + 1.0) - (n + 0.5) * std::log(n) + n - HALF_LOG_2PI;
            const double s = 1.0 / (n * n);
            return (1.0 / 12.0 - s * (1.0 / 360.0 - s * (1.0 / 1260.0 - s * (1.0 / 1680.0 - s / 1188.0)))) / n;
        }

        // x log(x/m) + m - x, the exponent of a Poisson or binomial term around its
        // mean (Loader 2000). Near x = m it is expanded in u = (x-m)/(x+m), since the
        // direct form cancels there.
        double deviance(const double x, const double m) {
            if (x == 0.0) return m;
            const double diff = x - m;
            const double u = 0.5 * diff / (0.5 * x + 0.5 * m);
            if (!(std::fabs(u) <= 0.1)) {
                const double ratio = x / m;
                const bool in_range = ratio > 0.0 && std::isfinite(ratio);
                return x * (in_range ? std::log(ratio) : std::log(x) - std::log(m)) - diff;
            }

            const double u2 = u * u;
            double sum = diff * u;
            double power = 2.0 * x * u;
            for (int j = 3; j < 40; j += 2) {
                power *= u2;
                const double next = sum + power / j;
                if (next == sum) break;
                sum = next;
            }
            return sum;
        }

        // Large-shape limit of P or Q (Temme 1979): a normal tail plus one correction
        // term. The error is O(1/a^2), below double precision where this is used.
        double gamma_asymptotic(const double a, const double x, const bool upper) {
            const double d = deviance(a, x);
            if (d > 800.0) return (x < a) == upper ? 1.0 : 0.0; // e^-d is 0, so nothing is left to correct
            const double sign = (x < a) ? -1.0 : 1.0;
            const double eta = sign * std::sqrt(2.0 * d / a);
            const double correction = -1.0 / 3.0 + eta * (1.0 / 12.0 + eta * (-2.0 / 135.0 + eta / 864.0));
            const double shift = std::exp(-d) * (correction - 1.0 / (540.0 * a)) / (SQRT_2PI_VALUE * std::sqrt(a));
            // Each tail is formed directly; 1 minus the other would lose a small one.
            const double z = sign * std::sqrt(d);
            return upper ? 0.5 * std::erfc(z) + shift : 0.5 * std::erfc(-z) - shift;
        }

        // Evaluates 1 / (b0 + a1/(b1 + a2/(b2 + ...))) by Lentz's method, or NaN if it does
        // not settle within MAX_ITER terms. next(j, a, b) supplies the j-th coefficients.
        template<typename Next>
        double continued_fraction(const double b0, Next next) {
            const auto guard = [](const double v) { return std::fabs(v) < FPMIN ? FPMIN : v; };
            double numer = guard(b0);
            double denom = 0.0;
            double value = numer;
            for (unsigned int j = 1; j <= MAX_ITER; ++j) {
                double a, b;
                next(static_cast<double>(j), a, b);
                denom = 1.0 / guard(b + a * denom);
                numer = guard(b + a / numer);
                const double step = numer * denom;
                value *= step;
                if (std::fabs(step - 1.0) < EPS) return 1.0 / value;
            }
            return std::numeric_limits<double>::quiet_NaN();
        }

        double clamp_probability(const double p) { return std::isnan(p) ? p : std::min(std::max(p, 0.0), 1.0); }
    } // namespace

    double log_poisson_kernel(const double x, const double lambda, const double log_lambda) {
        if (x == 0.0) return -lambda;
        if (x < 16.0) return x * log_lambda - lambda - std::lgamma(x + 1.0);
        return -stirling_error(x) - deviance(x, lambda) - HALF_LOG_2PI - 0.5 * std::log(x);
    }

    double log_binomial_kernel(const double x, const double y, const double p, const double q) {
        // log of the smaller-complement form, so p near 0 or 1 keeps its digits.
        if (x == 0.0) return y == 0.0 ? 0.0 : y * (p < 0.5 ? std::log1p(-p) : std::log(q));
        if (y == 0.0) return x * (q < 0.5 ? std::log1p(-q) : std::log(p));
        if (p == 0.0 || q == 0.0) return -std::numeric_limits<double>::infinity();

        const double n = x + y;
        return stirling_error(n) - stirling_error(x) - stirling_error(y) - deviance(x, n * p) - deviance(y, n * q) -
               HALF_LOG_2PI - 0.5 * (std::log(x) + std::log(y / n));
    }

    double incomplete_gamma(const double a, const double x, const bool upper) {
        if (x <= 0.0) return upper ? 1.0 : 0.0;
        if (std::isinf(x)) return upper ? 0.0 : 1.0;

        // The expansions below need about 8 sqrt(a) terms, so hand over well before that matters.
        constexpr double ASYMPTOTIC_SHAPE = 1e8;
        if (a >= ASYMPTOTIC_SHAPE) return clamp_probability(gamma_asymptotic(a, x, upper));

        const double prefix = std::exp(log_poisson_kernel(a, x, std::log(x))); // x^a e^-x / Gamma(a+1)
        if (x < a + 1.0) {
            // P = prefix * sum_j x^j / ((a+1)...(a+j)), DLMF 8.11.4
            double term = 1.0;
            double sum = 1.0;
            for (double j = 1.0; term > sum * 1e-19; j += 1.0) {
                term *= x / (a + j);
                sum += term;
            }
            return clamp_probability(upper ? 1.0 - prefix * sum : prefix * sum);
        }

        // Q = prefix * a / (x+1-a - 1(1-a)/(x+3-a - 2(2-a)/(x+5-a - ...))), DLMF 8.9.2
        const double fraction = continued_fraction(x + 1.0 - a, [=](const double j, double& num, double& den) {
            num = j * (a - j);
            den = x + 2.0 * j + 1.0 - a;
        });
        return clamp_probability(upper ? prefix * a * fraction : 1.0 - prefix * a * fraction);
    }

    double incomplete_beta(double a, double b, double x, double y, bool upper) {
        if (x <= 0.0) return upper ? 1.0 : 0.0;
        if (y <= 0.0) return upper ? 0.0 : 1.0;

        // The fraction converges quickly only below the mean, so reflect: I_x(a,b) = 1 - I_y(b,a).
        if (x > (a + 1.0) / (a + b + 2.0)) {
            std::swap(a, b);
            std::swap(x, y);
            upper = !upper;
        }

        // Two steps of DLMF 8.17.22 taken at once (DiDonato and Morris 1992). Taken singly,
        // the first is 1 - (a+b)x/(a+1), which cancels for large a and x near 1.
        const double prefix = std::exp(log_binomial_kernel(a, b, x, y)) * (b / (a + b)) * a; // x^a y^b / B(a,b)
        const double above_mean = a * y - b * x;
        const double fraction =
                continued_fraction(a / (a + 1.0) * (above_mean + 1.0), [=](const double n, double& num, double& den) {
                    const double before = n - 1.0; // grouped so that a tiny a survives n = 1
                    const double d = a + (n + before);
                    const double cross = n * (b - n) * x / d;
                    num = (a + before) * ((a + b + before) / d) * x * cross;
                    den = n + cross + (a + n) / (d + 2.0) * (above_mean + 1.0 + n * (1.0 + y));
                });
        return clamp_probability(upper ? 1.0 - prefix * fraction : prefix * fraction);
    }

    double log_sinhc(const double h) {
        const double g = std::fabs(h);
        if (g < 0.2) {
            const double s = g * g;
            return s *
                   (1.0 / 6.0 -
                    s * (1.0 / 180.0 -
                         s * (1.0 / 2835.0 - s * (1.0 / 37800.0 - s * (1.0 / 467775.0 - s * (691.0 / 3831077250.0))))));
        }
        return g + std::log(-std::expm1(-2.0 * g)) - std::log(2.0 * g);
    }

} // namespace probforge::math::detail
