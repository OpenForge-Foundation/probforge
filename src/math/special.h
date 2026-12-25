// Special functions shared by the distributions. Internal: not installed, not bound to Python.
#ifndef PROBFORGE_MATH_SPECIAL_H
#define PROBFORGE_MATH_SPECIAL_H

namespace probforge::math::detail {
    /** @brief log(e^-lambda lambda^x / Gamma(x+1)) for real x >= 0, accurate at any magnitude. */
    double log_poisson_kernel(double x, double lambda, double log_lambda);

    /**
     * @brief log(p^x q^y / ((x+y+1) B(x+1, y+1))) for real x, y >= 0 and q = 1 - p.
     *
     * For integers this is the binomial log PMF of x successes and y failures.
     */
    double log_binomial_kernel(double x, double y, double p, double q);

    /** @brief Regularized incomplete gamma P(a, x), or Q = 1 - P when @p upper. */
    double incomplete_gamma(double a, double x, bool upper);

    /** @brief Regularized incomplete beta I_x(a, b), or 1 - I when @p upper. Takes y = 1 - x separately. */
    double incomplete_beta(double a, double b, double x, double y, bool upper);

    /** @brief log(sinh(h) / h), the shape shared by both uniform CGFs. Even in h, never overflows. */
    double log_sinhc(double h);
} // namespace probforge::math::detail

#endif // PROBFORGE_MATH_SPECIAL_H
