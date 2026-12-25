// Hypergeometric distribution. See include/probforge/math/hypergeometric.h.
#include <algorithm>
#include <cmath>
#include <limits>
#include <probforge/math/hypergeometric.h>
#include <probforge/math/rng.h>
#include <random>
#include "special.h"

namespace probforge::math {

    namespace {
        // Everything below assumes these hold.
        inline bool params_valid(const int population, const int successes, const int draws) {
            return population >= 0 && successes >= 0 && draws >= 0 && successes <= population && draws <= population;
        }

        // Smallest k with non-zero probability; see the header on why it can exceed 0.
        inline int support_min(const int population, const int successes, const int draws) {
            return std::max(0, draws - (population - successes));
        }

        // Largest k with non-zero probability.
        inline int support_max(const int successes, const int draws) { return std::min(draws, successes); }

        // Unvalidated; callers must have checked the parameters and that k is in support.
        // A ratio of binomial terms at p = n/N, whose powers of p cancel out.
        double log_pmf_unchecked(const int k, const int population, const int successes, const int draws) {
            if (population == 0) return 0.0;
            const int failures = population - successes;
            const double p = static_cast<double>(draws) / population;
            const double q = static_cast<double>(population - draws) / population;
            return detail::log_binomial_kernel(k, successes - k, p, q) +
                   detail::log_binomial_kernel(draws - k, failures - (draws - k), p, q) -
                   detail::log_binomial_kernel(draws, population - draws, p, q);
        }

        // P(k+1) / P(k), which only decreases with k.
        inline double step_up(const int k, const int population, const int successes, const int draws) {
            const double unseen_failures = static_cast<double>(population) - successes - draws + k + 1.0;
            return (static_cast<double>(successes) - k) * (static_cast<double>(draws) - k) /
                   ((k + 1.0) * unseen_failures);
        }

        // Sums of e^(tj) P(j) over j <= k and over j >= k, as multiples of the term at k.
        // Working outward from k cannot underflow, and stops once terms stop mattering.
        double sum_below(const int k, const int lo, const double t, const int population, const int successes,
                         const int draws) {
            double term = 1.0;
            double sum = 1.0;
            for (int j = k - 1; j >= lo; --j) {
                term *= std::exp(-t) / step_up(j, population, successes, draws);
                const double next = sum + term;
                if (next == sum) break;
                sum = next;
            }
            return sum;
        }

        double sum_above(const int k, const int hi, const double t, const int population, const int successes,
                         const int draws) {
            double term = 1.0;
            double sum = 1.0;
            for (int j = k; j < hi; ++j) {
                term *= std::exp(t) * step_up(j, population, successes, draws);
                const double next = sum + term;
                if (next == sum) break;
                sum = next;
            }
            return sum;
        }
    } // namespace

    double hypergeometric_logpmf_scalar(const int k, const int population, const int successes, const int draws) {
        if (!params_valid(population, successes, draws)) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        if (k < support_min(population, successes, draws) || k > support_max(successes, draws)) {
            return -std::numeric_limits<double>::infinity();
        }

        return log_pmf_unchecked(k, population, successes, draws);
    }

    double hypergeometric_pmf_scalar(const int k, const int population, const int successes, const int draws) {
        return std::exp(hypergeometric_logpmf_scalar(k, population, successes, draws));
    }

    double hypergeometric_cdf_scalar(const int k, const int population, const int successes, const int draws) {
        if (!params_valid(population, successes, draws)) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        const int lo = support_min(population, successes, draws);
        const int hi = support_max(successes, draws);

        if (k < lo) return 0.0;
        if (k >= hi) return 1.0;

        // Sum whichever tail k is in: starting at the bottom of the support instead
        // underflowed for large populations and reported 0 near the median.
        if (k <= hypergeometric_mean(population, successes, draws)) {
            const double tail = std::exp(log_pmf_unchecked(k, population, successes, draws)) *
                                sum_below(k, lo, 0.0, population, successes, draws);
            return std::min(tail, 1.0);
        }
        const double tail = std::exp(log_pmf_unchecked(k + 1, population, successes, draws)) *
                            sum_above(k + 1, hi, 0.0, population, successes, draws);
        return std::max(1.0 - tail, 0.0);
    }

    double hypergeometric_mean(const int population, const int successes, const int draws) {
        if (!params_valid(population, successes, draws) || population == 0) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        return static_cast<double>(draws) * static_cast<double>(successes) / static_cast<double>(population);
    }

    double hypergeometric_variance(const int population, const int successes, const int draws) {
        if (!params_valid(population, successes, draws) || population == 0) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        // Deterministic here, and the correction factor would evaluate 0/0.
        if (population == 1) return 0.0;

        const double N = population;
        const double K = successes;
        const double n = draws;

        return n * (K / N) * ((N - K) / N) * ((N - n) / (N - 1.0));
    }

    double hypergeometric_stddev(const int population, const int successes, const int draws) {
        return std::sqrt(hypergeometric_variance(population, successes, draws));
    }

    // Factored around the largest term of e^(tk) P(k), so a large t cannot overflow
    // the total before its log is taken.
    namespace {
        double log_mgf(const double t, const int population, const int successes, const int draws) {
            if (t == 0.0) return 0.0;

            const int hi = support_max(successes, draws);
            const int lo = support_min(population, successes, draws);

            // Terms rise while e^t P(k+1)/P(k) > 1, a ratio that only falls, so bisect for the peak.
            int peak = lo;
            for (int right = hi; peak < right;) {
                const int mid = peak + (right - peak) / 2;
                if (std::log(step_up(mid, population, successes, draws)) + t > 0.0) {
                    peak = mid + 1;
                } else {
                    right = mid;
                }
            }

            // Near t = 0 the log below would cancel, so expand around the mean:
            // K(t) = t E[X] + log(1 + E[e^(t(X - E[X])) - 1]).
            if (std::fabs(t) * (hi - lo) < 1.0) {
                const double mean = hypergeometric_mean(population, successes, draws);
                const double at_peak = std::exp(log_pmf_unchecked(peak, population, successes, draws));
                double shift = at_peak * std::expm1(t * (peak - mean));
                double p = at_peak;
                for (int j = peak - 1; j >= lo && p > at_peak * 1e-20; --j) {
                    p /= step_up(j, population, successes, draws);
                    shift += p * std::expm1(t * (j - mean));
                }
                p = at_peak;
                for (int j = peak; j < hi && p > at_peak * 1e-20; ++j) {
                    p *= step_up(j, population, successes, draws);
                    shift += p * std::expm1(t * (j + 1 - mean));
                }
                return t * mean + std::log1p(shift);
            }

            const double around_peak = sum_below(peak, lo, t, population, successes, draws) +
                                       sum_above(peak, hi, t, population, successes, draws) - 1.0;
            return t * peak + log_pmf_unchecked(peak, population, successes, draws) + std::log(around_peak);
        }
    } // namespace

    double hypergeometric_mgf_scalar(const double t, const int population, const int successes, const int draws) {
        if (!std::isfinite(t) || !params_valid(population, successes, draws) || population == 0) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        return std::exp(log_mgf(t, population, successes, draws));
    }

    double hypergeometric_cgf_scalar(const double t, const int population, const int successes, const int draws) {
        if (!std::isfinite(t) || !params_valid(population, successes, draws) || population == 0) {
            return std::numeric_limits<double>::quiet_NaN();
        }

        return log_mgf(t, population, successes, draws);
    }

    int hypergeometric_sample(const int population, const int successes, const int draws) {
        if (!params_valid(population, successes, draws)) {
            return -1; // signal invalid input
        }

        int remaining_population = population;
        int remaining_successes = successes;
        int observed = 0;

        std::uniform_real_distribution dist(0.0, 1.0);

        for (int i = 0; i < draws; ++i) {
            // Once either pool runs out the rest of the draw is determined.
            if (remaining_successes == 0) break;
            if (remaining_successes == remaining_population) {
                observed += draws - i;
                break;
            }

            const double p_success =
                    static_cast<double>(remaining_successes) / static_cast<double>(remaining_population);
            if (dist(rng()) < p_success) {
                ++observed;
                --remaining_successes;
            }
            --remaining_population;
        }

        return observed;
    }

} // namespace probforge::math
