// src/api/poisson.cpp
#include <cstdint>
#include <probforge/math/poisson.h>

extern "C" double pf_poisson_pmf(const double x, const double lambda) {
    return probforge::math::poisson_pmf_scalar(x, lambda);
}

extern "C" double pf_poisson_cdf(const double x, const double lambda) {
    return probforge::math::poisson_cdf_scalar(x, lambda);
}

extern "C" double pf_poisson_mean(const double lambda) { return probforge::math::poisson_mean(lambda); }

extern "C" double pf_poisson_variance(const double lambda) { return probforge::math::poisson_variance(lambda); }

extern "C" double pf_poisson_stddev(const double lambda) { return probforge::math::poisson_stddev(lambda); }

extern "C" double pf_poisson_mgf(const double t, const double lambda) {
    return probforge::math::poisson_mgf_scalar(t, lambda);
}

extern "C" double pf_poisson_cgf(const double t, const double lambda) {
    return probforge::math::poisson_cgf_scalar(t, lambda);
}

extern "C" std::int64_t pf_poisson_sample(const double lambda) { return probforge::math::poisson_sample(lambda); }
