// src/api/hypergeometric.cpp
#include <probforge/math/hypergeometric.h>

extern "C" double pf_hypergeometric_pmf(const int k, const int population, const int successes, const int draws) {
    return probforge::math::hypergeometric_pmf_scalar(k, population, successes, draws);
}

extern "C" double pf_hypergeometric_logpmf(const int k, const int population, const int successes, const int draws) {
    return probforge::math::hypergeometric_logpmf_scalar(k, population, successes, draws);
}

extern "C" double pf_hypergeometric_cdf(const int k, const int population, const int successes, const int draws) {
    return probforge::math::hypergeometric_cdf_scalar(k, population, successes, draws);
}

extern "C" double pf_hypergeometric_mean(const int population, const int successes, const int draws) {
    return probforge::math::hypergeometric_mean(population, successes, draws);
}

extern "C" double pf_hypergeometric_variance(const int population, const int successes, const int draws) {
    return probforge::math::hypergeometric_variance(population, successes, draws);
}

extern "C" double pf_hypergeometric_stddev(const int population, const int successes, const int draws) {
    return probforge::math::hypergeometric_stddev(population, successes, draws);
}

extern "C" double pf_hypergeometric_mgf(const double t, const int population, const int successes, const int draws) {
    return probforge::math::hypergeometric_mgf_scalar(t, population, successes, draws);
}

extern "C" double pf_hypergeometric_cgf(const double t, const int population, const int successes, const int draws) {
    return probforge::math::hypergeometric_cgf_scalar(t, population, successes, draws);
}

extern "C" int pf_hypergeometric_sample(const int population, const int successes, const int draws) {
    return probforge::math::hypergeometric_sample(population, successes, draws);
}
