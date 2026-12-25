// src/api/geometric.cpp
#include <cstdint>
#include <probforge/math/geometric.h>

extern "C" double pf_geometric_pmf(const int k, const double p) { return probforge::math::geometric_pmf_scalar(k, p); }

extern "C" double pf_geometric_cdf(const int k, const double p) { return probforge::math::geometric_cdf_scalar(k, p); }

extern "C" double pf_geometric_mean(const double p) { return probforge::math::geometric_mean(p); }

extern "C" double pf_geometric_variance(const double p) { return probforge::math::geometric_variance(p); }

extern "C" double pf_geometric_stddev(const double p) { return probforge::math::geometric_stddev(p); }

extern "C" double pf_geometric_mgf(const double t, const double p) {
    return probforge::math::geometric_mgf_scalar(t, p);
}

extern "C" double pf_geometric_cgf(const double t, const double p) {
    return probforge::math::geometric_cgf_scalar(t, p);
}

extern "C" std::int64_t pf_geometric_sample(const double p) { return probforge::math::geometric_sample(p); }
