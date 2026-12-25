// include/probforge/cuda/poisson_device.cuh
// Device-side Poisson helpers shared by the PMF and CDF kernels. They mirror src/math/special.cpp.
#pragma once

#include <cmath>
#include <cuda_runtime.h>

namespace probforge::cuda::poisson {
    // x log(x/m) + m - x, expanded near x = m where the direct form cancels (Loader 2000).
    __device__ inline double deviance(const double x, const double m) {
        if (x == 0.0) return m;
        const double diff = x - m;
        const double u = 0.5 * diff / (0.5 * x + 0.5 * m);
        if (!(fabs(u) <= 0.1)) {
            const double ratio = x / m;
            const bool in_range = ratio > 0.0 && isfinite(ratio);
            return x * (in_range ? log(ratio) : log(x) - log(m)) - diff;
        }

        double sum = diff * u;
        double power = 2.0 * x * u;
        for (int j = 3; j < 40; j += 2) {
            power *= u * u;
            const double next = sum + power / j;
            if (next == sum) break;
            sum = next;
        }
        return sum;
    }

    // P(X = x) for integral x >= 0.
    __device__ inline double pmf(const double x, const double lambda) {
        if (x == 0.0) return exp(-lambda);
        if (x < 16.0) return exp(x * log(lambda) - lambda - lgamma(x + 1.0));
        const double s = 1.0 / (x * x);
        const double stirling_error =
                (1.0 / 12.0 - s * (1.0 / 360.0 - s * (1.0 / 1260.0 - s * (1.0 / 1680.0 - s / 1188.0)))) / x;
        return exp(-stirling_error - deviance(x, lambda)) / sqrt(6.283185307179586 * x);
    }
} // namespace probforge::cuda::poisson
