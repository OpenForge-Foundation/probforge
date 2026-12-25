// src/cuda/poisson/cdf.cu

#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include "poisson_device.cuh"
#include "probforge/cuda/executor.cuh"
#include "probforge/cuda/poisson.cuh"
#include "probforge/math/constants.h"

namespace probforge::cuda::poisson {
    // P(X <= k) for integral k >= 0.
    __device__ double poisson_cdf_device(const double k, const double lambda) {
        // Large k: Temme's (1979) normal tail with corrections, for Q(a, lambda) at a = k + 1.
        constexpr double ASYMPTOTIC_K = 1e5;
        if (k >= ASYMPTOTIC_K) {
            const double a = k + 1.0;
            const double d = deviance(a, lambda);
            if (d > 800.0) return (lambda < a) ? 1.0 : 0.0; // e^-d is 0, so nothing is left to correct
            const double z = (lambda < a) ? -sqrt(d) : sqrt(d);
            const double eta = z * sqrt(2.0 / a);
            const double c0 =
                    -1.0 / 3.0 + eta * (1.0 / 12.0 + eta * (-2.0 / 135.0 + eta * (1.0 / 864.0 + eta / 2835.0)));
            const double c1 = -1.0 / 540.0 + eta * (-1.0 / 288.0 + eta / 378.0);
            const double tail = 0.5 * erfc(z) + exp(-d) * (c0 + c1 / a) / sqrt(6.283185307179586 * a);
            return fmin(fmax(tail, 0.0), 1.0);
        }

        // Otherwise sum whichever tail k is in, outward from k. That is a few thousand
        // terms at most, where summing up from 0 could keep the GPU busy indefinitely.
        const bool below = k <= lambda;
        double j = below ? k : k + 1.0;
        double term = pmf(j, lambda);
        double sum = term;
        while (term > sum * 1e-17) {
            term *= below ? j / lambda : lambda / (j + 1.0);
            sum += term;
            j += below ? -1.0 : 1.0;
        }
        return below ? fmin(sum, 1.0) : fmax(1.0 - sum, 0.0);
    }

    // CUDA kernel
    __global__ void poisson_cdf_kernel(const double* x, double* output, const int n, const double lambda,
                                       const int stepSize, const int offset) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int global_idx = idx + offset;

        if (idx < n) {
            double x_val = x[idx] + static_cast<double>(stepSize) * global_idx;

            if (!isfinite(x_val) || !isfinite(lambda) || lambda <= 0.0) {
                output[idx] = nan("");
                return;
            }

            if (x_val < 0.0) {
                output[idx] = 0.0;
                return;
            }

            output[idx] = poisson_cdf_device(floor(x_val), lambda);
        }
    }

    // Dispatcher
    void poisson_cdf_dispatcher(const double* x, double* output, const int n, const double lambda, const int stepSize) {
        DeviceContext<double, double>& ctx = get_context<double, double>(n);

        execute_cuda_kernel<double, double>(poisson_cdf_kernel, x, output, ctx.dev_in, ctx.dev_out, n,
                                            StreamingThresholds::SIMPLE_MATH, lambda, stepSize);
    }
} // namespace probforge::cuda::poisson
