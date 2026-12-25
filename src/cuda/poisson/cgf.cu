// src/cuda/poisson/cgf.cu

#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include "probforge/cuda/executor.cuh"
#include "probforge/cuda/poisson.cuh"
#include "probforge/math/constants.h"

namespace probforge::cuda::poisson {
    // CUDA kernel
    __global__ void poisson_cgf_kernel(const double* t, double* output, const int n, const double lambda,
                                       const int stepSize, const int offset) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int global_idx = idx + offset;

        if (idx < n) {
            double t_val = t[idx] + static_cast<double>(stepSize) * global_idx;

            if (!isfinite(t_val) || !isfinite(lambda) || lambda <= 0.0) {
                output[idx] = nan("");
                return;
            }

            output[idx] = lambda * expm1(t_val);
        }
    }

    // Dispatcher
    void poisson_cgf_dispatcher(const double* t, double* output, const int n, const double lambda, const int stepSize) {
        DeviceContext<double, double>& ctx = get_context<double, double>(n);

        execute_cuda_kernel<double, double>(poisson_cgf_kernel, t, output, ctx.dev_in, ctx.dev_out, n,
                                            StreamingThresholds::SIMPLE_MATH, lambda, stepSize);
    }
} // namespace probforge::cuda::poisson
