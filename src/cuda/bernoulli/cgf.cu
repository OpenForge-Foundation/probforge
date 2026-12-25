// src/cuda/bernoulli/cgf.cu

#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include "probforge/cuda/bernoulli.cuh"
#include "probforge/cuda/executor.cuh"
#include "probforge/math/constants.h"

namespace probforge::cuda::bernoulli {
    // CUDA kernel
    __global__ void bernoulli_cgf_kernel(const double* t, double* output, const int n, const double p,
                                         const int stepSize, const int offset) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int global_idx = idx + offset;

        if (idx < n) {
            double t_val = t[idx] + static_cast<double>(stepSize) * global_idx;

            if (!isfinite(t_val) || !isfinite(p) || p < 0.0 || p > 1.0) {
                output[idx] = nan("");
                return;
            }

            // The same split as the CPU: the log of the MGF overflows for large t and cancels near 0.
            if (t_val > 700.0) {
                output[idx] = t_val + log(p + (1.0 - p) * exp(-t_val));
                return;
            }
            const double shift = p * expm1(t_val);
            output[idx] = (shift > -0.5) ? log1p(shift) : log((1.0 - p) + p * exp(t_val));
        }
    }

    // Dispatcher
    void bernoulli_cgf_dispatcher(const double* t, double* output, const int n, const double p, const int stepSize) {
        DeviceContext<double, double>& ctx = get_context<double, double>(n);

        execute_cuda_kernel<double, double>(bernoulli_cgf_kernel, t, output, ctx.dev_in, ctx.dev_out, n,
                                            StreamingThresholds::COMPLEX_MATH, p, stepSize);
    }
} // namespace probforge::cuda::bernoulli
