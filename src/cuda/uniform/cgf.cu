// src/cuda/uniform/cgf.cu

#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include "probforge/cuda/executor.cuh"
#include "probforge/cuda/uniform.cuh"
#include "probforge/math/constants.h"
#include "uniform_device.cuh"

namespace probforge::cuda::uniform {
    // CUDA kernel
    __global__ void uniform_cgf_kernel(const double* t, double* output, const int n, const double a, const double b,
                                       const double stepSize, const int offset) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int global_idx = idx + offset;

        if (idx < n) {
            double t_val = t[idx] + stepSize * global_idx;

            if (!isfinite(t_val) || !isfinite(b - a) || a >= b) {
                output[idx] = nan("");
                return;
            }

            output[idx] = cgf(t_val, a, b);
        }
    }

    // Dispatcher
    void uniform_cgf_dispatcher(const double* t, double* output, const int n, const double a, const double b,
                                const double stepSize) {
        DeviceContext<double, double>& ctx = get_context<double, double>(n);

        execute_cuda_kernel<double, double>(uniform_cgf_kernel, t, output, ctx.dev_in, ctx.dev_out, n,
                                            StreamingThresholds::SIMPLE_MATH, a, b, stepSize);
    }
} // namespace probforge::cuda::uniform
