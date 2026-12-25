// src/cuda/utils/manhattan_distance.cu

#include <cmath>
#include <cuda_runtime.h>
#include "probforge/cuda/distance_device.cuh"
#include "probforge/cuda/utils.cuh"

namespace probforge::cuda::utils {

    // Sum of the absolute differences of each pair of rows.
    __global__ void manhattan_distance_kernel(const double* x_input, const double* y_input, double* output,
                                              const int dims, const int batch_count, const int lanes) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int b = idx / lanes;
        const int lane = idx % lanes;
        if (b >= batch_count) return;

        const double* x = x_input + static_cast<size_t>(b) * dims;
        const double* y = y_input + static_cast<size_t>(b) * dims;

        bool finite = true;
        double sum_abs = 0.0;

        for (int i = lane; i < dims; i += lanes) {
            finite = finite && isfinite(x[i]) && isfinite(y[i]);
            sum_abs += fabs(x[i] - y[i]);
        }

        finite = all_lanes(finite, lanes);
        sum_abs = sum_lanes(sum_abs, lanes);
        if (lane == 0) output[b] = finite ? sum_abs : nan("");
    }

    void manhattan_distance_dispatcher(const double* x_input, const double* y_input, double* output, const int dims,
                                       const int batch_count) {
        run_distance_kernel(manhattan_distance_kernel, x_input, y_input, output, dims, batch_count);
    }
} // namespace probforge::cuda::utils
