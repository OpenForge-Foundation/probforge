// src/cuda/utils/euclidean_distance.cu

#include <cmath>
#include <cuda_runtime.h>
#include "probforge/cuda/distance_device.cuh"
#include "probforge/cuda/utils.cuh"

namespace probforge::cuda::utils {

    // Square root of the summed squared differences of each pair of rows.
    __global__ void euclidean_distance_kernel(const double* x_input, const double* y_input, double* output,
                                              const int dims, const int batch_count, const int lanes) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int b = idx / lanes;
        const int lane = idx % lanes;
        if (b >= batch_count) return;

        const double* x = x_input + static_cast<size_t>(b) * dims;
        const double* y = y_input + static_cast<size_t>(b) * dims;

        bool finite = true;
        double sum_sq = 0.0;

        for (int i = lane; i < dims; i += lanes) {
            finite = finite && isfinite(x[i]) && isfinite(y[i]);
            const double diff = x[i] - y[i];
            sum_sq += diff * diff;
        }

        if (!all_lanes(finite, lanes)) {
            if (lane == 0) output[b] = nan("");
            return;
        }
        sum_sq = sum_lanes(sum_sq, lanes);

        // Only squaring can leave the range of a double, so redo those cases scaled.
        if (sum_sq < 1e-280 || isinf(sum_sq)) {
            double scale = 0.0;
            for (int i = lane; i < dims; i += lanes) scale = fmax(scale, fabs(x[i] - y[i]));
            scale = max_lanes(scale, lanes);
            if (scale == 0.0 || isinf(scale)) {
                if (lane == 0) output[b] = scale;
                return;
            }

            sum_sq = 0.0;
            for (int i = lane; i < dims; i += lanes) {
                const double diff = (x[i] - y[i]) / scale;
                sum_sq += diff * diff;
            }
            sum_sq = sum_lanes(sum_sq, lanes);
            if (lane == 0) output[b] = scale * sqrt(sum_sq);
            return;
        }

        if (lane == 0) output[b] = sqrt(sum_sq);
    }

    void euclidean_distance_dispatcher(const double* x_input, const double* y_input, double* output, const int dims,
                                       const int batch_count) {
        run_distance_kernel(euclidean_distance_kernel, x_input, y_input, output, dims, batch_count);
    }
} // namespace probforge::cuda::utils
