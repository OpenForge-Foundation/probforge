// src/cuda/utils/cosine_similarity.cu

#include <cmath>
#include <cuda_runtime.h>
#include "probforge/cuda/distance_device.cuh"
#include "probforge/cuda/utils.cuh"

namespace probforge::cuda::utils {

    // Cosine of the angle between each pair of rows.
    __global__ void cosine_similarity_kernel(const double* x_input, const double* y_input, double* output,
                                             const int dims, const int batch_count, const int lanes) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int b = idx / lanes;
        const int lane = idx % lanes;
        if (b >= batch_count) return;

        const double* x = x_input + static_cast<size_t>(b) * dims;
        const double* y = y_input + static_cast<size_t>(b) * dims;

        bool finite = true;
        double max_x = 0.0;
        double max_y = 0.0;

        for (int i = lane; i < dims; i += lanes) {
            finite = finite && isfinite(x[i]) && isfinite(y[i]);
            max_x = fmax(max_x, fabs(x[i]));
            max_y = fmax(max_y, fabs(y[i]));
        }

        finite = all_lanes(finite, lanes);
        max_x = max_lanes(max_x, lanes);
        max_y = max_lanes(max_y, lanes);
        if (!finite || max_x == 0.0 || max_y == 0.0) {
            if (lane == 0) output[b] = nan("");
            return;
        }

        // Only direction matters, so scaling each vector first keeps the squares in range.
        double dot = 0.0;
        double norm_x = 0.0;
        double norm_y = 0.0;

        for (int i = lane; i < dims; i += lanes) {
            const double xv = x[i] / max_x;
            const double yv = y[i] / max_y;
            dot += xv * yv;
            norm_x += xv * xv;
            norm_y += yv * yv;
        }

        dot = sum_lanes(dot, lanes);
        norm_x = sum_lanes(norm_x, lanes);
        norm_y = sum_lanes(norm_y, lanes);

        // Rounding can leave parallel vectors just past 1, which acos() turns into NaN.
        if (lane == 0) output[b] = fmin(fmax(dot / (sqrt(norm_x) * sqrt(norm_y)), -1.0), 1.0);
    }

    void cosine_similarity_dispatcher(const double* x_input, const double* y_input, double* output, const int dims,
                                      const int batch_count) {
        run_distance_kernel(cosine_similarity_kernel, x_input, y_input, output, dims, batch_count);
    }
} // namespace probforge::cuda::utils
