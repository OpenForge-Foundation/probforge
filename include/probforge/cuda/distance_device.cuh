// include/probforge/cuda/distance_device.cuh
// Shared by the Euclidean, Manhattan and cosine kernels.
#pragma once

#include <cuda_runtime.h>
#include <memory>
#include <mutex>
#include "probforge/cuda/executor.cuh"

namespace probforge::cuda::utils {
    constexpr int WARP = 32;

    // Combine the parts held by the threads that share a pair. Every one of them gets the result.
    __device__ inline double sum_lanes(double value, const int lanes) {
        for (int step = lanes / 2; step > 0; step /= 2) value += __shfl_xor_sync(0xffffffff, value, step);
        return value;
    }

    __device__ inline double max_lanes(double value, const int lanes) {
        for (int step = lanes / 2; step > 0; step /= 2) {
            value = fmax(value, __shfl_xor_sync(0xffffffff, value, step));
        }
        return value;
    }

    __device__ inline bool all_lanes(const bool value, const int lanes) {
        return lanes == 1 ? value : __all_sync(0xffffffff, value);
    }

    // Kept between calls, because allocating and freeing took longer than the math.
    struct DistanceBuffers {
        std::mutex mutex;
        std::unique_ptr<CudaBuffer<double>> x, y, output;
    };

    // Not static, so the three distance functions share one set of buffers.
    inline DistanceBuffers& distance_buffers() {
        static DistanceBuffers buffers;
        return buffers;
    }

    inline double* grow(std::unique_ptr<CudaBuffer<double>>& buffer, const size_t n) {
        if (!buffer || buffer->count < n) {
            buffer.reset(); // free the old one first, so both never need to fit at once
            buffer = std::make_unique<CudaBuffer<double>>(n);
        }
        return buffer->d_ptr;
    }

    // Runs a kernel over batch_count pairs of dims-long rows. The caller checks for CUDA errors.
    template<typename KernelFunc>
    void run_distance_kernel(KernelFunc kernel, const double* x, const double* y, double* output, const int dims,
                             const int batch_count) {
        if (batch_count <= 0) return;

        const size_t inputs = static_cast<size_t>(batch_count) * dims;
        DistanceBuffers& buffers = distance_buffers();
        std::lock_guard<std::mutex> lock(buffers.mutex);
        double* d_x = grow(buffers.x, inputs);
        double* d_y = grow(buffers.y, inputs);
        double* d_output = grow(buffers.output, batch_count);

        cudaMemcpy(d_x, x, inputs * sizeof(double), cudaMemcpyHostToDevice);
        cudaMemcpy(d_y, y, inputs * sizeof(double), cudaMemcpyHostToDevice);

        // A whole warp shares each long pair. Short ones have too little to split.
        const int lanes = dims < WARP ? 1 : WARP;
        constexpr int threads = 256;
        const int pairs_per_block = threads / lanes;
        const int blocks = (batch_count + pairs_per_block - 1) / pairs_per_block;
        kernel<<<blocks, threads>>>(d_x, d_y, d_output, dims, batch_count, lanes);

        // Waits for the kernel to finish.
        cudaMemcpy(output, d_output, batch_count * sizeof(double), cudaMemcpyDeviceToHost);
    }
} // namespace probforge::cuda::utils
