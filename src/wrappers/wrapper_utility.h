#ifndef PROBFORGE_WRAPPER_UTILITY_H
#define PROBFORGE_WRAPPER_UTILITY_H

#include <cstddef> // size_t
#include <limits>
#include <pybind11/numpy.h>
#include <stdexcept> // std::runtime_error
#include <string>
#include <utility> // std::forward
#include <vector>

#ifdef PROBFORGE_ENABLE_CUDA
#include "probforge/cuda/executor.cuh"
#endif

namespace py = pybind11;

namespace probforge::wrapper {
    // The batch loops index raw memory, so a strided, reversed or Fortran-ordered
    // array has to be copied into C order first. One already in order is not copied.
    template<typename T>
    using ContiguousArray = py::array_t<T, py::array::c_style | py::array::forcecast>;

    template<typename T>
    ContiguousArray<T> as_contiguous(const py::array_t<T>& input, const py::ssize_t dims) {
        if (input.ndim() != dims) {
            throw py::value_error("Input array must be " + std::to_string(dims) + "-dimensional");
        }
        auto contiguous = ContiguousArray<T>::ensure(input);
        if (!contiguous) throw py::error_already_set();
        return contiguous;
    }

    // Runs a CPU batch function over a 1-D numpy array: validates the input,
    // allocates a same-length output, and releases the GIL for the loop.
    template<typename InputT, typename OutputT, typename BatchFn, typename... Args>
    py::array_t<OutputT> run_cpu_wrapper(BatchFn fn, const py::array_t<InputT>& input, Args&&... args) {
        const auto contiguous = as_contiguous(input, 1);
        const auto buf = contiguous.request();

        auto result = py::array_t<OutputT>(buf.size);
        const auto result_buf = result.request();

        const auto* in_ptr = static_cast<const InputT*>(buf.ptr);
        auto* out_ptr = static_cast<OutputT*>(result_buf.ptr);

        const auto n = static_cast<size_t>(buf.shape[0]);

        py::gil_scoped_release release;
        fn(in_ptr, out_ptr, n, std::forward<Args>(args)...);
        return result;
    }

#ifdef PROBFORGE_ENABLE_CUDA
    // The kernels index with int, and a launch rounds the thread count up to a whole
    // block, so a size near INT_MAX would wrap to a negative index on the device.
    inline int cuda_size(const py::ssize_t n) {
        constexpr py::ssize_t LARGEST_BLOCK = 1024;
        if (n > std::numeric_limits<int>::max() - LARGEST_BLOCK) {
            throw py::value_error("Input is too large for the CUDA path; split it into smaller batches");
        }
        return static_cast<int>(n);
    }

    // Copies, launches and synchronization report failure only through this status.
    // Unchecked, a failed call would hand back uninitialized memory as its result.
    inline void check_cuda_status() {
        if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
            throw std::runtime_error(std::string("CUDA call failed: ") + cudaGetErrorString(err));
        }
    }

    // Runs a CUDA dispatcher over a 1-D numpy array. Requesting the buffer and
    // allocating the result create and touch Python objects, so they happen with
    // the GIL held; only the device work runs without it.
    template<typename InputT, typename OutputT, typename CudaFn, typename... Args>
    py::array_t<OutputT> run_cuda_wrapper(CudaFn fn, const pybind11::array_t<InputT>& input, Args&&... args) {
        const auto contiguous = as_contiguous(input, 1);
        const auto buf = contiguous.request();
        const int n = cuda_size(buf.size);

        auto result = py::array_t<OutputT>(buf.size);
        const auto result_buf = result.request();

        const auto* in_ptr = static_cast<const InputT*>(buf.ptr);
        auto* out_ptr = static_cast<OutputT*>(result_buf.ptr);

        {
            py::gil_scoped_release release;
            fn(in_ptr, out_ptr, n, std::forward<Args>(args)...);
            check_cuda_status();
        }

        return result;
    }

    // Runs a CUDA distance dispatcher over the rows of two (batch_count, dims) arrays.
    template<typename Dispatcher>
    py::array_t<double> run_cuda_distance_wrapper(Dispatcher dispatcher, const py::array_t<double>& x,
                                                  const py::array_t<double>& y) {
        const auto rows_x = as_contiguous(x, 2);
        const auto rows_y = as_contiguous(y, 2);
        const auto buf1 = rows_x.request();
        const auto buf2 = rows_y.request();

        if (buf1.shape != buf2.shape) {
            throw py::value_error("Input arrays must have the same shape");
        }

        const int batch_count = cuda_size(buf1.shape[0]);
        cuda_size(buf1.size); // the row offsets below run up to the element count
        const auto dims = static_cast<int>(buf1.shape[1]);

        // Prepare host output and strides vector
        py::array_t<double> result(batch_count);
        std::vector<int> strides(static_cast<size_t>(batch_count) + 1);

        for (int i = 0; i <= batch_count; ++i) {
            strides[i] = i * dims;
        }

        const auto* x_ptr = static_cast<const double*>(buf1.ptr);
        const auto* y_ptr = static_cast<const double*>(buf2.ptr);
        auto* out_ptr = static_cast<double*>(result.request().ptr);

        {
            py::gil_scoped_release release;
            dispatcher(x_ptr, y_ptr, out_ptr, strides.data(), batch_count);
            check_cuda_status();
        }

        return result;
    }
#endif
} // namespace probforge::wrapper

#endif // PROBFORGE_WRAPPER_UTILITY_H
