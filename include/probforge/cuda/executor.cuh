// include/probforge/cuda/executor.cuh
#ifndef PROBFORGE_EXECUTOR_CUH
#define PROBFORGE_EXECUTOR_CUH

#include <algorithm>
#include <cstring> // For std::memcpy
#include <cuda_runtime.h>
#include <memory> // For std::unique_ptr
#include <mutex>
#include <stdexcept>
#include <string>

namespace probforge::cuda {
    struct StreamingThresholds {
        static constexpr int SIMPLE_MATH = 1000000; // exp, log, sqrt, etc.
        static constexpr int COMPLEX_MATH = 500000; // trigonometric, special functions
        static constexpr int VERY_COMPLEX = 100000; // iterative algorithms, numerical integration
        static constexpr int MEMORY_BOUND = 800000; // operations limited by memory bandwidth
    };

    template<typename T>
    struct CudaBuffer {
        T* d_ptr = nullptr;
        size_t count = 0;

        // Constructor
        explicit CudaBuffer(const size_t n) : count(n) {
            const cudaError_t err = cudaMalloc(&d_ptr, n * sizeof(T));
            if (err != cudaSuccess) {
                throw std::runtime_error("Failed to allocate GPU memory: " + std::string(cudaGetErrorString(err)));
            }
        }

        // Destructor
        ~CudaBuffer() {
            if (d_ptr) cudaFree(d_ptr);
        }

        // Disable copy semantics
        CudaBuffer(const CudaBuffer&) = delete;
        CudaBuffer& operator=(const CudaBuffer&) = delete;
    };

    // Page-locked host memory, so cudaMemcpyAsync DMAs directly instead of
    // staging through pageable memory first.
    template<typename T>
    struct PinnedBuffer {
        T* h_ptr = nullptr;
        size_t count = 0;

        // Constructor
        explicit PinnedBuffer(const size_t n) : count(n) {
            const cudaError_t err = cudaHostAlloc(&h_ptr, n * sizeof(T), cudaHostAllocDefault);
            if (err != cudaSuccess) {
                throw std::runtime_error("Failed to allocate pinned host memory: " +
                                         std::string(cudaGetErrorString(err)));
            }
        }

        // Destructor
        ~PinnedBuffer() {
            if (h_ptr) cudaFreeHost(h_ptr);
        }

        // Disable copy semantics
        PinnedBuffer(const PinnedBuffer&) = delete;
        PinnedBuffer& operator=(const PinnedBuffer&) = delete;
    };

    template<typename T, typename U>
    struct DeviceContext {
        CudaBuffer<T> dev_in;
        CudaBuffer<U> dev_out;
        PinnedBuffer<T> host_in;
        PinnedBuffer<U> host_out;
        size_t capacity;

        DeviceContext(const size_t n) : dev_in(n), dev_out(n), host_in(n), host_out(n), capacity(n) {}
    };

    // Pairs the lazily-grown buffer pool with the lock that makes
    // "find-or-grow, then use" one atomic step instead of two.
    template<typename T, typename U>
    struct ContextSlot {
        std::mutex mutex;
        std::unique_ptr<DeviceContext<T, U>> instance;
    };

    template<typename InputT, typename OutputT, typename KernelFunc, typename... Args>
    static void execute_simple(KernelFunc kernel, const InputT* input, OutputT* output, CudaBuffer<InputT>& dev_in,
                               CudaBuffer<OutputT>& dev_out, // Device buffers for input and output
                               PinnedBuffer<InputT>& host_in, PinnedBuffer<OutputT>& host_out, // Pinned staging buffers
                               const int n, Args... args) {
#ifdef __CUDACC__
        if (dev_in.count < n || dev_out.count < n) {
            throw std::runtime_error("GPU Buffer too small for request size n");
        }

        // Use a static stream to avoid the overhead of creating/destroying one
        static cudaStream_t simple_stream;
        static bool stream_init = false;
        if (!stream_init) {
            cudaStreamCreate(&simple_stream);
            stream_init = true;
        }

        const size_t inputSize = n * sizeof(InputT);
        const size_t outputSize = n * sizeof(OutputT);

        // Stage into pinned memory first so the async copy below is a real DMA.
        std::memcpy(host_in.h_ptr, input, inputSize);

        // Move data to GPU
        cudaMemcpyAsync(dev_in.d_ptr, host_in.h_ptr, inputSize, cudaMemcpyHostToDevice, simple_stream);

        // Computation
        static int threads = 0;
        if (threads == 0) {
            int minGridSize;
            if (cudaOccupancyMaxPotentialBlockSize(&minGridSize, &threads, kernel) != cudaSuccess) {
                // cudaOccupancyMaxPotentialBlockSize writes computed threads to the passed reference
                threads = 256;
            }
        }
        int blocks = (n + threads - 1) / threads;
        kernel<<<blocks, threads, 0, simple_stream>>>(dev_in.d_ptr, dev_out.d_ptr, n, args..., 0); // Pass offset as 0

        // Retrieve data from GPU
        cudaMemcpyAsync(host_out.h_ptr, dev_out.d_ptr, outputSize, cudaMemcpyDeviceToHost, simple_stream);

        cudaStreamSynchronize(simple_stream);

        std::memcpy(output, host_out.h_ptr, outputSize);
#endif
    }

    template<typename InputT, typename OutputT, typename KernelFunc, typename... Args>
    static void execute_streaming(KernelFunc kernel, const InputT* input, OutputT* output, CudaBuffer<InputT>& dev_in,
                                  CudaBuffer<OutputT>& dev_out, PinnedBuffer<InputT>& host_in,
                                  PinnedBuffer<OutputT>& host_out, const int n, Args... args) {
#ifdef __CUDACC__
        static constexpr int STREAM_COUNT = 4;

        // Static streams
        static cudaStream_t streams[STREAM_COUNT];
        static bool streams_initialized = false;
        if (!streams_initialized) {
            for (cudaStream_t& stream: streams) cudaStreamCreate(&stream);
            streams_initialized = true;
        }

        const int chunkSize = (n + STREAM_COUNT - 1) / STREAM_COUNT;

        static int threads = 0;
        if (threads == 0) {
            int minGridSize;
            if (cudaOccupancyMaxPotentialBlockSize(&minGridSize, &threads, kernel) != cudaSuccess) {
                threads = 256;
            }
        }

        for (int i = 0; i < STREAM_COUNT; i++) {
            const int offset = i * chunkSize;
            const int currentChunkSize = std::min(chunkSize, n - offset);
            if (currentChunkSize <= 0) break;

            const int blocks = (currentChunkSize + threads - 1) / threads;

            // Stage this chunk into pinned memory before handing it to the async copy
            std::memcpy(host_in.h_ptr + offset, input + offset, currentChunkSize * sizeof(InputT));

            cudaMemcpyAsync(dev_in.d_ptr + offset, host_in.h_ptr + offset, currentChunkSize * sizeof(InputT),
                            cudaMemcpyHostToDevice, streams[i]);

            kernel<<<blocks, threads, 0, streams[i]>>>(dev_in.d_ptr + offset, dev_out.d_ptr + offset, currentChunkSize,
                                                       args..., offset);

            cudaMemcpyAsync(host_out.h_ptr + offset, dev_out.d_ptr + offset, currentChunkSize * sizeof(OutputT),
                            cudaMemcpyDeviceToHost, streams[i]);
        }

        for (cudaStream_t& stream: streams) {
            cudaStreamSynchronize(stream);
        }

        // Only safe to read each chunk's pinned output once its stream has been
        // synchronized above.
        for (int i = 0; i < STREAM_COUNT; i++) {
            const int offset = i * chunkSize;
            const int currentChunkSize = std::min(chunkSize, n - offset);
            if (currentChunkSize <= 0) break;
            std::memcpy(output + offset, host_out.h_ptr + offset, currentChunkSize * sizeof(OutputT));
        }
#endif
    }

    template<typename InputT, typename OutputT, typename KernelFunc, typename... Args>
    static void execute_cuda_kernel(KernelFunc kernel, const InputT* input, OutputT* output, const int n,
                                    const int streaming_threshold,
                                    Args... args) // Additional kernel arguments (mu, sigma, lambda, stepSize, etc.)
    {
        if (n <= 0) return;

        // A sticky error means a previous kernel left the device in an error state.
        // Recovering it would mean cudaDeviceReset(), which destroys every buffer and
        // stream this process has allocated, not just this call's -- so surface it
        // instead of trying to recover automatically.
        if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
            throw std::runtime_error("CUDA has a sticky error from a previous call: " +
                                     std::string(cudaGetErrorString(err)));
        }

        // static: one slot per <InputT,OutputT> per .cu file. This function must stay
        // static -- an external-linkage instantiation here would let two .cu files with
        // identical kernel-arg shapes (e.g. normal_pdf.cu and normal_cdf.cu) get ODR-merged
        // by the linker into one shared buffer pool and mutex.
        static ContextSlot<InputT, OutputT> slot;
        // Held for the whole call, not just the grow step: two threads sharing the same
        // host/device buffers would corrupt each other's data even if only the pointer
        // swap were protected.
        std::lock_guard<std::mutex> lock(slot.mutex);

        if (!slot.instance || slot.instance->capacity < static_cast<size_t>(n)) {
            slot.instance = std::make_unique<DeviceContext<InputT, OutputT>>(static_cast<size_t>(n));
        }
        DeviceContext<InputT, OutputT>& ctx = *slot.instance;

        if (n < streaming_threshold) {
            execute_simple(kernel, input, output, ctx.dev_in, ctx.dev_out, ctx.host_in, ctx.host_out, n, args...);
        } else {
            execute_streaming(kernel, input, output, ctx.dev_in, ctx.dev_out, ctx.host_in, ctx.host_out, n, args...);
        }
    }
} // namespace probforge::cuda

#endif // PROBFORGE_CUDA_EXECUTOR_CUH
