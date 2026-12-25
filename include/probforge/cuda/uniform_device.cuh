// include/probforge/cuda/uniform_device.cuh
// Device-side uniform helper shared by the MGF and CGF kernels. It mirrors src/math/special.cpp.
#pragma once

#include <cmath>
#include <cuda_runtime.h>

namespace probforge::cuda::uniform {
    // K(t) = t (a+b)/2 + log(sinh(h)/h) with h = t (b-a)/2, which neither overflows nor cancels.
    __device__ inline double cgf(const double t, const double a, const double b) {
        const double g = fabs(0.5 * t * (b - a));
        const double drift = t * (0.5 * a + 0.5 * b);
        if (g < 0.2) {
            const double s = g * g;
            return drift +
                   s * (1.0 / 6.0 - s * (1.0 / 180.0 -
                                         s * (1.0 / 2835.0 - s * (1.0 / 37800.0 -
                                                                  s * (1.0 / 467775.0 - s * (691.0 / 3831077250.0))))));
        }
        return drift + g + log(-expm1(-2.0 * g)) - log(2.0 * g);
    }
} // namespace probforge::cuda::uniform
