#pragma once
#include "native_export.h"
// Shared per-index kernels: CUDA launches a grid, the CPU runs the same
// floating-point operations over a batch of indices.
#ifdef M2G_CPU
#include <algorithm>
#include <cmath>
#include <limits>
#ifdef _OPENMP
#include <omp.h>
#endif
using std::isfinite;
using std::min;
using std::max;
#define M2G_DEVICE
#define M2G_KERNEL
#define M2G_INDEX_ARG(i) int i,
#define M2G_INDEX(i,n) if(i >= (n)) return
#define CUDART_INF (std::numeric_limits<double>::infinity())
#ifdef _WIN32
// MSVC's parallel STL uses the Windows thread pool. Limit the number of lanes
// to the requested CPU budget; all calculations still use the shared kernels.
#include <atomic>
#include <cstdint>
#include <execution>
#include <numeric>
#include <vector>

static std::atomic<int> m2g_thread_count{1};

template<class Function>
inline void m2g_windows_rows(int n, int threshold, int grain, Function f) {
    const int workers = std::min(m2g_thread_count.load(), n);
    if (n < threshold || workers < 2) {
        for (int i = 0; i < n; ++i) f(i);
        return;
    }
    std::vector<int> lanes(workers);
    std::iota(lanes.begin(), lanes.end(), 0);
    std::for_each(std::execution::par, lanes.begin(), lanes.end(), [&](int lane) {
        const int64_t stride = int64_t(workers) * grain;
        for (int64_t lo = int64_t(lane) * grain; lo < n; lo += stride) {
            const int end = static_cast<int>(std::min<int64_t>(lo + grain, n));
            for (int i = static_cast<int>(lo); i < end; ++i) f(i);
        }
    });
}

template<class Function>
inline void m2g_cpu_rows(int n, Function f) {
    m2g_windows_rows(n, 256, 64, f);
}
template<class Function>
inline void m2g_cpu_query_rows(int n, Function f) {
    m2g_windows_rows(n, 128, 16, f);
}
M2G_API void m2g_set_threads(int n) {
    m2g_thread_count.store(std::max(1, n));
}
#else
template<class Function>
inline void m2g_cpu_rows(int n, Function f) {
    #pragma omp parallel for schedule(static) if(n >= 256)
    for (int i=0; i<n; ++i) f(i);
}
template<class Function>
inline void m2g_cpu_query_rows(int n, Function f) {
    #pragma omp parallel for schedule(dynamic,16) if(n >= 128)
    for (int i=0; i<n; ++i) f(i);
}
M2G_API void m2g_set_threads(int n) {
#ifdef _OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads(n > 0 ? n : 1);
#else
    (void)n;
#endif
}
#endif
#else
#include <cuda_runtime.h>
#include <math_constants.h>
#define M2G_DEVICE __device__
#define M2G_KERNEL __global__
#define M2G_INDEX_ARG(i)
#define M2G_INDEX(i,n) int i=blockIdx.x*blockDim.x+threadIdx.x; if(i >= (n)) return
#endif
