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
#else
#include <cuda_runtime.h>
#include <math_constants.h>
#define M2G_DEVICE __device__
#define M2G_KERNEL __global__
#define M2G_INDEX_ARG(i)
#define M2G_INDEX(i,n) int i=blockIdx.x*blockDim.x+threadIdx.x; if(i >= (n)) return
#endif
