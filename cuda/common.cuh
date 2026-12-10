// Shared helpers for the Ideogram 4.6 kernels. Copyright 2026 Go Wombat. Apache-2.0.
// The mma/ldmatrix helpers follow go-wombat/d1-serve-fast rust/text.cu.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

using B = __nv_bfloat16;
using B2 = __nv_bfloat162;
using F8 = __nv_fp8_e4m3;

#define IG_TRY(call) do { int status_ = int(call); if (status_) return status_; } while (0)

__device__ __forceinline__ float to_f(B x) { return __bfloat162float(x); }
__device__ __forceinline__ B to_b(float x) { return __float2bfloat16(x); }
// Round through BF16, the way a PyTorch BF16 op stores its result.
__device__ __forceinline__ float rb(float x) { return __bfloat162float(__float2bfloat16(x)); }

template <bool Max>
__device__ __forceinline__ float warp_reduce(float x) {
#pragma unroll
    for (int i = 16; i; i >>= 1) {
        float y = __shfl_xor_sync(0xffffffff, x, i);
        x = Max ? fmaxf(x, y) : x + y;
    }
    return x;
}

// Reduce over the whole block (blockDim.x a multiple of 32, at most 1024). Every thread gets the result.
template <bool Max>
__device__ __forceinline__ float block_reduce(float x) {
    __shared__ float partial[32];
    __shared__ float result;
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    x = warp_reduce<Max>(x);
    __syncthreads();
    if (!lane) partial[warp] = x;
    __syncthreads();
    if (!warp) {
        float y = lane < warps ? partial[lane] : (Max ? -INFINITY : 0.f);
        y = warp_reduce<Max>(y);
        if (!lane) result = y;
    }
    __syncthreads();
    return result;
}

// One m16n8k16 BF16 tensor-core product with FP32 sums.
__device__ __forceinline__ void mma16816(float *c, const unsigned *a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ unsigned bf16x2(float lo, float hi) {
    B2 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<unsigned *>(&v);
}

__device__ __forceinline__ void ldsm4(unsigned *r, const void *p) {
    unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

__device__ __forceinline__ void ldsm4t(unsigned *r, const void *p) {
    unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}

// Asynchronous 16-byte global -> shared copy, zero-filled when invalid.
__device__ __forceinline__ void copy16(void *dst, const void *src, bool valid) {
    unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(a), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void copy_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void copy_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

// Two FP32 values to a packed pair of E4M3 bytes (low byte = lo), saturating. One instruction from SM89 on; the
// FP8 paths run on SM120 only, so older targets just need it to compile.
__device__ __forceinline__ unsigned short e4m3x2(float lo, float hi) {
#if __CUDA_ARCH__ >= 890
    unsigned short bits;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(bits) : "f"(hi), "f"(lo));
    return bits;
#else
    return __nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
#endif
}
