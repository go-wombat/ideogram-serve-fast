// DiT attention on 8-bit tensor cores (SM120, with the FP8 transformer). Copyright 2026 Go Wombat. Apache-2.0.
//
// QK^T runs in INT8 (exact INT32 sums) with one scale per token and head; P.V runs in E4M3 on the block-scaled
// MXFP8 instruction, with V scaled by a power of two per channel and 32 keys (applied by the instruction). Both
// run at four times the rate of BF16 mma on GeForce Blackwell. The QK RMSNorm and RoPE are fused into the Q/K
// quantization. Layout and softmax follow the BF16 kernel in attention.cu: a block owns 64 queries of one head,
// each warp 16 of them, over tiles of 64 keys.
#include "common.cuh"

namespace {
constexpr int D = 256, T = 64;

__device__ __forceinline__ void mma_s8(int *c, const unsigned *a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// E4M3 x E4M3 -> FP32 with UE8M0 scales, one per row of A (row g from lane 4g, row g + 8 from lane 4g + 1) and one
// per column of B (column n from lane 4n), byte Byte of the scale register.
template <int Byte>
__device__ __forceinline__ void mma_mx8(float *c, const unsigned *a, unsigned b0, unsigned b1, unsigned sa, unsigned sb) {
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "h"((unsigned short)0),
                   "h"((unsigned short)0), "r"(sb), "h"((unsigned short)Byte), "h"((unsigned short)0));
}

__device__ __forceinline__ unsigned e4m3x4(float a, float b, float c, float d) {
    return unsigned(e4m3x2(a, b)) | unsigned(e4m3x2(c, d)) << 16;
}

// Key stored at position c of a 32-key block of V^T, so that P packs straight from the score registers: column
// 4t + i (i < 4) of the m16n8k32 8-bit A fragment is score element (8-key block i / 2, column 2t + i % 2).
__device__ __forceinline__ int perm32(int c) {
    int half = c / 16, t = (c % 16) / 4, i = c % 4;
    return 16 * half + (i < 2 ? 2 * t + i : 8 + 2 * t + i - 2);
}

struct QK {
    int8_t *q, *k; // [head][npad][256]
    float *sq, *sk; // [head][npad]
    size_t bytes;
};
struct V {
    uint8_t *vt; // E4M3 [head][256][npad], keys permuted within 32-key blocks
    uint8_t *sf; // UE8M0 [head][npad / 32][256], channel c at (c % 8) * 32 + c / 8
    size_t bytes;
};

size_t align(size_t b) { return (b + 255) / 256 * 256; }
QK qk_at(void *base, size_t npad, int heads) {
    char *p = static_cast<char *>(base);
    size_t q = align(heads * npad * D), sc = align(heads * npad * 4);
    return {reinterpret_cast<int8_t *>(p), reinterpret_cast<int8_t *>(p + q), reinterpret_cast<float *>(p + 2 * q),
            reinterpret_cast<float *>(p + 2 * q + sc), 2 * q + 2 * sc};
}
V v_at(void *base, size_t npad, int heads) {
    char *p = static_cast<char *>(base);
    size_t vt = align(heads * npad * D);
    return {reinterpret_cast<uint8_t *>(p), reinterpret_cast<uint8_t *>(p + vt), vt + align(heads * npad / 32 * D)};
}

// Per-head RMSNorm and rotate-half RoPE of q and k exactly as qk_norm_rope in ops.cu (values rounded to BF16),
// then INT8 with one scale per (token, head). One warp per (token, q|k head); rows n..npad get zeros.
__global__ void qk_quant(const B *qkv, int heads, const B *gq, const B *gk, const float *cs, float eps, int n,
                         int npad, int r0, int r1, QK s) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    int r = r0 + warp / (2 * heads), head = warp % (2 * heads);
    if (r >= r1) return;
    bool is_q = head < heads;
    int h = is_q ? head : head - heads;
    constexpr int half = D / 2;
    int8_t *dst = (is_q ? s.q : s.k) + (size_t(h) * npad + r) * D;
    float *scale = (is_q ? s.sq : s.sk) + size_t(h) * npad + r;
    if (r >= n) {
        reinterpret_cast<unsigned *>(dst)[lane] = 0;
        reinterpret_cast<unsigned *>(dst + half)[lane] = 0;
        if (!lane) *scale = 0.f;
        return;
    }
    const B *x = qkv + size_t(r - r0) * 3 * heads * D + head * D;
    const B *g = is_q ? gq : gk;
    float a[4], b[4], ss = 0.f;
    {
        uint2 ra = *reinterpret_cast<const uint2 *>(x + lane * 4), rbv = *reinterpret_cast<const uint2 *>(x + half + lane * 4);
        const B *pa = reinterpret_cast<const B *>(&ra), *pb = reinterpret_cast<const B *>(&rbv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            a[i] = to_f(pa[i]);
            b[i] = to_f(pb[i]);
            ss += a[i] * a[i] + b[i] * b[i];
        }
    }
    float inv = rsqrtf(warp_reduce<false>(ss) / D + eps);
    const float *c = cs + size_t(r) * D, *sn = c + half;
    float y[8], amax = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int j = lane * 4 + i;
        float u = rb(rb(a[i] * inv) * to_f(g[j])), w = rb(rb(b[i] * inv) * to_f(g[half + j]));
        y[i] = rb(rb(u * c[j]) + rb(-w * sn[j]));
        y[4 + i] = rb(rb(w * c[j]) + rb(u * sn[j]));
        amax = fmaxf(amax, fmaxf(fabsf(y[i]), fabsf(y[4 + i])));
    }
    amax = warp_reduce<true>(amax);
    float to_int = amax > 0.f ? 127.f / amax : 0.f;
    unsigned lo = 0, hi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        lo |= unsigned(__float2int_rn(y[i] * to_int) & 0xff) << (8 * i);
        hi |= unsigned(__float2int_rn(y[4 + i] * to_int) & 0xff) << (8 * i);
    }
    reinterpret_cast<unsigned *>(dst)[lane] = lo;
    reinterpret_cast<unsigned *>(dst + half)[lane] = hi;
    if (!lane) *scale = amax / 127.f;
}

// V^T in E4M3 with a power-of-two scale per (channel, 32 keys). One block per (32 keys, head), a thread per channel.
__global__ void v_quant(const B *qkv, int heads, int n, int npad, int r0, V s) {
    int blk = r0 / 32 + blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    size_t stride = 3 * size_t(heads) * D;
    const B *src = qkv + 2 * heads * D + h * D + d;
    float x[32], amax = 0.f;
#pragma unroll
    for (int c = 0; c < 32; ++c) {
        int key = blk * 32 + perm32(c);
        x[c] = key < n ? to_f(src[size_t(key - r0) * stride]) : 0.f;
        amax = fmaxf(amax, fabsf(x[c]));
    }
    // The smallest e with amax / 2^e <= 448.
    int e = amax > 0.f ? int(ceilf(log2f(amax / 448.f))) : 0;
    e = min(100, max(-100, e));
    if (amax * __int_as_float((127 - e) << 23) > 448.f) ++e;
    float down = __int_as_float((127 - e) << 23);
    unsigned w[8];
#pragma unroll
    for (int c = 0; c < 32; c += 4) w[c / 4] = e4m3x4(x[c] * down, x[c + 1] * down, x[c + 2] * down, x[c + 3] * down);
    uint4 *dst = reinterpret_cast<uint4 *>(s.vt + (size_t(h) * D + d) * npad + blk * 32);
    dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
    dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
    s.sf[(size_t(h) * (npad / 32) + blk) * D + (d % 8) * 32 + d / 8] = uint8_t(127 + e);
}

// The running row maximum moves only when a tile exceeds it by more than 2^Tau, so the output is rarely rescaled;
// P = 2^(score - max) <= 2^Tau is scaled by 2^(8 - Tau) into E4M3 and the A scale takes that back out.
constexpr int Tau = 4;

__global__ void __launch_bounds__(128, 2) attn8(QK qk, V v, B *out, int n, int npad, int heads, int q0) {
    __shared__ __align__(128) uint8_t ks[T * D];  // row = key, 16-byte chunk c at c ^ (row & 7)
    __shared__ __align__(128) uint8_t vts[D * T]; // row = channel, 16-byte chunk c at c ^ ((row >> 1) & 3)
    __shared__ __align__(16) uint8_t sfs[T / 32][D];
    __shared__ __align__(16) float sks[T];
    const int h = blockIdx.y, warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const int base = q0 + blockIdx.x * 64, width = heads * D;
    const int row[2] = {base + warp * 16 + g, base + warp * 16 + g + 8};
    const int8_t *qh = qk.q + size_t(h) * npad * D, *kh = qk.k + size_t(h) * npad * D;
    const uint8_t *vh = v.vt + size_t(h) * D * npad, *sfh = v.sf + size_t(h) * (npad / 32) * D;
    unsigned q[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int8_t *r = qh + size_t(row[i]) * D + 32 * j + 4 * t;
            q[j][i] = *reinterpret_cast<const unsigned *>(r);
            q[j][i + 2] = *reinterpret_cast<const unsigned *>(r + 16);
        }
    const float l2e = 0.0625f * 1.4426950408889634f; // 1/sqrt(256), and exp -> exp2
    const float qs[2] = {qk.sq[size_t(h) * npad + row[0]] * l2e, qk.sq[size_t(h) * npad + row[1]] * l2e};
    float o[D / 8][4] = {}, peak[2] = {-INFINITY, -INFINITY}, sum[2] = {0.f, 0.f};
    auto load_k = [&](int key0) {
#pragma unroll
        for (int i = threadIdx.x; i < T * 16; i += 128) {
            int r = i / 16, c = i % 16;
            copy16(ks + r * D + ((c ^ (r & 7)) * 16), kh + size_t(key0 + r) * D + c * 16, true);
        }
        if (threadIdx.x < T / 4) copy16(sks + threadIdx.x * 4, qk.sk + size_t(h) * npad + key0 + threadIdx.x * 4, true);
        copy_commit();
    };
    auto load_v = [&](int key0) {
        constexpr int CH = T / 16;
#pragma unroll
        for (int i = threadIdx.x; i < D * CH; i += 128) {
            int r = i / CH, c = i % CH;
            copy16(vts + r * T + ((c ^ ((r >> 1) & (CH - 1))) * 16), vh + size_t(r) * npad + key0 + c * 16, true);
        }
        if (threadIdx.x < T / 32 * D / 16)
            copy16(&sfs[0][0] + threadIdx.x * 16, sfh + size_t(key0 / 32) * D + threadIdx.x * 16, true);
        copy_commit();
    };
    load_k(0);
    for (int key0 = 0; key0 < n; key0 += T) {
        __syncthreads(); // the previous V tile is consumed
        load_v(key0);
        copy_wait<1>();  // K tile landed
        __syncthreads();
        int s[T / 8][4] = {};
#pragma unroll
        for (int b = 0; b < T / 8; ++b)
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                unsigned kf[4];
                int r = 8 * b + lane % 8, c = 2 * j + lane / 8;
                ldsm4(kf, ks + r * D + ((c ^ (r & 7)) * 16));
                mma_s8(s[b], q[j], kf[0], kf[1]);
                mma_s8(s[b], q[j + 1], kf[2], kf[3]);
            }
        // Scores times the key scale (the query scale is applied in the exponent). INT32 -> FP32 through the
        // magic-number trick, exact since |s| <= 127 * 127 * 256 < 2^22.
        float x[T / 8][4], top[2] = {-INFINITY, -INFINITY};
        const bool edge = key0 + T > n;
#pragma unroll
        for (int b = 0; b < T / 8; ++b) {
            float2 k2 = *reinterpret_cast<const float2 *>(sks + 8 * b + 2 * t);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float y = (__int_as_float(s[b][e] + 0x4B400000) - 12582912.f) * (e & 1 ? k2.y : k2.x);
                if (edge && key0 + 8 * b + 2 * t + (e & 1) >= n) y = -INFINITY;
                x[b][e] = y;
                top[e / 2] = fmaxf(top[e / 2], y);
            }
        }
        __syncthreads(); // K tile consumed
        if (key0 + T < n) load_k(key0 + T);
        else copy_commit();
        bool grow[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffff, top[r], 1));
            top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffff, top[r], 2));
            top[r] *= qs[r];
            grow[r] = top[r] > peak[r] + float(Tau);
        }
        if (__any_sync(0xffffffff, grow[0] || grow[1])) {
            float factor[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                float next = grow[r] ? top[r] : peak[r];
                factor[r] = exp2f(peak[r] - next); // 0 while nothing was visible
                peak[r] = next;
                sum[r] *= factor[r];
            }
#pragma unroll
            for (int d = 0; d < D / 8; ++d) {
                o[d][0] *= factor[0]; o[d][1] *= factor[0];
                o[d][2] *= factor[1]; o[d][3] *= factor[1];
            }
        }
        constexpr unsigned sa = (127u - (8u - Tau)) * 0x01010101u;
        const float shift[2] = {(peak[0] == -INFINITY ? 0.f : -peak[0]) + float(8 - Tau),
                                (peak[1] == -INFINITY ? 0.f : -peak[1]) + float(8 - Tau)};
        float part[2] = {0.f, 0.f};
#pragma unroll
        for (int b = 0; b < T / 8; ++b)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                x[b][e] = exp2f(fmaf(x[b][e], qs[e / 2], shift[e / 2]));
                part[e / 2] += x[b][e];
            }
        sum[0] += part[0] * (1.f / (1 << (8 - Tau)));
        sum[1] += part[1] * (1.f / (1 << (8 - Tau)));
        unsigned p[T / 32][4];
#pragma unroll
        for (int kb = 0; kb < T / 32; ++kb) {
            const int b0 = 4 * kb;
            p[kb][0] = e4m3x4(x[b0][0], x[b0][1], x[b0 + 1][0], x[b0 + 1][1]);
            p[kb][1] = e4m3x4(x[b0][2], x[b0][3], x[b0 + 1][2], x[b0 + 1][3]);
            p[kb][2] = e4m3x4(x[b0 + 2][0], x[b0 + 2][1], x[b0 + 3][0], x[b0 + 3][1]);
            p[kb][3] = e4m3x4(x[b0 + 2][2], x[b0 + 2][3], x[b0 + 3][2], x[b0 + 3][3]);
        }
        copy_wait<1>(); // V tile landed
        __syncthreads();
        constexpr int CH = T / 16;
#pragma unroll
        for (int kb = 0; kb < T / 32; ++kb)
#pragma unroll
            for (int d4 = 0; d4 < D / 32; ++d4) {
                // V scales of channels 8d + g for d = 4 d4 .. 4 d4 + 3, one byte each.
                unsigned sb = *reinterpret_cast<const unsigned *>(&sfs[kb][g * 32 + 4 * d4]);
                unsigned vf[4];
#define IG_PV(dd, B0, B1)                                                                                              \
    {                                                                                                                  \
        int d = 4 * d4 + dd, r = 8 * (d + lane / 16) + lane % 8, c = 2 * kb + (lane / 8) % 2;                          \
        ldsm4(vf, vts + r * T + ((c ^ ((r >> 1) & (CH - 1))) * 16));                                                   \
        mma_mx8<B0>(o[d], p[kb], vf[0], vf[1], sa, sb);                                                                \
        mma_mx8<B1>(o[d + 1], p[kb], vf[2], vf[3], sa, sb);                                                            \
    }
                IG_PV(0, 0, 1)
                IG_PV(2, 2, 3)
#undef IG_PV
            }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        sum[i] += __shfl_xor_sync(0xffffffff, sum[i], 1);
        sum[i] += __shfl_xor_sync(0xffffffff, sum[i], 2);
        if (row[i] >= n) continue;
        float inv = sum[i] > 0.f ? 1.f / sum[i] : 0.f;
        B *dst = out + size_t(row[i] - q0) * width + h * D;
#pragma unroll
        for (int d = 0; d < D / 8; ++d)
            *reinterpret_cast<B2 *>(dst + 8 * d + 2 * t) = __floats2bfloat162_rn(o[d][2 * i] * inv, o[d][2 * i + 1] * inv);
    }
}
} // namespace

// Scratch for n tokens: INT8 Q/K with scales, and E4M3 V^T with its scales (two buffers).
extern "C" void ig_attention8_bytes(int n, int heads, size_t *qk_bytes, size_t *v_bytes) {
    size_t npad = (n + 63) / 64 * 64;
    *qk_bytes = qk_at(nullptr, npad, heads).bytes;
    *v_bytes = v_at(nullptr, npad, heads).bytes;
}

// qkv: n rows of [q | k | v] (heads x 256 each) straight from the QKV projection; the QK RMSNorm (gains gq, gk)
// and RoPE (cs as in qk_norm_rope) are applied here. out: n rows of heads x 256.
extern "C" int ig_attention8(const B *qkv, B *out, int n, int heads, const B *gq, const B *gk, const float *cs, float eps,
                             void *qk_buf, size_t qk_bytes, void *v_buf, size_t v_bytes, cudaStream_t stream) {
    int npad = (n + 63) / 64 * 64;
    QK qk = qk_at(qk_buf, npad, heads);
    V v = v_at(v_buf, npad, heads);
    if (qk.bytes > qk_bytes || v.bytes > v_bytes) return int(cudaErrorInvalidValue);
    long warps = long(npad) * 2 * heads;
    qk_quant<<<(warps * 32 + 255) / 256, 256, 0, stream>>>(qkv, heads, gq, gk, cs, eps, n, npad, 0, npad, qk);
    v_quant<<<dim3(npad / 32, heads), D, 0, stream>>>(qkv, heads, n, npad, 0, v);
    attn8<<<dim3(npad / 64, heads), 128, 0, stream>>>(qk, v, out, n, npad, heads, 0);
    return int(cudaGetLastError());
}

// Split across GPUs: each one owns the rows [r0, r1) of the sequence (multiples of 64, r1 = npad for the last). prep
// quantizes their Q, K and V (qkv holds only those rows) into the full-sequence buffers; once the other rows' K and V
// have been copied in, rows computes attention for queries [r0, r1) over all n keys into out (r1 - r0 rows).
extern "C" int ig_attention8_prep(const B *qkv, int r0, int r1, int n, int heads, const B *gq, const B *gk,
                                  const float *cs, float eps, void *qk_buf, size_t qk_bytes, void *v_buf, size_t v_bytes,
                                  cudaStream_t stream) {
    int npad = (n + 63) / 64 * 64;
    QK qk = qk_at(qk_buf, npad, heads);
    V v = v_at(v_buf, npad, heads);
    if (qk.bytes > qk_bytes || v.bytes > v_bytes || r0 % 64 || r1 % 64 || r1 > npad || r0 >= r1) return int(cudaErrorInvalidValue);
    long warps = long(r1 - r0) * 2 * heads;
    qk_quant<<<(warps * 32 + 255) / 256, 256, 0, stream>>>(qkv, heads, gq, gk, cs, eps, n, npad, r0, r1, qk);
    v_quant<<<dim3((r1 - r0) / 32, heads), D, 0, stream>>>(qkv, heads, n, npad, r0, v);
    return int(cudaGetLastError());
}

extern "C" int ig_attention8_rows(int r0, int r1, int n, int heads, void *qk_buf, void *v_buf, B *out, cudaStream_t stream) {
    int npad = (n + 63) / 64 * 64;
    if (r0 % 64 || r1 % 64 || r1 > npad || r0 >= r1) return int(cudaErrorInvalidValue);
    attn8<<<dim3((r1 - r0) / 64, heads), 128, 0, stream>>>(qk_at(qk_buf, npad, heads), v_at(v_buf, npad, heads), out, n,
                                                         npad, heads, r0);
    return int(cudaGetLastError());
}

// Where the parts sit, in bytes from the buffer starts: K (int8 [head][npad][256]) and its scales (f32 [head][npad])
// in the Q/K buffer; V^T (E4M3 [head][256][npad]) and its scales ([head][npad / 32][256]) in the V buffer.
extern "C" void ig_attention8_layout(int n, int heads, size_t *k, size_t *sk, size_t *vt, size_t *sf) {
    size_t npad = (n + 63) / 64 * 64;
    char *z = nullptr;
    QK qk = qk_at(z, npad, heads);
    V v = v_at(z, npad, heads);
    *k = size_t(reinterpret_cast<char *>(qk.k) - z);
    *sk = size_t(reinterpret_cast<char *>(qk.sk) - z);
    *vt = size_t(v.vt - reinterpret_cast<uint8_t *>(z));
    *sf = size_t(v.sf - reinterpret_cast<uint8_t *>(z));
}
