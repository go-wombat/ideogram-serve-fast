// FlashAttention-2 forward with BF16 tensor cores. Copyright 2026 Go Wombat. Apache-2.0.
// Structure follows go-wombat/lfm3-serve-fast prefill.cuh: each warp owns 16 queries, a block owns
// 64 queries of one head; K and V tiles are staged with cp.async, V loading while QK^T runs and the
// next K loading during softmax and PV.
//
// D = 256: the DiT (18 heads, full attention over one packed sequence).
// D = 128: the Qwen3-VL text encoder (32 query heads over 8 key/value heads, causal).
#include "common.cuh"

// XOR the 16-byte column with the low row bits so ldmatrix reads distinct banks.
template <int D>
__device__ __forceinline__ int kv_index(int row, int col) { return row * D + (col ^ ((row & 7) << 3)); }

struct AttnArgs {
    const B *q, *k, *v; // first query/key/value of head 0, row 0
    B *out;
    int n;              // sequence length
    int q_stride, kv_stride, out_stride; // elements between consecutive tokens
    int group;          // query heads per key/value head
};

template <int D, int T, bool Causal>
__global__ void __launch_bounds__(128, 1) flash(AttnArgs a) {
    __shared__ __align__(128) B ks[T * D], vs[T * D];
    const int h = blockIdx.y, kvh = h / a.group;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    const int base = blockIdx.x * 64;
    const int row[2] = {base + warp * 16 + g, base + warp * 16 + g + 8};
    const B *kh = a.k + kvh * D, *vh = a.v + kvh * D;

    // The warp's 16 queries as A operands, one register set per 16 dimensions.
    unsigned q[D / 16][4];
    {
        const unsigned *words = reinterpret_cast<const unsigned *>(a.q + h * D);
#pragma unroll
        for (int j = 0; j < D / 16; ++j) {
            int col = 16 * j + 2 * t;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                bool ok = row[i] < a.n;
                size_t r = size_t(row[i]) * a.q_stride;
                q[j][i] = ok ? words[(r + col) / 2] : 0;
                q[j][i + 2] = ok ? words[(r + col + 8) / 2] : 0;
            }
        }
    }
    const int to = Causal ? min(a.n, base + 64) : a.n;
    float o[D / 8][4] = {}, peak[2] = {-INFINITY, -INFINITY}, sum[2] = {0.f, 0.f};
    const float scale = rsqrtf(float(D)) * 1.4426950408889634f; // softmax scale, for exp2

    auto load = [&](B *tile, const B *src, int key0) {
        constexpr int chunks = T * D / 8;
#pragma unroll
        for (int i = threadIdx.x; i < chunks; i += 128) {
            int r = i / (D / 8), c = i % (D / 8) * 8, key = key0 + r;
            copy16(tile + kv_index<D>(r, c), src + size_t(min(key, a.n - 1)) * a.kv_stride + c, key < to);
        }
        copy_commit();
    };
    load(ks, kh, 0);
    for (int key0 = 0; key0 < to; key0 += T) {
        __syncthreads(); // finish reading the previous V before replacing it
        load(vs, vh, key0);
        copy_wait<1>();
        __syncthreads();
        float s[T / 8][4] = {};
#pragma unroll
        for (int b = 0; b < T / 8; ++b)
#pragma unroll
            for (int j = 0; j < D / 16; j += 2) {
                unsigned kf[4];
                ldsm4(kf, ks + kv_index<D>(8 * b + lane % 8, 16 * (j + lane / 16) + 8 * (lane / 8 % 2)));
                mma16816(s[b], q[j], kf[0], kf[1]);
                mma16816(s[b], q[j + 1], kf[2], kf[3]);
            }
        __syncthreads();
        if (key0 + T < to) load(ks, kh, key0 + T);
        else copy_commit();

        float high[2] = {peak[0], peak[1]};
        bool edge = key0 + T > to || (Causal && key0 + T > base + warp * 16);
#pragma unroll
        for (int b = 0; b < T / 8; ++b)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                int key = key0 + 8 * b + 2 * t + (e & 1);
                float x = s[b][e] * scale;
                if (edge && (key >= to || (Causal && key > row[e / 2]))) x = -INFINITY;
                s[b][e] = x;
                high[e / 2] = fmaxf(high[e / 2], x);
            }
        float factor[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            high[r] = fmaxf(high[r], __shfl_xor_sync(0xffffffff, high[r], 1));
            high[r] = fmaxf(high[r], __shfl_xor_sync(0xffffffff, high[r], 2));
            if (high[r] == -INFINITY) high[r] = 0.f; // nothing visible yet: zero weights, not NaN
            factor[r] = exp2f(peak[r] - high[r]);
            peak[r] = high[r];
            sum[r] *= factor[r];
        }
        unsigned p[T / 16][4];
#pragma unroll
        for (int b = 0; b < T / 8; ++b) {
            float v0 = exp2f(s[b][0] - high[0]), v1 = exp2f(s[b][1] - high[0]);
            float v2 = exp2f(s[b][2] - high[1]), v3 = exp2f(s[b][3] - high[1]);
            sum[0] += v0 + v1;
            sum[1] += v2 + v3;
            p[b / 2][b % 2 * 2] = bf16x2(v0, v1);
            p[b / 2][b % 2 * 2 + 1] = bf16x2(v2, v3);
        }
#pragma unroll
        for (int d = 0; d < D / 8; ++d) {
            o[d][0] *= factor[0];
            o[d][1] *= factor[0];
            o[d][2] *= factor[1];
            o[d][3] *= factor[1];
        }
        copy_wait<1>();
        __syncthreads();
#pragma unroll
        for (int d = 0; d < D / 8; d += 2)
#pragma unroll
            for (int j = 0; j < T / 16; ++j) {
                unsigned vf[4];
                ldsm4t(vf, vs + kv_index<D>(16 * j + 8 * (lane / 8 % 2) + lane % 8, 8 * (d + lane / 16)));
                mma16816(o[d], p[j], vf[0], vf[1]);
                mma16816(o[d + 1], p[j], vf[2], vf[3]);
            }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        sum[i] += __shfl_xor_sync(0xffffffff, sum[i], 1);
        sum[i] += __shfl_xor_sync(0xffffffff, sum[i], 2);
        if (row[i] >= a.n) continue;
        float inv = sum[i] > 0.f ? 1.f / sum[i] : 0.f;
        B *dst = a.out + size_t(row[i]) * a.out_stride + h * D;
#pragma unroll
        for (int d = 0; d < D / 8; ++d)
            *reinterpret_cast<B2 *>(dst + 8 * d + 2 * t) =
                __floats2bfloat162_rn(o[d][2 * i] * inv, o[d][2 * i + 1] * inv);
    }
}

// DiT: qkv rows are [q (heads*256) | k | v], out rows heads*256.
extern "C" int ig_attention_dit(const B *qkv, B *out, int n, int heads, cudaStream_t stream) {
    int width = heads * 256;
    AttnArgs a{qkv, qkv + width, qkv + 2 * width, out, n, 3 * width, 3 * width, width, 1};
    flash<256, 32, false><<<dim3((n + 63) / 64, heads), 128, 0, stream>>>(a);
    return int(cudaGetLastError());
}

// Text encoder: qkv rows are [q (q_heads*128) | k (kv_heads*128) | v], causal.
extern "C" int ig_attention_text(const B *qkv, B *out, int n, int q_heads, int kv_heads, cudaStream_t stream) {
    int qw = q_heads * 128, kw = kv_heads * 128, stride = qw + 2 * kw;
    AttnArgs a{qkv, qkv + qw, qkv + qw + kw, out, n, stride, stride, qw, q_heads / kv_heads};
    flash<128, 64, true><<<dim3((n + 63) / 64, q_heads), 128, 0, stream>>>(a);
    return int(cudaGetLastError());
}
