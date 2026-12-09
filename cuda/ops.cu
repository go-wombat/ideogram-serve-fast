// Normalization, rotary, activation and quantization kernels. Copyright 2026 Go Wombat. Apache-2.0.
//
// Rounding mirrors the BF16 reference where it is cheap: a value PyTorch stores as BF16 between
// two ops is rounded through BF16 here too (rb), so the BF16 engine tracks the reference closely.
#include "common.cuh"

constexpr int MAXV = 24; // values per thread kept in registers (row width <= 256 * 24 * 2)

// Write row r of a normalized output either as BF16 or as E4M3 with one FP32 scale per row.
__device__ __forceinline__ void store_row(const float *v, int n2, int r, int width, B *out_b, unsigned short *out_q,
                                          float *scales) {
    if (out_q) {
        float peak = 0.f;
        for (int i = 0; i < n2; ++i) peak = fmaxf(peak, fmaxf(fabsf(v[2 * i]), fabsf(v[2 * i + 1])));
        float scale = fmaxf(block_reduce<true>(peak), 1e-12f) * (1.f / 448.f);
        if (!threadIdx.x) scales[r] = scale;
        float inv = 1.f / scale;
        for (int i = 0; i < n2; ++i)
            out_q[(size_t(r) * width) / 2 + threadIdx.x + i * blockDim.x] = e4m3x2(v[2 * i] * inv, v[2 * i + 1] * inv);
    } else {
        B2 *o = reinterpret_cast<B2 *>(out_b + size_t(r) * width);
        for (int i = 0; i < n2; ++i) o[threadIdx.x + i * blockDim.x] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
    }
}

// y = (RMSNorm(x) * gain) [* mod], written as BF16 or quantized E4M3 rows. One block per row.
// mod (optional) is the DiT's 1 + scale, FP32 holding BF16-rounded values.
__global__ void rms_mod(const B *x, const B *gain, const float *mod, float eps, int width, B *out_b,
                        unsigned short *out_q, float *scales) {
    int r = blockIdx.x, n2 = width / 2 / blockDim.x;
    const B2 *row = reinterpret_cast<const B2 *>(x + size_t(r) * width);
    float v[2 * MAXV], ss = 0.f;
    for (int i = 0; i < n2; ++i) {
        float2 f = __bfloat1622float2(row[threadIdx.x + i * blockDim.x]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
        ss += f.x * f.x + f.y * f.y;
    }
    float inv = rsqrtf(block_reduce<false>(ss) / width + eps);
    for (int i = 0; i < n2; ++i)
        for (int e = 0; e < 2; ++e) {
            int c = 2 * (threadIdx.x + i * blockDim.x) + e;
            float y = rb(rb(v[2 * i + e] * inv) * to_f(gain[c]));
            v[2 * i + e] = mod ? rb(y * mod[c]) : y;
        }
    store_row(v, n2, r, width, out_b, out_q, scales);
}

static int threads_for(int width) {
    // 2 * threads * k == width for an integer k <= MAXV.
    for (int t : {256, 128, 512, 384, 192, 64, 32})
        if (width % (2 * t) == 0 && width / (2 * t) <= MAXV) return t;
    return 0;
}

extern "C" int ig_rms_mod(int rows, int width, const B *x, const B *gain, const float *mod, float eps, B *out_b,
                          unsigned short *out_q, float *scales, cudaStream_t s) {
    int t = threads_for(width);
    if (!t) return -1;
    rms_mod<<<rows, t, 0, s>>>(x, gain, mod, eps, width, out_b, out_q, scales);
    return int(cudaGetLastError());
}

// Quantize BF16 rows to E4M3 with one scale per row.
__global__ void quant_rows(const B *x, int width, unsigned short *out_q, float *scales) {
    int r = blockIdx.x, n2 = width / 2 / blockDim.x;
    const B2 *row = reinterpret_cast<const B2 *>(x + size_t(r) * width);
    float v[2 * MAXV];
    for (int i = 0; i < n2; ++i) {
        float2 f = __bfloat1622float2(row[threadIdx.x + i * blockDim.x]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
    }
    store_row(v, n2, r, width, nullptr, out_q, scales);
}

extern "C" int ig_quant_rows(int rows, int width, const B *x, unsigned short *out_q, float *scales, cudaStream_t s) {
    int t = threads_for(width);
    if (!t) return -1;
    quant_rows<<<rows, t, 0, s>>>(x, width, out_q, scales);
    return int(cudaGetLastError());
}

// out = silu(a) * b for rows [a | b] of width 2 * f, as BF16 or E4M3 rows.
__global__ void swiglu(const B *x, int f, B *out_b, unsigned short *out_q, float *scales) {
    int r = blockIdx.x, n2 = f / 2 / blockDim.x;
    const B2 *a = reinterpret_cast<const B2 *>(x + size_t(r) * 2 * f), *b = a + f / 2;
    float v[2 * MAXV];
    for (int i = 0; i < n2; ++i) {
        float2 p = __bfloat1622float2(a[threadIdx.x + i * blockDim.x]);
        float2 q = __bfloat1622float2(b[threadIdx.x + i * blockDim.x]);
        v[2 * i] = rb(rb(p.x / (1.f + __expf(-p.x))) * q.x);
        v[2 * i + 1] = rb(rb(p.y / (1.f + __expf(-p.y))) * q.y);
    }
    store_row(v, n2, r, f, out_b, out_q, scales);
}

extern "C" int ig_swiglu(int rows, int f, const B *x, B *out_b, unsigned short *out_q, float *scales, cudaStream_t s) {
    int t = threads_for(f);
    if (!t) return -1;
    swiglu<<<rows, t, 0, s>>>(x, f, out_b, out_q, scales);
    return int(cudaGetLastError());
}

// h += gate * RMSNorm(y) * gain (DiT, gate per column), or h += y when gain is null (text encoder).
__global__ void residual(B *h, const B *y, const B *gain, const float *gate, float eps, int width) {
    int r = blockIdx.x, n2 = width / 2 / blockDim.x;
    B2 *hr = reinterpret_cast<B2 *>(h + size_t(r) * width);
    const B2 *yr = reinterpret_cast<const B2 *>(y + size_t(r) * width);
    float v[2 * MAXV], ss = 0.f;
    for (int i = 0; i < n2; ++i) {
        float2 f = __bfloat1622float2(yr[threadIdx.x + i * blockDim.x]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
        ss += f.x * f.x + f.y * f.y;
    }
    float inv = gain ? rsqrtf(block_reduce<false>(ss) / width + eps) : 1.f;
    for (int i = 0; i < n2; ++i) {
        int j = threadIdx.x + i * blockDim.x;
        float2 base = __bfloat1622float2(hr[j]);
        float add[2];
        for (int e = 0; e < 2; ++e) {
            int c = 2 * j + e;
            add[e] = gain ? rb(gate[c] * rb(rb(v[2 * i + e] * inv) * to_f(gain[c]))) : v[2 * i + e];
        }
        hr[j] = __floats2bfloat162_rn(base.x + add[0], base.y + add[1]);
    }
}

extern "C" int ig_residual(int rows, int width, B *h, const B *y, const B *gain, const float *gate, float eps,
                           cudaStream_t s) {
    int t = threads_for(width);
    if (!t) return -1;
    residual<<<rows, t, 0, s>>>(h, y, gain, gate, eps, width);
    return int(cudaGetLastError());
}

// Per-head RMSNorm on q and k, then rotary embedding (rotate-half), in place.
// qkv rows: [q (q_heads*dim) | k (k_heads*dim) | v]. cs rows: cos[dim/2] then sin[dim/2], FP32 holding
// BF16-rounded values (the reference casts its tables to BF16). One warp per (token, head).
__global__ void qk_norm_rope(B *qkv, int stride, int q_heads, int k_heads, int dim, const B *gq, const B *gk,
                             const float *cs, float eps, int n) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    int heads = q_heads + k_heads, r = warp / heads, head = warp % heads;
    if (r >= n) return;
    bool is_q = head < q_heads;
    B *x = qkv + size_t(r) * stride + head * dim;
    const B *g = is_q ? gq : gk;
    int half = dim / 2, per = half / 32; // values per lane in each half
    float a[4], b[4], ss = 0.f;
    for (int i = 0; i < per; ++i) {
        a[i] = to_f(x[lane * per + i]);
        b[i] = to_f(x[half + lane * per + i]);
        ss += a[i] * a[i] + b[i] * b[i];
    }
    float inv = rsqrtf(warp_reduce<false>(ss) / dim + eps);
    const float *c = cs + size_t(r) * dim, *sn = c + half;
    for (int i = 0; i < per; ++i) {
        int j = lane * per + i;
        float u = rb(rb(a[i] * inv) * to_f(g[j])), w = rb(rb(b[i] * inv) * to_f(g[half + j]));
        // first half: u*cos - w*sin; second half: w*cos + u*sin
        x[j] = to_b(rb(u * c[j]) + rb(-w * sn[j]));
        x[half + j] = to_b(rb(w * c[j]) + rb(u * sn[j]));
    }
}

extern "C" int ig_qk_norm_rope(int n, B *qkv, int stride, int q_heads, int k_heads, int dim, const B *gq,
                               const B *gk, const float *cs, float eps, cudaStream_t s) {
    if (dim / 2 / 32 > 4) return -1;
    long warps = long(n) * (q_heads + k_heads);
    qk_norm_rope<<<(warps * 32 + 255) / 256, 256, 0, s>>>(qkv, stride, q_heads, k_heads, dim, gq, gk, cs, eps, n);
    return int(cudaGetLastError());
}

// Final DiT layer: LayerNorm without affine (eps 1e-6) times 1 + scale, as BF16.
__global__ void layer_norm_mod(const B *x, const float *mod, int width, B *out) {
    int r = blockIdx.x, n2 = width / 2 / blockDim.x;
    const B2 *row = reinterpret_cast<const B2 *>(x + size_t(r) * width);
    float v[2 * MAXV], s1 = 0.f;
    for (int i = 0; i < n2; ++i) {
        float2 f = __bfloat1622float2(row[threadIdx.x + i * blockDim.x]);
        v[2 * i] = f.x;
        v[2 * i + 1] = f.y;
        s1 += f.x + f.y;
    }
    float mean = block_reduce<false>(s1) / width, s2 = 0.f;
    for (int i = 0; i < 2 * n2; ++i) s2 += (v[i] - mean) * (v[i] - mean);
    float inv = rsqrtf(block_reduce<false>(s2) / width + 1e-6f);
    for (int i = 0; i < n2; ++i)
        for (int e = 0; e < 2; ++e) {
            int c = 2 * (threadIdx.x + i * blockDim.x) + e;
            v[2 * i + e] = rb(rb((v[2 * i + e] - mean) * inv) * mod[c]);
        }
    store_row(v, n2, r, width, out, nullptr, nullptr);
}

extern "C" int ig_layer_norm_mod(int rows, int width, const B *x, const float *mod, B *out, cudaStream_t s) {
    int t = threads_for(width);
    if (!t) return -1;
    layer_norm_mod<<<rows, t, 0, s>>>(x, mod, width, out);
    return int(cudaGetLastError());
}

// x[r] = rb(rb(x[r] + e1) + e2), the indicator embeddings added to projected tokens.
__global__ void add2(B *x, const B *e1, const B *e2, int width, long total) {
    long i = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (i >= total) return;
    int c = i % width;
    x[i] = to_b(rb(to_f(x[i]) + to_f(e1[c])) + to_f(e2[c]));
}

extern "C" int ig_add2(int rows, int width, B *x, const B *e1, const B *e2, cudaStream_t s) {
    long total = long(rows) * width;
    add2<<<(total + 255) / 256, 256, 0, s>>>(x, e1, e2, width, total);
    return int(cudaGetLastError());
}

// Euler step z += v * dt (z FP32, v BF16), and z as BF16 for the next input projection.
__global__ void euler(float *z, const B *v, float dt, B *zb, long n) {
    long i = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (i >= n) return;
    float y = __fadd_rn(z[i], __fmul_rn(to_f(v[i]), dt)); // two roundings, like z + v * dt in PyTorch
    z[i] = y;
    if (zb) zb[i] = to_b(y);
}

extern "C" int ig_euler(long n, float *z, const B *v, float dt, B *zb, cudaStream_t s) {
    euler<<<(n + 255) / 256, 256, 0, s>>>(z, v, dt, zb, n);
    return int(cudaGetLastError());
}

__global__ void f32_to_bf16(const float *x, B *y, long n) {
    long i = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (i < n) y[i] = to_b(x[i]);
}

extern "C" int ig_f32_to_bf16(long n, const float *x, B *y, cudaStream_t s) {
    f32_to_bf16<<<(n + 255) / 256, 256, 0, s>>>(x, y, n);
    return int(cudaGetLastError());
}

// Write a text encoder layer's hidden states into the interleaved feature rows the DiT reads:
// feature[r][c * taps + tap] = h[r][c] (the reference stacks taps last, then flattens).
__global__ void tap_features(const B *h, B *features, int width, int taps, int tap, long total) {
    long i = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (i >= total) return;
    long r = i / width;
    int c = i % width;
    features[r * width * taps + long(c) * taps + tap] = h[i];
}

extern "C" int ig_tap_features(int rows, int width, const B *h, B *features, int taps, int tap, cudaStream_t s) {
    long total = long(rows) * width;
    tap_features<<<(total + 255) / 256, 256, 0, s>>>(h, features, width, taps, tap, total);
    return int(cudaGetLastError());
}

// RMSNorm over very wide rows (the 53,248 text features), BF16 out. One block per row, two passes.
__global__ void rms_wide(const B *x, const B *gain, float eps, int width, B *out) {
    int r = blockIdx.x;
    const B *row = x + size_t(r) * width;
    float ss = 0.f;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        float f = to_f(row[c]);
        ss += f * f;
    }
    float inv = rsqrtf(block_reduce<false>(ss) / width + eps);
    for (int c = threadIdx.x; c < width; c += blockDim.x)
        out[size_t(r) * width + c] = to_b(rb(to_f(row[c]) * inv) * to_f(gain[c]));
}

extern "C" int ig_rms_wide(int rows, int width, const B *x, const B *gain, float eps, B *out, cudaStream_t s) {
    rms_wide<<<rows, 1024, 0, s>>>(x, gain, eps, width, out);
    return int(cudaGetLastError());
}

// Per-output-channel E4M3 weights: q[r] = w[r] / s[r], s[r] = max|w[r]| / 448. One block per row.
__global__ void quant_weight(const B *w, int k, unsigned char *q, float *scales) {
    int r = blockIdx.x;
    const B *row = w + size_t(r) * k;
    float peak = 0.f;
    for (int c = threadIdx.x; c < k; c += blockDim.x) peak = fmaxf(peak, fabsf(to_f(row[c])));
    float scale = fmaxf(block_reduce<true>(peak), 1e-12f) * (1.f / 448.f), inv = 1.f / scale;
    if (!threadIdx.x) scales[r] = scale;
    for (int c = 2 * threadIdx.x; c < k; c += 2 * blockDim.x)
        reinterpret_cast<unsigned short *>(q + size_t(r) * k)[c / 2] =
            e4m3x2(to_f(row[c]) * inv, to_f(row[c + 1]) * inv);
}

extern "C" int ig_quant_weight(int rows, int k, const B *w, unsigned char *q, float *scales, cudaStream_t s) {
    quant_weight<<<rows, 256, 0, s>>>(w, k, q, scales);
    return int(cudaGetLastError());
}

// E4M3 weights back to BF16 (text encoder weight-only FP8).
__global__ void dequant_weight(const unsigned char *q, const float *scales, int k, B *w, long total) {
    long i = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (i >= total) return;
    F8 f;
    f.__x = q[i];
    w[i] = to_b(float(f) * scales[i / k]);
}

extern "C" int ig_dequant_weight(int rows, int k, const unsigned char *q, const float *scales, B *w, cudaStream_t s) {
    long total = long(rows) * k;
    dequant_weight<<<(total + 255) / 256, 256, 0, s>>>(q, scales, k, w, total);
    return int(cudaGetLastError());
}
