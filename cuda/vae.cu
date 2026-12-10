// Autoencoder kernels (Flux2 KL VAE), NHWC BF16. Copyright 2026 Go Wombat. Apache-2.0.
#include "common.cuh"
#include <algorithm>
#include <cutlass/cutlass.h>
#include <cutlass/conv/conv2d_problem_size.h>
#include <cutlass/conv/conv3d_problem_size.h>
#include <cutlass/conv/kernel/default_conv2d_fprop.h>
#include <cutlass/conv/device/implicit_gemm_convolution.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/device/gemm.h>

using CB = cutlass::bfloat16_t;
using NHWC = cutlass::layout::TensorNHWC;

// D = conv(x, w) + C, where C is the bias broadcast over pixels (stride 0) or a residual tensor
// that already carries the bias.
template <cutlass::conv::IteratorAlgorithm Algo>
using ConvKernel = typename cutlass::conv::kernel::DefaultConv2dFprop<
    CB, NHWC, CB, NHWC, CB, NHWC, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 32>, cutlass::gemm::GemmShape<64, 64, 32>, cutlass::gemm::GemmShape<16, 8, 16>,
    cutlass::epilogue::thread::LinearCombination<CB, 8, float, float,
                                                 cutlass::epilogue::thread::ScaleType::NoBetaScaling>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 4, cutlass::arch::OpMultiplyAdd, Algo>::Kernel;

// One image (n = 1), output rows from a band of input rows: pad_t and pad_b zero rows above and below the band,
// pad zero columns on each side.
template <cutlass::conv::IteratorAlgorithm Algo>
static int conv_run(int h, int w, int c, int k, int r, int pad_t, int pad_b, int pad, int stride, const void *x,
                    const void *wt, const void *cptr, int c_is_bias, void *y, void *work, size_t bytes, cudaStream_t s) {
    using Conv = cutlass::conv::device::ImplicitGemmConvolution<ConvKernel<Algo>>;
    cutlass::conv::Conv2dProblemSize p({1, h, w, c}, {k, r, r, c}, {pad_t, pad_b, pad, pad}, {stride, stride}, {1, 1},
                                       cutlass::conv::Mode::kCrossCorrelation, 1);
    auto out = p.output_extent();
    cutlass::TensorRef<CB, NHWC> a((CB *)x, NHWC::packed({1, h, w, c}));
    cutlass::TensorRef<CB, NHWC> b((CB *)wt, NHWC::packed({k, r, r, c}));
    cutlass::TensorRef<CB, NHWC> cc((CB *)cptr, c_is_bias ? NHWC::Stride(0) : NHWC::packed(out).stride());
    cutlass::TensorRef<CB, NHWC> d((CB *)y, NHWC::packed(out));
    typename Conv::Arguments args{p, a, b, cc, d, {1.f}};
    Conv op;
    if (op.get_workspace_size(args) > bytes) return -2;
    auto status = op.can_implement(args);
    if (status != cutlass::Status::kSuccess) return 1000 + int(status);
    status = op.initialize(args, work, s);
    if (status == cutlass::Status::kSuccess) status = op(s);
    return int(status);
}

// Square kernels r x r, symmetric padding, one image (n = 1). Channels must be multiples of 8. CUTLASS addresses
// a tensor with 32-bit byte offsets, so large images run in bands of output rows, each reading its input rows
// plus the halo (zero rows past the image edges), with input and output bands under 1 GiB.
// `rows`: output rows per band, 0 to pick them (the self-test forces small bands).
extern "C" int ig_conv2d_rows(int rows, int h, int w, int c, int k, int r, int pad, int stride, const void *x,
                              const void *wt, const void *cptr, int c_is_bias, void *y, void *work, size_t bytes,
                              cudaStream_t s) {
    int oh = (h + 2 * pad - r) / stride + 1, ow = (w + 2 * pad - r) / stride + 1;
    long row = std::max(long(ow) * k, long(stride) * w * c);
    if (rows <= 0) rows = int(std::max(1L, std::min(long(oh), (1L << 29) / row - r)));
    for (int o0 = 0; o0 < oh; o0 += rows) {
        int o1 = std::min(oh, o0 + rows);
        int i0 = o0 * stride - pad, i1 = (o1 - 1) * stride - pad + r;
        int lo = std::max(i0, 0), hi = std::min(i1, h);
        const CB *xb = (const CB *)x + long(lo) * w * c;
        CB *yb = (CB *)y + long(o0) * ow * k;
        const CB *cb = c_is_bias ? (const CB *)cptr : (const CB *)cptr + long(o0) * ow * k;
        int status = c % 32 == 0
            ? conv_run<cutlass::conv::IteratorAlgorithm::kOptimized>(hi - lo, w, c, k, r, lo - i0, i1 - hi, pad, stride,
                                                                     xb, wt, cb, c_is_bias, yb, work, bytes, s)
            : conv_run<cutlass::conv::IteratorAlgorithm::kAnalytic>(hi - lo, w, c, k, r, lo - i0, i1 - hi, pad, stride,
                                                                    xb, wt, cb, c_is_bias, yb, work, bytes, s);
        if (status) return status;
    }
    return 0;
}

extern "C" int ig_conv2d(int n, int h, int w, int c, int k, int r, int pad, int stride, const void *x, const void *wt,
                         const void *cptr, int c_is_bias, void *y, void *work, size_t bytes, cudaStream_t s) {
    if (n != 1) return -3;
    return ig_conv2d_rows(0, h, w, c, k, r, pad, stride, x, wt, cptr, c_is_bias, y, work, bytes, s);
}

// GroupNorm (32 groups) statistics: per (group, chunk of pixels) partial sums in FP32.
__global__ void gn_partial(const B *x, long pixels, int c, int groups, int chunk, float *part) {
    int g = blockIdx.x, ch = blockIdx.y, cpg = c / groups;
    long p0 = long(ch) * chunk, p1 = min(pixels, p0 + chunk);
    float s1 = 0.f, s2 = 0.f;
    long total = (p1 - p0) * cpg;
    for (long i = threadIdx.x; i < total; i += blockDim.x) {
        long p = p0 + i / cpg;
        float v = to_f(x[p * c + g * cpg + i % cpg]);
        s1 += v;
        s2 += v * v;
    }
    s1 = block_reduce<false>(s1);
    s2 = block_reduce<false>(s2);
    if (!threadIdx.x) {
        part[(long(g) * gridDim.y + ch) * 2] = s1;
        part[(long(g) * gridDim.y + ch) * 2 + 1] = s2;
    }
}

__global__ void gn_final(const float *part, int chunks, double count, float eps, float *stats) {
    int g = threadIdx.x;
    double s1 = 0, s2 = 0;
    for (int i = 0; i < chunks; ++i) {
        s1 += part[(long(g) * chunks + i) * 2];
        s2 += part[(long(g) * chunks + i) * 2 + 1];
    }
    double mean = s1 / count, var = fmax(s2 / count - mean * mean, 0.0);
    stats[2 * g] = float(mean);
    stats[2 * g + 1] = float(1.0 / sqrt(var + eps));
}

__global__ void gn_apply(const B *x, const float *stats, const B *gamma, const B *beta, int c, int groups, bool silu,
                         B *y, long total) {
    long i = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (i >= total) return;
    int ch = i % c, g = ch / (c / groups);
    float v = rb((to_f(x[i]) - stats[2 * g]) * stats[2 * g + 1] * to_f(gamma[ch]) + to_f(beta[ch]));
    if (silu) v = rb(v * rb(1.f / (1.f + __expf(-v)))); // x * sigmoid(x), sigmoid stored as BF16
    y[i] = to_b(v);
}

// part needs 2 * 32 * 256 floats, stats 64 floats.
extern "C" int ig_group_norm(long pixels, int c, const B *x, const B *gamma, const B *beta, int silu, float eps,
                             float *part, float *stats, B *y, cudaStream_t s) {
    const int groups = 32;
    int chunks = int(min(256L, (pixels + 255) / 256));
    int chunk = int((pixels + chunks - 1) / chunks);
    gn_partial<<<dim3(groups, chunks), 256, 0, s>>>(x, pixels, c, groups, chunk, part);
    gn_final<<<1, groups, 0, s>>>(part, chunks, double(pixels) * (c / groups), eps, stats);
    long total = pixels * c;
    gn_apply<<<(total + 255) / 256, 256, 0, s>>>(x, stats, gamma, beta, c, groups, silu != 0, y, total);
    return int(cudaGetLastError());
}

// Nearest 2x upsampling, eight channels (16 bytes) per thread.
__global__ void up2(const uint4 *x, int h, int w, int c8, uint4 *y, long total) {
    long i = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (i >= total) return;
    int ch = i % c8;
    long p = i / c8;
    int ox = p % (2 * w);
    long oy = p / (2 * w);
    int n = oy / (2 * h);
    int iy = oy % (2 * h) / 2, ix = ox / 2;
    y[i] = x[((long(n) * h + iy) * w + ix) * c8 + ch];
}

extern "C" int ig_upsample2(int n, int h, int w, int c, const void *x, void *y, cudaStream_t s) {
    long total = long(n) * 4 * h * w * (c / 8);
    up2<<<(total + 255) / 256, 256, 0, s>>>((const uint4 *)x, h, w, c / 8, (uint4 *)y, total);
    return int(cudaGetLastError());
}

// Zero padding of one row at the bottom and one column at the right (the encoder's downsampling).
__global__ void pad_br(const uint4 *x, int h, int w, int c8, uint4 *y, long total) {
    long i = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (i >= total) return;
    int ch = i % c8;
    long p = i / c8;
    int ox = p % (w + 1);
    long oy = p / (w + 1);
    int n = oy / (h + 1), iy = oy % (h + 1);
    y[i] = (iy < h && ox < w) ? x[((long(n) * h + iy) * w + ox) * c8 + ch] : make_uint4(0, 0, 0, 0);
}

extern "C" int ig_pad_br(int n, int h, int w, int c, const void *x, void *y, cudaStream_t s) {
    long total = long(n) * (h + 1) * (w + 1) * (c / 8);
    pad_br<<<(total + 255) / 256, 256, 0, s>>>((const uint4 *)x, h, w, c / 8, (uint4 *)y, total);
    return int(cudaGetLastError());
}

// x[p][c] += bias[c]
__global__ void add_bias(B *x, const B *bias, int c, long total) {
    long i = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (i < total) x[i] = to_b(to_f(x[i]) + to_f(bias[i % c]));
}

extern "C" int ig_add_bias(long pixels, int c, B *x, const B *bias, cudaStream_t s) {
    long total = pixels * c;
    add_bias<<<(total + 255) / 256, 256, 0, s>>>(x, bias, c, total);
    return int(cudaGetLastError());
}

// Softmax over FP32 score rows (times scale), BF16 probabilities out. One block per row.
__global__ void softmax_rows(const float *sc, int n, float scale, B *p) {
    const float *row = sc + size_t(blockIdx.x) * n;
    float peak = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) peak = fmaxf(peak, row[i]);
    peak = block_reduce<true>(peak);
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += __expf((row[i] - peak) * scale);
    float inv = 1.f / block_reduce<false>(sum);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        p[size_t(blockIdx.x) * n + i] = to_b(__expf((row[i] - peak) * scale) * inv);
}

extern "C" int ig_softmax_rows(int rows, int n, const float *sc, float scale, B *p, cudaStream_t s) {
    softmax_rows<<<rows, 512, 0, s>>>(sc, n, scale, p);
    return int(cudaGetLastError());
}

// RGB bytes (h x w x 3) to NHWC BF16 with 8 channels (3 used): x / 127.5 - 1.
__global__ void rgb_in(const unsigned char *rgb, long pixels, B *x) {
    long p = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (p >= pixels) return;
    for (int c = 0; c < 8; ++c) x[p * 8 + c] = to_b(c < 3 ? float(rgb[p * 3 + c]) / 127.5f - 1.f : 0.f);
}

extern "C" int ig_rgb_in(long pixels, const unsigned char *rgb, B *x, cudaStream_t s) {
    rgb_in<<<(pixels + 255) / 256, 256, 0, s>>>(rgb, pixels, x);
    return int(cudaGetLastError());
}

// NHWC BF16 with 8 channels (3 used) to RGB bytes: round((clamp(x, -1, 1) + 1) * 127.5).
__global__ void rgb_out(const B *x, long pixels, unsigned char *rgb) {
    long p = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (p >= pixels) return;
    for (int c = 0; c < 3; ++c) {
        float v = fminf(fmaxf(to_f(x[p * 8 + c]), -1.f), 1.f);
        rgb[p * 3 + c] = (unsigned char)rintf((v + 1.f) * 127.5f);
    }
}

extern "C" int ig_rgb_out(long pixels, const B *x, unsigned char *rgb, cudaStream_t s) {
    rgb_out<<<(pixels + 255) / 256, 256, 0, s>>>(x, pixels, rgb);
    return int(cudaGetLastError());
}

// DiT tokens (gh*gw x 128, FP32) to the decoder's NHWC latent (2gh x 2gw x 32, BF16):
// latent[2i+a][2j+b][c] = z[i*gw+j][a*64+b*32+c] * scale + shift.
__global__ void unpatch(const float *z, const float *shift, const float *scl, int gh, int gw, B *lat, long total) {
    long i = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (i >= total) return;
    int c = i % 32;
    long p = i / 32;
    int x = p % (2 * gw), y = p / (2 * gw);
    int k = (y % 2) * 64 + (x % 2) * 32 + c;
    long t = long(y / 2) * gw + x / 2;
    lat[i] = to_b(__fadd_rn(__fmul_rn(z[t * 128 + k], scl[k]), shift[k]));
}

extern "C" int ig_unpatch(int gh, int gw, const float *z, const float *shift, const float *scale, B *lat,
                          cudaStream_t s) {
    long total = long(gh) * gw * 128;
    unpatch<<<(total + 255) / 256, 256, 0, s>>>(z, shift, scale, gh, gw, lat, total);
    return int(cudaGetLastError());
}

// Encoder moments (h x w x 64 NHWC; mean = first 32) to reference tokens (h/4 * w/4 x 512, FP32):
// normalized with the 2x2-tiled latent statistics, then 4x4 patches, (row, col, channel) fastest-last.
__global__ void patch_ref(const B *m, const float *shift, const float *scl, int h, int w, float *tok, long total) {
    long i = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (i >= total) return;
    int f = i % 512;
    long t = i / 512;
    int gw = w / 4, r = f / 128, col = f / 32 % 4, c = f % 32;
    int y = int(t / gw) * 4 + r, x = int(t % gw) * 4 + col;
    int k = (y % 2) * 64 + (x % 2) * 32 + c;
    float v = to_f(m[(long(y) * w + x) * 64 + c]);
    tok[i] = (v - shift[k]) / scl[k];
}

extern "C" int ig_patch_ref(int h, int w, const B *moments, const float *shift, const float *scale, float *tok,
                            cudaStream_t s) {
    long total = long(h / 4) * (w / 4) * 512;
    patch_ref<<<(total + 255) / 256, 256, 0, s>>>(moments, shift, scale, h, w, tok, total);
    return int(cudaGetLastError());
}

// x = x + y in BF16 (the residual connections).
__global__ void add_inplace(B *x, const B *y, long n) {
    long i = blockIdx.x * long(blockDim.x) + threadIdx.x;
    if (i < n) x[i] = to_b(to_f(x[i]) + to_f(y[i]));
}

extern "C" int ig_add_inplace(long n, B *x, const B *y, cudaStream_t s) {
    add_inplace<<<(n + 255) / 256, 256, 0, s>>>(x, y, n);
    return int(cudaGetLastError());
}
