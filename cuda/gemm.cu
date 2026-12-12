// Matrix products. Copyright 2026 Go Wombat. Apache-2.0.
// FP8: CUTLASS SM120 kernels with a per-token x per-channel scale epilogue, after
// go-wombat/d1-serve-fast rust/projections.cu, on the MXFP8 block-scaled instruction where the shape allows.
// BF16 and FP32-output products: cuBLASLt.
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cute/tensor.hpp>
#include <cutlass/detail/sm100_blockscaled_layout.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/util/packed_stride.hpp>

#define IG_TRY(call) do { int status_ = int(call); if (status_) return status_; } while (0)

using namespace cutlass;
namespace ef = epilogue::fusion;

// Y[i,j] = BF16(dot(X[i], W[j]) * xs[i] * ws[j]); X is m x k, W is n x k, both E4M3 row-major.
template <int Rows, int Cols, int Depth = 128>
static int fp8_gemm(int m, int n, int k, const float_e4m3_t *x, const float_e4m3_t *w, const float *xs,
                    const float *ws, bfloat16_t *y, int ldy, void *scratch, size_t bytes, cudaStream_t stream) {
    using Tile = cute::Shape<cute::Int<Rows>, cute::Int<Cols>, cute::Int<Depth>>;
    using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
    using Row = layout::RowMajor;
    using Col = layout::ColumnMajor;
    using Arch = arch::Sm120;
    using Op = arch::OpClassTensorOp;
    using Mul = ef::Sm90Compute<cutlass::multiplies, float, float, FloatRoundStyle::round_to_nearest>;
    using Store = ef::Sm90Compute<cutlass::multiplies, bfloat16_t, float, FloatRoundStyle::round_to_nearest>;
    using Scaled = ef::Sm90EVT<Store, ef::Sm90RowBroadcast<0, Tile, float>,
                               ef::Sm90EVT<Mul, ef::Sm90ColBroadcast<0, Tile, float>, ef::Sm90AccFetch>>;
    using Ep = typename epilogue::collective::CollectiveBuilder<
        Arch, Op, Tile, Cluster, epilogue::collective::EpilogueTileAuto, float, float, void, Row, 8, bfloat16_t,
        Row, 8, epilogue::collective::EpilogueScheduleAuto, Scaled>::CollectiveOp;
    using Schedule = std::conditional_t<Rows == 64, gemm::KernelTmaWarpSpecializedPingpong,
                                        gemm::collective::KernelScheduleAuto>;
    using Main = typename gemm::collective::CollectiveBuilder<
        Arch, Op, float_e4m3_t, Row, 16, float_e4m3_t, Col, 16, float, Tile, Cluster,
        gemm::collective::StageCountAutoCarveout<sizeof(typename Ep::SharedStorage)>, Schedule>::CollectiveOp;
    using Kernel = gemm::kernel::GemmUniversal<cute::Shape<int, int, int>, Main, Ep>;
    using Gemm = gemm::device::GemmUniversalAdapter<Kernel>;
    auto a = make_cute_packed_stride(typename Kernel::StrideA{}, cute::make_shape(m, k, 1));
    auto b = make_cute_packed_stride(typename Kernel::StrideB{}, cute::make_shape(n, k, 1));
    auto d = make_cute_packed_stride(typename Kernel::StrideD{}, cute::make_shape(m, ldy, 1));
    typename Gemm::Arguments args{gemm::GemmUniversalMode::kGemm,
                                  {m, n, k},
                                  {x, a, w, b},
                                  {{{ws}, {{xs}, {}, {}}, {}}, nullptr, d, y, d}};
    Gemm op;
    if (Gemm::get_workspace_size(args) > bytes) return -2;
    auto status = op.can_implement(args);
    if (status == Status::kSuccess) status = op.initialize(args, scratch, stream);
    if (status == Status::kSuccess) status = op.run(stream);
    return int(status);
}

// The same product through the MXFP8 block-scaled tensor-core instruction with every block scale 2^0: identical
// results, at twice the plain E4M3 rate on GeForce Blackwell (209 against 105 TFLOPS on an RTX 5060 Ti). sf holds
// sf_bytes of 0x7f. Returns kNotHere when the scales do not fit sf or the shape is not supported.
constexpr int kNotHere = -100;
static int mx_gemm(int m, int n, int k, const float_e4m3_t *x, const float_e4m3_t *w, const float *xs,
                   const float *ws, bfloat16_t *y, int ldy, const void *sf, size_t sf_bytes, void *scratch,
                   size_t bytes, cudaStream_t stream) {
    using Tile = cute::Shape<cute::_128, cute::_128, cute::_128>;
    using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
    using Row = layout::RowMajor;
    using Col = layout::ColumnMajor;
    using Arch = arch::Sm120;
    using Op = arch::OpClassBlockScaledTensorOp;
    using Mx = mx_float8_t<float_e4m3_t>;
    using Mul = ef::Sm90Compute<cutlass::multiplies, float, float, FloatRoundStyle::round_to_nearest>;
    using Store = ef::Sm90Compute<cutlass::multiplies, bfloat16_t, float, FloatRoundStyle::round_to_nearest>;
    using Scaled = ef::Sm90EVT<Store, ef::Sm90RowBroadcast<0, Tile, float>,
                               ef::Sm90EVT<Mul, ef::Sm90ColBroadcast<0, Tile, float>, ef::Sm90AccFetch>>;
    using Ep = typename epilogue::collective::CollectiveBuilder<
        Arch, Op, Tile, Cluster, epilogue::collective::EpilogueTileAuto, float, float, void, Row, 8, bfloat16_t,
        Row, 8, epilogue::collective::EpilogueScheduleAuto, Scaled>::CollectiveOp;
    using Main = typename gemm::collective::CollectiveBuilder<
        Arch, Op, Mx, Row, 16, Mx, Col, 16, float, Tile, Cluster,
        gemm::collective::StageCountAutoCarveout<sizeof(typename Ep::SharedStorage)>,
        gemm::KernelTmaWarpSpecializedPingpongMxf8f6f4Sm120>::CollectiveOp;
    using Kernel = gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>, Main, Ep>;
    using Gemm = gemm::device::GemmUniversalAdapter<Kernel>;
    using Config = typename Main::Sm1xxBlkScaledConfig;
    auto a = make_cute_packed_stride(typename Kernel::StrideA{}, cute::make_shape(m, k, 1));
    auto b = make_cute_packed_stride(typename Kernel::StrideB{}, cute::make_shape(n, k, 1));
    auto d = make_cute_packed_stride(typename Kernel::StrideD{}, cute::make_shape(m, ldy, 1));
    auto sfa = Config::tile_atom_to_shape_SFA(cute::make_shape(m, n, k, 1));
    auto sfb = Config::tile_atom_to_shape_SFB(cute::make_shape(m, n, k, 1));
    if (size_t(cute::size(cute::filter_zeros(sfa))) > sf_bytes ||
        size_t(cute::size(cute::filter_zeros(sfb))) > sf_bytes)
        return kNotHere;
    auto ones = static_cast<const float_ue8m0_t *>(sf);
    typename Gemm::Arguments args{gemm::GemmUniversalMode::kGemm,
                                  {m, n, k, 1},
                                  {x, a, w, b, ones, sfa, ones, sfb},
                                  {{{ws}, {{xs}, {}, {}}, {}}, nullptr, d, y, d}};
    // When neither operand fits in L2, visit tiles in groups of 8 so each loaded tile is reused (97 -> 153 TFLOPS
    // for 16,423 x 13,824 x 4,608); the plain order is faster otherwise.
    args.scheduler.max_swizzle_size = m >= 8192 && n >= 8192 ? 8 : 1;
    Gemm op;
    if (Gemm::get_workspace_size(args) > bytes || op.can_implement(args) != Status::kSuccess) return kNotHere;
    auto status = op.initialize(args, scratch, stream);
    if (status == Status::kSuccess) status = op.run(stream);
    return int(status);
}

// sf/sf_bytes: unit block scales for mx_gemm (null: plain E4M3 kernels only).
extern "C" int ig_gemm_fp8(int m, int n, int k, const void *x, const void *w, const float *xs, const float *ws,
                           void *y, int ldy, const void *sf, size_t sf_bytes, void *scratch, size_t bytes,
                           cudaStream_t stream) {
    auto xq = static_cast<const float_e4m3_t *>(x);
    auto wq = static_cast<const float_e4m3_t *>(w);
    auto out = static_cast<bfloat16_t *>(y);
    if (m <= 64) return fp8_gemm<64, 128>(m, n, k, xq, wq, xs, ws, out, ldy, scratch, bytes, stream);
    if (sf) {
        int status = mx_gemm(m, n, k, xq, wq, xs, ws, out, ldy, sf, sf_bytes, scratch, bytes, stream);
        if (status != kNotHere) return status;
    }
    return fp8_gemm<128, 128>(m, n, k, xq, wq, xs, ws, out, ldy, scratch, bytes, stream);
}

// cuBLASLt, row-major view: Y[m,n] (+)= X[m,k] * op(W) (+ bias[n]).
// w_kn = 0: W is n x k (a Linear weight). w_kn = 1: W is k x n.
// out_f32 = 1 writes FP32 instead of BF16.
struct Layouts {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    ~Layouts() {
        if (op) cublasLtMatmulDescDestroy(op);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (c) cublasLtMatrixLayoutDestroy(c);
    }
};

extern "C" int ig_lt_create(cublasLtHandle_t *handle) { return int(cublasLtCreate(handle)); }

// m_algo: the M to choose the algorithm for (0: m), so that rows computed in parts (a split across GPUs) round as
// they would all together.
extern "C" int ig_gemm_bf16_as(cublasLtHandle_t handle, int m, int m_algo, int n, int k, const void *x, int ldx,
                               const void *w, int ldw, int w_kn, const void *bias, void *y, int ldy, int out_f32,
                               float alpha, float beta, void *work, size_t bytes, cudaStream_t stream) {
    Layouts l;
    IG_TRY(cublasLtMatmulDescCreate(&l.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t ta = w_kn ? CUBLAS_OP_N : CUBLAS_OP_T, tb = CUBLAS_OP_N;
    IG_TRY(cublasLtMatmulDescSetAttribute(l.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    IG_TRY(cublasLtMatmulDescSetAttribute(l.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    if (bias) {
        cublasLtEpilogue_t e = CUBLASLT_EPILOGUE_BIAS;
        cudaDataType_t bt = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
        IG_TRY(cublasLtMatmulDescSetAttribute(l.op, CUBLASLT_MATMUL_DESC_EPILOGUE, &e, sizeof(e)));
        IG_TRY(cublasLtMatmulDescSetAttribute(l.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
        IG_TRY(cublasLtMatmulDescSetAttribute(l.op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof(bt)));
    }
    // Column-major: C (n x m) = op(A) (n x k) * B (k x m), A = W, B = X.
    if (w_kn) IG_TRY(cublasLtMatrixLayoutCreate(&l.a, CUDA_R_16BF, n, k, ldw));
    else IG_TRY(cublasLtMatrixLayoutCreate(&l.a, CUDA_R_16BF, k, n, ldw));
    int mh = m_algo > 0 ? m_algo : m;
    IG_TRY(cublasLtMatrixLayoutCreate(&l.b, CUDA_R_16BF, k, mh, ldx));
    IG_TRY(cublasLtMatrixLayoutCreate(&l.c, out_f32 ? CUDA_R_32F : CUDA_R_16BF, n, mh, ldy));
    cublasLtMatmulPreference_t pref;
    IG_TRY(cublasLtMatmulPreferenceCreate(&pref));
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes, sizeof(bytes));
    cublasLtMatmulHeuristicResult_t result;
    int found = 0;
    int status = cublasLtMatmulAlgoGetHeuristic(handle, l.op, l.a, l.b, l.c, l.c, pref, 1, &result, &found);
    if (!status && found && mh != m) {
        // The same algorithm on the real M, if it runs there; otherwise the one chosen for it.
        cublasLtMatrixLayoutDestroy(l.b);
        cublasLtMatrixLayoutDestroy(l.c);
        l.b = l.c = nullptr;
        IG_TRY(cublasLtMatrixLayoutCreate(&l.b, CUDA_R_16BF, k, m, ldx));
        IG_TRY(cublasLtMatrixLayoutCreate(&l.c, out_f32 ? CUDA_R_32F : CUDA_R_16BF, n, m, ldy));
        cublasLtMatmulHeuristicResult_t check;
        if (cublasLtMatmulAlgoCheck(handle, l.op, l.a, l.b, l.c, l.c, &result.algo, &check) || check.workspaceSize > bytes)
            status = cublasLtMatmulAlgoGetHeuristic(handle, l.op, l.a, l.b, l.c, l.c, pref, 1, &result, &found);
    }
    cublasLtMatmulPreferenceDestroy(pref);
    if (status) return status;
    if (!found) return -3;
    return int(cublasLtMatmul(handle, l.op, &alpha, w, l.a, x, l.b, &beta, y, l.c, y, l.c, &result.algo, work, bytes,
                              stream));
}

extern "C" int ig_gemm_bf16(cublasLtHandle_t handle, int m, int n, int k, const void *x, int ldx, const void *w,
                            int ldw, int w_kn, const void *bias, void *y, int ldy, int out_f32, float alpha, float beta,
                            void *work, size_t bytes, cudaStream_t stream) {
    return ig_gemm_bf16_as(handle, m, 0, n, k, x, ldx, w, ldw, w_kn, bias, y, ldy, out_f32, alpha, beta, work, bytes,
                           stream);
}
