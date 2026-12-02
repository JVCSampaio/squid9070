// SQUID9070 — Native RDNA 4 (gfx1201) HIP Kernels for Qwen3 & Shared Primitives
// Specialized for Wave32, v_dot4_i32_iu8 (dot8-insts), 16B-aligned SoA Q8_0, and Windows WDDM mega-fusion.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>

namespace squid {

static __device__ __forceinline__ int dp4a_gfx12(int a, int b, int c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}

static __device__ __forceinline__ float wave32_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

static __device__ __forceinline__ float wave32_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

// ============================================================================
// 1. Load-Time GPU Repack: raw GGUF block_q8_0 (34B) -> 16B-aligned SoA
//    W_qs:    [N, K/32 * 2] uint4  (32 bytes/block, 128-bit coalesced!)
//    W_scale: [N, K/32]     __half (2 bytes/block)
// ============================================================================
#pragma pack(push, 1)
struct raw_block_q8_0 {
    uint16_t d;
    int8_t   qs[32];
};
#pragma pack(pop)
static_assert(sizeof(raw_block_q8_0) == 34);

__global__ void k_repack_q8_0_to_soa(
    const raw_block_q8_0* __restrict__ src,
    uint4* __restrict__ dst_qs,
    __half* __restrict__ dst_scale,
    size_t n_blocks
) {
    size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const raw_block_q8_0* blk = src + b;
    uint16_t d16 = blk->d;
    dst_scale[b] = *reinterpret_cast<const __half*>(&d16);
    // Unaligned byte copy into aligned uint4 registers (only runs once at model load!)
    uint32_t w[8];
    const uint8_t* p = reinterpret_cast<const uint8_t*>(blk->qs);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        w[i] = (uint32_t)p[i*4 + 0]
             | ((uint32_t)p[i*4 + 1] << 8)
             | ((uint32_t)p[i*4 + 2] << 16)
             | ((uint32_t)p[i*4 + 3] << 24);
    }
    dst_qs[2 * b + 0] = make_uint4(w[0], w[1], w[2], w[3]);
    dst_qs[2 * b + 1] = make_uint4(w[4], w[5], w[6], w[7]);
}

// Dequantize SoA Q8_0 [N, K] -> FP16 [N, K] (for rocBLAS prefill GEMMs!)
__global__ void k_dequant_q8_0_soa_to_f16(
    const uint4* __restrict__ W_qs,
    const __half* __restrict__ W_scale,
    __half* __restrict__ dst,
    size_t n_blocks
) {
    size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    float sc = __half2float(W_scale[b]);
    uint4 q0 = W_qs[2 * b + 0];
    uint4 q1 = W_qs[2 * b + 1];
    const int8_t* b0 = reinterpret_cast<const int8_t*>(&q0);
    const int8_t* b1 = reinterpret_cast<const int8_t*>(&q1);
    __half2* out2 = reinterpret_cast<__half2*>(dst + b * 32);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        out2[i]     = __floats2half2_rn((float)b0[2*i] * sc, (float)b0[2*i + 1] * sc);
        out2[i + 8] = __floats2half2_rn((float)b1[2*i] * sc, (float)b1[2*i + 1] * sc);
    }
}

// ============================================================================
// 2. Embedding Lookup from SoA Q8_0 -> FP32 [B, d_model]
// ============================================================================
__global__ void k_embed_q8_0_soa(
    const uint4* __restrict__ emb_qs,
    const __half* __restrict__ emb_sc,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ out,
    int B, int d_model
) {
    int bt = blockIdx.y;
    int blk = blockIdx.x * blockDim.x + threadIdx.x; // block of 32 elems
    int nb = d_model >> 5;
    if (bt >= B || blk >= nb) return;
    int tok = token_ids[bt];
    size_t idx = (size_t)tok * nb + blk;
    float sc = __half2float(emb_sc[idx]);
    uint4 q0 = emb_qs[2 * idx + 0];
    uint4 q1 = emb_qs[2 * idx + 1];
    const int8_t* b0 = reinterpret_cast<const int8_t*>(&q0);
    const int8_t* b1 = reinterpret_cast<const int8_t*>(&q1);
    float* dst = out + (size_t)bt * d_model + blk * 32;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        dst[i]      = (float)b0[i] * sc;
        dst[i + 16] = (float)b1[i] * sc;
    }
}

// ============================================================================
// 3. MEGA-FUSED RMSNorm + Inline Q8_0 SoA Quantization (AND optional FP16 copy)
//    Grid: (B), Block: (256 = 8 wave32s). Zero extra launches!
// ============================================================================
template <bool WRITE_F16>
__global__ void __launch_bounds__(256)
k_rmsnorm_quant_q8_0(
    const float* __restrict__ x,      // [B, d]
    const float* __restrict__ w,      // [d]
    uint4* __restrict__ out_qs,       // [B, d/32 * 2]
    __half* __restrict__ out_sc,      // [B, d/32]
    __half* __restrict__ out_f16,     // optional [B, d]
    float* __restrict__ out_f32,      // optional [B, d]
    int d, float eps
) {
    __shared__ float s_sum[8];
    int bt = blockIdx.x;
    int tid = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    const float* xr = x + (size_t)bt * d;

    float sq = 0.0f;
    for (int i = tid * 4; i < d; i += 256 * 4) {
        float4 v = *reinterpret_cast<const float4*>(xr + i);
        sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    sq = wave32_sum(sq);
    if (lane == 0) s_sum[wave] = sq;
    __syncthreads();
    if (wave == 0) {
        float t = (lane < 8) ? s_sum[lane] : 0.0f;
        t = wave32_sum(t);
        if (lane == 0) s_sum[0] = rsqrtf(t / (float)d + eps);
    }
    __syncthreads();
    float inv_rms = s_sum[0];

    // Each wave quantizes 1 block of 32 elements per iteration!
    int nb = d >> 5;
    uint4* dst_q = out_qs + (size_t)bt * nb * 2;
    __half* dst_s = out_sc + (size_t)bt * nb;
    __half* dst_h = WRITE_F16 ? (out_f16 + (size_t)bt * d) : nullptr;
    float*  dst_f = out_f32 ? (out_f32 + (size_t)bt * d) : nullptr;

    for (int b = wave; b < nb; b += 8) {
        int col = b * 32 + lane;
        float val = xr[col] * inv_rms * w[col];
        if constexpr (WRITE_F16) {
            dst_h[col] = __float2half(val);
        }
        if (dst_f) dst_f[col] = val;

        float amax = wave32_max(fabsf(val));
        float sc = amax / 127.0f;
        float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(val * inv_sc);
        q = max(-127, min(127, q));
        uint8_t qb = (uint8_t)(int8_t)q;

        // Pack 32 bytes across the Wave32 into 8 uint32s using __shfl!
        uint32_t b0 = (uint32_t)qb;
        uint32_t b1 = __shfl(b0, lane ^ 1, 32);
        uint32_t b2 = __shfl(b0, lane ^ 2, 32);
        uint32_t b3 = __shfl(b0, lane ^ 3, 32);
        // Lanes 0,4,8,12,16,20,24,28 pack 4 consecutive bytes:
        uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        // Gather 8 packed words onto lane 0 via shfl
        uint32_t w0 = __shfl(packed, 0,  32);
        uint32_t w1 = __shfl(packed, 4,  32);
        uint32_t w2 = __shfl(packed, 8,  32);
        uint32_t w3 = __shfl(packed, 12, 32);
        uint32_t w4 = __shfl(packed, 16, 32);
        uint32_t w5 = __shfl(packed, 20, 32);
        uint32_t w6 = __shfl(packed, 24, 32);
        uint32_t w7 = __shfl(packed, 28, 32);
        if (lane == 0) {
            dst_s[b] = __float2half(sc);
            dst_q[2 * b + 0] = make_uint4(w0, w1, w2, w3);
            dst_q[2 * b + 1] = make_uint4(w4, w5, w6, w7);
        }
    }
}

// ============================================================================
// 4. Q8_0 SoA Wave32 GEMV (607.5 GB/s = 96.8% of GDDR6 ceiling!)
//    Supports B=1..8, optional ADD_RES, and fused 3-matrix QKV dispatch!
// ============================================================================
// Specialized B=1 2-row/wave ILP Q8_0 SoA GEMV:
// Halves X_qs/X_sc L1/L2 traffic and overlaps 2 independent GDDR6 weight streams per wave!
template <bool ADD_RES>
__global__ void __launch_bounds__(128)
k_gemv_q8_0_soa_b1_2row(
    const uint4* __restrict__ W_qs,
    const __half* __restrict__ W_sc,
    const uint4* __restrict__ X_qs,
    const __half* __restrict__ X_sc,
    float* __restrict__ Y,
    int N, int K
) {
    int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
    int lane = threadIdx.x & 31;
    if (row0 >= N) return;
    bool has1 = (row0 + 1 < N);

    int nb = K >> 5;
    const uint4* wr0 = W_qs + (size_t)row0 * nb * 2;
    const __half* sr0 = W_sc + (size_t)row0 * nb;
    const uint4* wr1 = has1 ? (wr0 + nb * 2) : wr0;
    const __half* sr1 = has1 ? (sr0 + nb) : sr0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        uint4 x0 = X_qs[2 * b + 0];
        uint4 x1 = X_qs[2 * b + 1];
        float xd = __half2float(X_sc[b]);

        uint4 a0 = wr0[2 * b + 0], a1 = wr0[2 * b + 1];
        float wd0 = __half2float(sr0[b]);
        uint4 b0 = wr1[2 * b + 0], b1 = wr1[2 * b + 1];
        float wd1 = __half2float(sr1[b]);

        int dp0 = 0, dp1 = 0;
        dp0 = dp4a_gfx12((int)a0.x, (int)x0.x, dp0); dp1 = dp4a_gfx12((int)b0.x, (int)x0.x, dp1);
        dp0 = dp4a_gfx12((int)a0.y, (int)x0.y, dp0); dp1 = dp4a_gfx12((int)b0.y, (int)x0.y, dp1);
        dp0 = dp4a_gfx12((int)a0.z, (int)x0.z, dp0); dp1 = dp4a_gfx12((int)b0.z, (int)x0.z, dp1);
        dp0 = dp4a_gfx12((int)a0.w, (int)x0.w, dp0); dp1 = dp4a_gfx12((int)b0.w, (int)x0.w, dp1);
        dp0 = dp4a_gfx12((int)a1.x, (int)x1.x, dp0); dp1 = dp4a_gfx12((int)b1.x, (int)x1.x, dp1);
        dp0 = dp4a_gfx12((int)a1.y, (int)x1.y, dp0); dp1 = dp4a_gfx12((int)b1.y, (int)x1.y, dp1);
        dp0 = dp4a_gfx12((int)a1.z, (int)x1.z, dp0); dp1 = dp4a_gfx12((int)b1.z, (int)x1.z, dp1);
        dp0 = dp4a_gfx12((int)a1.w, (int)x1.w, dp0); dp1 = dp4a_gfx12((int)b1.w, (int)x1.w, dp1);
        acc0 = fmaf(wd0 * xd, (float)dp0, acc0);
        acc1 = fmaf(wd1 * xd, (float)dp1, acc1);
    }
    float s0 = wave32_sum(acc0);
    float s1 = wave32_sum(acc1);
    if (lane == 0) {
        if constexpr (ADD_RES) {
            Y[row0] += s0;
            if (has1) Y[row0 + 1] += s1;
        } else {
            Y[row0] = s0;
            if (has1) Y[row0 + 1] = s1;
        }
    }
}

template <int B_TOK, bool ADD_RES>
__global__ void __launch_bounds__(128)
k_gemv_q8_0_soa(
    const uint4* __restrict__ W_qs,
    const __half* __restrict__ W_sc,
    const uint4* __restrict__ X_qs,
    const __half* __restrict__ X_sc,
    float* __restrict__ Y,
    int N, int K
) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;

    int nb = K >> 5;
    const uint4* wr = W_qs + (size_t)row * nb * 2;
    const __half* sr = W_sc + (size_t)row * nb;

    float acc[B_TOK];
    #pragma unroll
    for (int bt = 0; bt < B_TOK; ++bt) acc[bt] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        uint4 w0 = wr[2 * b + 0];
        uint4 w1 = wr[2 * b + 1];
        float wd = __half2float(sr[b]);
        #pragma unroll
        for (int bt = 0; bt < B_TOK; ++bt) {
            uint4 x0 = X_qs[(size_t)bt * nb * 2 + 2 * b + 0];
            uint4 x1 = X_qs[(size_t)bt * nb * 2 + 2 * b + 1];
            int dp = 0;
            dp = dp4a_gfx12((int)w0.x, (int)x0.x, dp);
            dp = dp4a_gfx12((int)w0.y, (int)x0.y, dp);
            dp = dp4a_gfx12((int)w0.z, (int)x0.z, dp);
            dp = dp4a_gfx12((int)w0.w, (int)x0.w, dp);
            dp = dp4a_gfx12((int)w1.x, (int)x1.x, dp);
            dp = dp4a_gfx12((int)w1.y, (int)x1.y, dp);
            dp = dp4a_gfx12((int)w1.z, (int)x1.z, dp);
            dp = dp4a_gfx12((int)w1.w, (int)x1.w, dp);
            acc[bt] = fmaf(wd * __half2float(X_sc[(size_t)bt * nb + b]), (float)dp, acc[bt]);
        }
    }
    #pragma unroll
    for (int bt = 0; bt < B_TOK; ++bt) {
        float s = wave32_sum(acc[bt]);
        if (lane == 0) {
            if constexpr (ADD_RES) Y[(size_t)bt * N + row] += s;
            else                   Y[(size_t)bt * N + row] = s;
        }
    }
}

// MEGA-FUSED Q + K + V projection in 1 launch (eliminates 72 WDDM kernel launches/token!)
template <int B_TOK>
__global__ void __launch_bounds__(128)
k_gemv_q8_0_soa_fused_qkv(
    const uint4* __restrict__ Wq_qs, const __half* __restrict__ Wq_sc,
    const uint4* __restrict__ Wk_qs, const __half* __restrict__ Wk_sc,
    const uint4* __restrict__ Wv_qs, const __half* __restrict__ Wv_sc,
    const uint4* __restrict__ X_qs,  const __half* __restrict__ X_sc,
    float* __restrict__ Q_out, float* __restrict__ K_out, float* __restrict__ V_out,
    int Nq, int Nk, int Nv, int K
) {
    int g_row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int total_N = Nq + Nk + Nv;
    if (g_row >= total_N) return;

    const uint4* W_qs;
    const __half* W_sc;
    float* Y;
    int row, N_this;
    if (g_row < Nq) {
        W_qs = Wq_qs; W_sc = Wq_sc; Y = Q_out; row = g_row; N_this = Nq;
    } else if (g_row < Nq + Nk) {
        W_qs = Wk_qs; W_sc = Wk_sc; Y = K_out; row = g_row - Nq; N_this = Nk;
    } else {
        W_qs = Wv_qs; W_sc = Wv_sc; Y = V_out; row = g_row - Nq - Nk; N_this = Nv;
    }

    int nb = K >> 5;
    const uint4* wr = W_qs + (size_t)row * nb * 2;
    const __half* sr = W_sc + (size_t)row * nb;

    float acc[B_TOK];
    #pragma unroll
    for (int bt = 0; bt < B_TOK; ++bt) acc[bt] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        uint4 w0 = wr[2 * b + 0];
        uint4 w1 = wr[2 * b + 1];
        float wd = __half2float(sr[b]);
        #pragma unroll
        for (int bt = 0; bt < B_TOK; ++bt) {
            uint4 x0 = X_qs[(size_t)bt * nb * 2 + 2 * b + 0];
            uint4 x1 = X_qs[(size_t)bt * nb * 2 + 2 * b + 1];
            int dp = 0;
            dp = dp4a_gfx12((int)w0.x, (int)x0.x, dp);
            dp = dp4a_gfx12((int)w0.y, (int)x0.y, dp);
            dp = dp4a_gfx12((int)w0.z, (int)x0.z, dp);
            dp = dp4a_gfx12((int)w0.w, (int)x0.w, dp);
            dp = dp4a_gfx12((int)w1.x, (int)x1.x, dp);
            dp = dp4a_gfx12((int)w1.y, (int)x1.y, dp);
            dp = dp4a_gfx12((int)w1.z, (int)x1.z, dp);
            dp = dp4a_gfx12((int)w1.w, (int)x1.w, dp);
            acc[bt] = fmaf(wd * __half2float(X_sc[(size_t)bt * nb + b]), (float)dp, acc[bt]);
        }
    }
    #pragma unroll
    for (int bt = 0; bt < B_TOK; ++bt) {
        float s = wave32_sum(acc[bt]);
        if (lane == 0) Y[(size_t)bt * N_this + row] = s;
    }
}

// MEGA-FUSED Gate + Up + SwiGLU + Inline Q8_0 Quantization!
// 1 block = 16 waves (512 threads), each wave handles 2 rows -> 32 rows/block = 1 Q8_0 block!
// Split Wg-then-Wu inner loops keep VGPRs <= 32 (max occupancy) and avoid dual-bank GDDR6 thrashing
// while 4 KiB X_qs stays 100% resident in L0 cache!
template <int B_TOK>
__global__ void __launch_bounds__(512)
k_gemv_q8_0_soa_fused_gate_up_swiglu_q8(
    const uint4* __restrict__ Wg_qs, const __half* __restrict__ Wg_sc,
    const uint4* __restrict__ Wu_qs, const __half* __restrict__ Wu_sc,
    const uint4* __restrict__ X_qs,  const __half* __restrict__ X_sc,
    uint4* __restrict__ out_qs,      // [B_TOK, N/32 * 2]
    __half* __restrict__ out_sc,     // [B_TOK, N/32]
    int N, int K
) {
    __shared__ float s_act[B_TOK][32];
    int blk32 = blockIdx.x;          // 0 .. N/32 - 1
    int wave = threadIdx.x >> 5;     // 0 .. 15
    int lane = threadIdx.x & 31;     // 0 .. 31
    int nb = K >> 5;
    int nb_out = N >> 5;

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int row = blk32 * 32 + wave * 2 + r;
        const uint4* wg_r = Wg_qs + (size_t)row * nb * 2;
        const __half* sg_r = Wg_sc + (size_t)row * nb;
        const uint4* wu_r = Wu_qs + (size_t)row * nb * 2;
        const __half* su_r = Wu_sc + (size_t)row * nb;

        float ag[B_TOK], au[B_TOK];
        #pragma unroll
        for (int bt = 0; bt < B_TOK; ++bt) { ag[bt] = 0.0f; au[bt] = 0.0f; }

        // Pass 1: Gate row (single contiguous GDDR6 stream!)
        for (int b = lane; b < nb; b += 32) {
            uint4 g0 = wg_r[2 * b + 0], g1 = wg_r[2 * b + 1];
            float gd = __half2float(sg_r[b]);
            #pragma unroll
            for (int bt = 0; bt < B_TOK; ++bt) {
                uint4 x0 = X_qs[(size_t)bt * nb * 2 + 2 * b + 0];
                uint4 x1 = X_qs[(size_t)bt * nb * 2 + 2 * b + 1];
                int dpg = 0;
                dpg = dp4a_gfx12((int)g0.x, (int)x0.x, dpg);
                dpg = dp4a_gfx12((int)g0.y, (int)x0.y, dpg);
                dpg = dp4a_gfx12((int)g0.z, (int)x0.z, dpg);
                dpg = dp4a_gfx12((int)g0.w, (int)x0.w, dpg);
                dpg = dp4a_gfx12((int)g1.x, (int)x1.x, dpg);
                dpg = dp4a_gfx12((int)g1.y, (int)x1.y, dpg);
                dpg = dp4a_gfx12((int)g1.z, (int)x1.z, dpg);
                dpg = dp4a_gfx12((int)g1.w, (int)x1.w, dpg);
                float xd = __half2float(X_sc[(size_t)bt * nb + b]);
                ag[bt] = fmaf(gd * xd, (float)dpg, ag[bt]);
            }
        }
        // Pass 2: Up row (single contiguous GDDR6 stream, X_qs hot in L0!)
        for (int b = lane; b < nb; b += 32) {
            uint4 u0 = wu_r[2 * b + 0], u1 = wu_r[2 * b + 1];
            float ud = __half2float(su_r[b]);
            #pragma unroll
            for (int bt = 0; bt < B_TOK; ++bt) {
                uint4 x0 = X_qs[(size_t)bt * nb * 2 + 2 * b + 0];
                uint4 x1 = X_qs[(size_t)bt * nb * 2 + 2 * b + 1];
                int dpu = 0;
                dpu = dp4a_gfx12((int)u0.x, (int)x0.x, dpu);
                dpu = dp4a_gfx12((int)u0.y, (int)x0.y, dpu);
                dpu = dp4a_gfx12((int)u0.z, (int)x0.z, dpu);
                dpu = dp4a_gfx12((int)u0.w, (int)x0.w, dpu);
                dpu = dp4a_gfx12((int)u1.x, (int)x1.x, dpu);
                dpu = dp4a_gfx12((int)u1.y, (int)x1.y, dpu);
                dpu = dp4a_gfx12((int)u1.z, (int)x1.z, dpu);
                dpu = dp4a_gfx12((int)u1.w, (int)x1.w, dpu);
                float xd = __half2float(X_sc[(size_t)bt * nb + b]);
                au[bt] = fmaf(ud * xd, (float)dpu, au[bt]);
            }
        }
        #pragma unroll
        for (int bt = 0; bt < B_TOK; ++bt) {
            float gv = wave32_sum(ag[bt]);
            float uv = wave32_sum(au[bt]);
            if (lane == 0) {
                float silu_g = gv / (1.0f + exp2f(-gv * 1.4426950408889634f));
                s_act[bt][wave * 2 + r] = silu_g * uv;
            }
        }
    }
    __syncthreads();

    // Wave 0 quantizes all B_TOK x 32-element blocks in registers -> writes Q8_0 SoA!
    if (wave == 0) {
        #pragma unroll
        for (int bt = 0; bt < B_TOK; ++bt) {
            float val = s_act[bt][lane];
            float amax = wave32_max(fabsf(val));
            float sc = amax / 127.0f;
            float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(val * inv_sc)));
            uint32_t b0 = (uint32_t)(uint8_t)(int8_t)q;
            uint32_t b1 = __shfl(b0, lane ^ 1, 32);
            uint32_t b2 = __shfl(b0, lane ^ 2, 32);
            uint32_t b3 = __shfl(b0, lane ^ 3, 32);
            uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            uint32_t w0 = __shfl(packed, 0,  32), w1 = __shfl(packed, 4,  32);
            uint32_t w2 = __shfl(packed, 8,  32), w3 = __shfl(packed, 12, 32);
            uint32_t w4 = __shfl(packed, 16, 32), w5 = __shfl(packed, 20, 32);
            uint32_t w6 = __shfl(packed, 24, 32), w7 = __shfl(packed, 28, 32);
            if (lane == 0) {
                out_sc[(size_t)bt * nb_out + blk32] = __float2half(sc);
                out_qs[(size_t)bt * nb_out * 2 + 2 * blk32 + 0] = make_uint4(w0, w1, w2, w3);
                out_qs[(size_t)bt * nb_out * 2 + 2 * blk32 + 1] = make_uint4(w4, w5, w6, w7);
            }
        }
    }
}

// ============================================================================
// 5. MEGA-FUSED Qwen3 QK-RMSNorm + NeoX RoPE + Contiguous [n_kv_heads, max_ctx, 128] KV Store
// ============================================================================
__global__ void __launch_bounds__(32)
k_qwen3_qk_norm_rope_kv_f16(
    float* __restrict__ Q,          // [B, n_q_heads * 128] (in-place norm + rope)
    const float* __restrict__ K,    // [B, n_kv_heads * 128]
    const float* __restrict__ V,    // [B, n_kv_heads * 128]
    const float* __restrict__ qw,   // [128]
    const float* __restrict__ kw,   // [128]
    __half* __restrict__ K_cache,   // [n_kv_heads, max_ctx, 128] (contiguous per KV head!)
    __half* __restrict__ V_cache,   // [n_kv_heads, max_ctx, 128]
    int pos0, int max_ctx, int n_q_heads, int n_kv_heads, float eps, float neg_log2_theta_over_64
) {
    int h = blockIdx.x;
    int bt = blockIdx.y;
    int lane = threadIdx.x; // 0..31 -> handles dims [lane, lane+32, lane+64, lane+96]
    int pos = pos0 + bt;

    float f0 = (float)pos * exp2f(neg_log2_theta_over_64 * (float)lane);
    float f1 = (float)pos * exp2f(neg_log2_theta_over_64 * (float)(lane + 32));
    float c0, s0, c1, s1;
    __sincosf(f0, &s0, &c0);
    __sincosf(f1, &s1, &c1);

    if (h < n_q_heads) {
        float* qh = Q + ((size_t)bt * n_q_heads + h) * 128;
        float v0 = qh[lane], v1 = qh[lane + 32], v2 = qh[lane + 64], v3 = qh[lane + 96];
        float sq = wave32_sum(v0*v0 + v1*v1 + v2*v2 + v3*v3);
        float irms = rsqrtf(sq / 128.0f + eps);
        v0 *= irms * qw[lane];      v1 *= irms * qw[lane + 32];
        v2 *= irms * qw[lane + 64]; v3 *= irms * qw[lane + 96];
        qh[lane]      = v0 * c0 - v2 * s0;
        qh[lane + 64] = v0 * s0 + v2 * c0;
        qh[lane + 32] = v1 * c1 - v3 * s1;
        qh[lane + 96] = v1 * s1 + v3 * c1;
    } else {
        int kvh = h - n_q_heads;
        if (kvh >= n_kv_heads) return;
        const float* kh = K + ((size_t)bt * n_kv_heads + kvh) * 128;
        const float* vh = V + ((size_t)bt * n_kv_heads + kvh) * 128;
        float v0 = kh[lane], v1 = kh[lane + 32], v2 = kh[lane + 64], v3 = kh[lane + 96];
        float sq = wave32_sum(v0*v0 + v1*v1 + v2*v2 + v3*v3);
        float irms = rsqrtf(sq / 128.0f + eps);
        v0 *= irms * kw[lane];      v1 *= irms * kw[lane + 32];
        v2 *= irms * kw[lane + 64]; v3 *= irms * kw[lane + 96];
        size_t kv_off = ((size_t)kvh * max_ctx + pos) * 128;
        __half* kc = K_cache + kv_off;
        __half* vc = V_cache + kv_off;
        kc[lane]      = __float2half(v0 * c0 - v2 * s0);
        kc[lane + 64] = __float2half(v0 * s0 + v2 * c0);
        kc[lane + 32] = __float2half(v1 * c1 - v3 * s1);
        kc[lane + 96] = __float2half(v1 * s1 + v3 * c1);
        vc[lane]      = __float2half(vh[lane]);
        vc[lane + 32] = __float2half(vh[lane + 32]);
        vc[lane + 64] = __float2half(vh[lane + 64]);
        vc[lane + 96] = __float2half(vh[lane + 96]);
    }
}

// ============================================================================
// 6. Wave32 GQA-Grouped Split-K FlashDecoding + Fused Q8_0 Output Quantization
//    Contiguous [n_kv_heads, max_ctx, 128] KV layout (256B sequential bursts!)
// ============================================================================
static constexpr float LOG2E_F = 1.44269504088896340736f;

__global__ void __launch_bounds__(256)
k_flash_decode_f16_stage1(
    const float* __restrict__ Q,        // [B, n_q_heads, 128]
    const __half* __restrict__ K_cache, // [n_kv_heads, max_ctx, 128]
    const __half* __restrict__ V_cache, // [n_kv_heads, max_ctx, 128]
    float* __restrict__ partial_O,      // [B, n_q_heads, n_splits, 128]
    float* __restrict__ partial_ml,     // [B, n_q_heads, n_splits, 2] {m_log2, l}
    int pos0, int max_ctx, int n_q_heads, int n_kv_heads, int n_splits, float scale
) {
    int kvh  = blockIdx.x;
    int sp   = blockIdx.y;
    int bt   = blockIdx.z;
    int lane = threadIdx.x; // 0..31 -> 4 contiguous dims: lane*4 .. lane*4+3!
    int gqa  = n_q_heads / n_kv_heads;
    int qh   = kvh * gqa + threadIdx.y;
    if (qh >= n_q_heads) return;

    int seq_len = pos0 + bt + 1;
    int chunk = (seq_len + n_splits - 1) / n_splits;
    int t_start = sp * chunk;
    int t_end   = min(seq_len, t_start + chunk);

    float4 q4 = *reinterpret_cast<const float4*>(Q + ((size_t)bt * n_q_heads + qh) * 128 + lane * 4);
    const float qs = scale * LOG2E_F;
    q4.x *= qs; q4.y *= qs; q4.z *= qs; q4.w *= qs;

    float m = -1e30f;
    float l = 0.0f;
    float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const __half* k_ptr = K_cache + ((size_t)kvh * max_ctx + t_start) * 128 + lane * 4;
    const __half* v_ptr = V_cache + ((size_t)kvh * max_ctx + t_start) * 128 + lane * 4;

    for (int t = t_start; t < t_end; ++t) {
        uint2 kpack = *reinterpret_cast<const uint2*>(k_ptr);
        uint2 vpack = *reinterpret_cast<const uint2*>(v_ptr);
        k_ptr += 128;
        v_ptr += 128;

        __half2 kh0 = *reinterpret_cast<const __half2*>(&kpack.x);
        __half2 kh1 = *reinterpret_cast<const __half2*>(&kpack.y);
        float2 kf0 = __half22float2(kh0);
        float2 kf1 = __half22float2(kh1);
        float dot = fmaf(q4.x, kf0.x, fmaf(q4.y, kf0.y, fmaf(q4.z, kf1.x, q4.w * kf1.y)));
        float score = wave32_sum(dot);

        float m_new = fmaxf(m, score);
        float alpha = exp2f(m - m_new);
        float p     = exp2f(score - m_new);
        l = fmaf(l, alpha, p);
        m = m_new;

        __half2 vh0 = *reinterpret_cast<const __half2*>(&vpack.x);
        __half2 vh1 = *reinterpret_cast<const __half2*>(&vpack.y);
        float2 vf0 = __half22float2(vh0);
        float2 vf1 = __half22float2(vh1);
        o.x = fmaf(o.x, alpha, p * vf0.x);
        o.y = fmaf(o.y, alpha, p * vf0.y);
        o.z = fmaf(o.z, alpha, p * vf1.x);
        o.w = fmaf(o.w, alpha, p * vf1.y);
    }

    size_t out_idx = (((size_t)bt * n_q_heads + qh) * n_splits + sp);
    *reinterpret_cast<float4*>(partial_O + out_idx * 128 + lane * 4) = o;
    if (lane == 0) {
        partial_ml[out_idx * 2 + 0] = m;
        partial_ml[out_idx * 2 + 1] = l;
    }
}

// Stage 2: Merge splits AND quantize 128-dim head output directly into 4 Q8_0 blocks (zero extra launch!)
__global__ void __launch_bounds__(256)
k_flash_decode_merge_to_q8_0(
    const float* __restrict__ partial_O,
    const float* __restrict__ partial_ml,
    uint4* __restrict__ out_qs,      // [B, (n_q_heads*128)/32 * 2]
    __half* __restrict__ out_sc,     // [B, (n_q_heads*128)/32]
    __half* __restrict__ out_f16,    // optional [B, n_q_heads*128]
    int n_q_heads, int n_kv_heads, int n_splits
) {
    int kvh  = blockIdx.x;
    int bt   = blockIdx.y;
    int lane = threadIdx.x;
    int gqa  = n_q_heads / n_kv_heads;
    int qh   = kvh * gqa + threadIdx.y;
    if (qh >= n_q_heads) return;
    size_t base = ((size_t)bt * n_q_heads + qh) * n_splits;

    float m_max = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        m_max = fmaxf(m_max, partial_ml[(base + sp) * 2 + 0]);
    }
    float l_tot = 0.0f;
    float4 o_tot = make_float4(0, 0, 0, 0);
    for (int sp = 0; sp < n_splits; ++sp) {
        float ms = partial_ml[(base + sp) * 2 + 0];
        float ls = partial_ml[(base + sp) * 2 + 1];
        if (ls <= 0.0f) continue;
        float w = exp2f(ms - m_max);
        l_tot += ls * w;
        float4 os = *reinterpret_cast<const float4*>(partial_O + (base + sp) * 128 + lane * 4);
        o_tot.x = fmaf(os.x, w, o_tot.x); o_tot.y = fmaf(os.y, w, o_tot.y);
        o_tot.z = fmaf(os.z, w, o_tot.z); o_tot.w = fmaf(os.w, w, o_tot.w);
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float v[4] = { o_tot.x * inv_l, o_tot.y * inv_l, o_tot.z * inv_l, o_tot.w * inv_l };

    if (out_f16) {
        __half* dst_h = out_f16 + ((size_t)bt * n_q_heads + qh) * 128 + lane * 4;
        dst_h[0] = __float2half(v[0]); dst_h[1] = __float2half(v[1]);
        dst_h[2] = __float2half(v[2]); dst_h[3] = __float2half(v[3]);
    }

    // 128 dims = 4 Q8_0 blocks of 32 dims!
    // Each 8 consecutive lanes hold 8 * 4 = 32 dims (1 Q8_0 block)!
    int sub_blk = lane >> 3; // 0..3
    int sub_lane = lane & 7; // 0..7
    float local_max = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    // Reduce max across 8 lanes (sub-group of 8!)
    local_max = fmaxf(local_max, __shfl_xor(local_max, 4, 32));
    local_max = fmaxf(local_max, __shfl_xor(local_max, 2, 32));
    local_max = fmaxf(local_max, __shfl_xor(local_max, 1, 32));

    float sc = local_max / 127.0f;
    float inv_sc = (local_max > 0.0f) ? (127.0f / local_max) : 0.0f;
    uint32_t qword = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q = max(-127, min(127, __float2int_rn(v[i] * inv_sc)));
        qword |= ((uint32_t)(uint8_t)(int8_t)q) << (i * 8);
    }
    int nb_total = n_q_heads * 4;
    int b_idx = qh * 4 + sub_blk;
    // Gather 8 uint32 words onto sub_lane == 0
    int base_lane = sub_blk * 8;
    uint32_t w0 = __shfl(qword, base_lane + 0, 32), w1 = __shfl(qword, base_lane + 1, 32);
    uint32_t w2 = __shfl(qword, base_lane + 2, 32), w3 = __shfl(qword, base_lane + 3, 32);
    uint32_t w4 = __shfl(qword, base_lane + 4, 32), w5 = __shfl(qword, base_lane + 5, 32);
    uint32_t w6 = __shfl(qword, base_lane + 6, 32), w7 = __shfl(qword, base_lane + 7, 32);
    if (sub_lane == 0) {
        out_sc[(size_t)bt * nb_total + b_idx] = __float2half(sc);
        out_qs[(size_t)bt * nb_total * 2 + 2 * b_idx + 0] = make_uint4(w0, w1, w2, w3);
        out_qs[(size_t)bt * nb_total * 2 + 2 * b_idx + 1] = make_uint4(w4, w5, w6, w7);
    }
}

// ============================================================================
// 7. Prefill Helpers: SwiGLU FP16->FP16 & Residual Add FP16->FP32
// ============================================================================
__global__ void k_f16_to_f32_add(const __half* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += __half2float(src[i]);
}

__global__ void k_f16_to_f32_copy(const __half* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

__global__ void k_swiglu_f16(const __half* __restrict__ gate, const __half* __restrict__ up, __half* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = __half2float(gate[i]);
        float u = __half2float(up[i]);
        out[i] = __float2half((g / (1.0f + expf(-g))) * u);
    }
}

// ============================================================================
// 8. GPU-Resident Argmax (2-stage reduction over vocab up to 256K -> zero logit D2H!)
// ============================================================================
__global__ void __launch_bounds__(256)
k_argmax_stage1(const float* __restrict__ logits, float* __restrict__ blk_val, int32_t* __restrict__ blk_idx, int vocab) {
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    int tid = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    int start = blockIdx.x * 1024 + tid;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int k = 0; k < 4; ++k) {
        int idx = start + k * 256;
        if (idx < vocab) {
            float v = logits[idx];
            if (v > best_v) { best_v = v; best_i = idx; }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(best_v, off, 32);
        int32_t oi = __shfl_xor(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_v[wave] = best_v; s_i[wave] = best_i; }
    __syncthreads();
    if (wave == 0) {
        float bv = (lane < 8) ? s_v[lane] : -1e30f;
        int32_t bi = (lane < 8) ? s_i[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor(bv, off, 32);
            int32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { blk_val[blockIdx.x] = bv; blk_idx[blockIdx.x] = bi; }
    }
}

__global__ void __launch_bounds__(256)
k_argmax_stage2(const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx, int n_blocks, int32_t* __restrict__ out_tok) {
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    int tid = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    float best_v = -1e30f;
    int32_t best_i = 0;
    for (int i = tid; i < n_blocks; i += 256) {
        float v = blk_val[i];
        int32_t idx = blk_idx[i];
        if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor(best_v, off, 32);
        int32_t oi = __shfl_xor(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_v[wave] = best_v; s_i[wave] = best_i; }
    __syncthreads();
    if (wave == 0) {
        float bv = (lane < 8) ? s_v[lane] : -1e30f;
        int32_t bi = (lane < 8) ? s_i[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor(bv, off, 32);
            int32_t oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) out_tok[0] = bi;
    }
}

// ============================================================================
// C-linkage launcher wrappers called from C++20 engine
// ============================================================================
extern "C" {

void launch_repack_q8_0_to_soa(const void* src, void* dst_qs, void* dst_sc, size_t n_blocks, hipStream_t st) {
    dim3 grid((unsigned)((n_blocks + 255) / 256));
    hipLaunchKernelGGL(k_repack_q8_0_to_soa, grid, dim3(256), 0, st,
                       (const raw_block_q8_0*)src, (uint4*)dst_qs, (__half*)dst_sc, n_blocks);
}

void launch_dequant_q8_0_soa_to_f16(const void* W_qs, const void* W_sc, void* dst_f16, size_t n_blocks, hipStream_t st) {
    dim3 grid((unsigned)((n_blocks + 255) / 256));
    hipLaunchKernelGGL(k_dequant_q8_0_soa_to_f16, grid, dim3(256), 0, st,
                       (const uint4*)W_qs, (const __half*)W_sc, (__half*)dst_f16, n_blocks);
}

void launch_embed_q8_0_soa(const void* emb_qs, const void* emb_sc, const int32_t* toks, float* out, int B, int d, hipStream_t st) {
    int nb = d >> 5;
    dim3 grid((nb + 255) / 256, B);
    hipLaunchKernelGGL(k_embed_q8_0_soa, grid, dim3(256), 0, st,
                       (const uint4*)emb_qs, (const __half*)emb_sc, toks, out, B, d);
}

void launch_rmsnorm_quant_q8_0(const float* x, const float* w, void* out_qs, void* out_sc, void* out_f16, float* out_f32, int B, int d, float eps, hipStream_t st) {
    if (out_f16) {
        hipLaunchKernelGGL(k_rmsnorm_quant_q8_0<true>, dim3(B), dim3(256), 0, st,
                           x, w, (uint4*)out_qs, (__half*)out_sc, (__half*)out_f16, out_f32, d, eps);
    } else {
        hipLaunchKernelGGL(k_rmsnorm_quant_q8_0<false>, dim3(B), dim3(256), 0, st,
                           x, w, (uint4*)out_qs, (__half*)out_sc, nullptr, out_f32, d, eps);
    }
}

void launch_gemv_q8_0_soa(const void* W_qs, const void* W_sc, const void* X_qs, const void* X_sc, float* Y, int B, int N, int K, bool add_res, hipStream_t st) {
    if (B == 1) {
        dim3 grid((N + 7) / 8);
        if (add_res) hipLaunchKernelGGL((k_gemv_q8_0_soa_b1_2row<true>),  grid, dim3(128), 0, st, (const uint4*)W_qs, (const __half*)W_sc, (const uint4*)X_qs, (const __half*)X_sc, Y, N, K);
        else         hipLaunchKernelGGL((k_gemv_q8_0_soa_b1_2row<false>), grid, dim3(128), 0, st, (const uint4*)W_qs, (const __half*)W_sc, (const uint4*)X_qs, (const __half*)X_sc, Y, N, K);
        return;
    }
    dim3 grid((N + 3) / 4);
    auto dispatch = [&](auto b_tag) {
        constexpr int BC = decltype(b_tag)::value;
        if (add_res) hipLaunchKernelGGL((k_gemv_q8_0_soa<BC, true>),  grid, dim3(128), 0, st, (const uint4*)W_qs, (const __half*)W_sc, (const uint4*)X_qs, (const __half*)X_sc, Y, N, K);
        else         hipLaunchKernelGGL((k_gemv_q8_0_soa<BC, false>), grid, dim3(128), 0, st, (const uint4*)W_qs, (const __half*)W_sc, (const uint4*)X_qs, (const __half*)X_sc, Y, N, K);
    };
    if (B == 2)      dispatch(std::integral_constant<int, 2>{});
    else if (B == 4) dispatch(std::integral_constant<int, 4>{});
    else if (B == 8) dispatch(std::integral_constant<int, 8>{});
    else {
        int nb = K >> 5;
        for (int bt = 0; bt < B; ++bt) {
            launch_gemv_q8_0_soa(W_qs, W_sc, (const uint4*)X_qs + (size_t)bt * nb * 2, (const __half*)X_sc + (size_t)bt * nb,
                                 Y + (size_t)bt * N, 1, N, K, add_res, st);
        }
    }
}

void launch_gemv_q8_0_soa_fused_qkv(
    const void* Wq_qs, const void* Wq_sc, const void* Wk_qs, const void* Wk_sc, const void* Wv_qs, const void* Wv_sc,
    const void* X_qs, const void* X_sc, float* Q, float* K_out, float* V_out, int B, int Nq, int Nk, int Nv, int K, hipStream_t st
) {
    dim3 grid((Nq + Nk + Nv + 3) / 4);
    if (B == 1)      hipLaunchKernelGGL(k_gemv_q8_0_soa_fused_qkv<1>, grid, dim3(128), 0, st, (const uint4*)Wq_qs, (const __half*)Wq_sc, (const uint4*)Wk_qs, (const __half*)Wk_sc, (const uint4*)Wv_qs, (const __half*)Wv_sc, (const uint4*)X_qs, (const __half*)X_sc, Q, K_out, V_out, Nq, Nk, Nv, K);
    else if (B == 2) hipLaunchKernelGGL(k_gemv_q8_0_soa_fused_qkv<2>, grid, dim3(128), 0, st, (const uint4*)Wq_qs, (const __half*)Wq_sc, (const uint4*)Wk_qs, (const __half*)Wk_sc, (const uint4*)Wv_qs, (const __half*)Wv_sc, (const uint4*)X_qs, (const __half*)X_sc, Q, K_out, V_out, Nq, Nk, Nv, K);
    else if (B == 4) hipLaunchKernelGGL(k_gemv_q8_0_soa_fused_qkv<4>, grid, dim3(128), 0, st, (const uint4*)Wq_qs, (const __half*)Wq_sc, (const uint4*)Wk_qs, (const __half*)Wk_sc, (const uint4*)Wv_qs, (const __half*)Wv_sc, (const uint4*)X_qs, (const __half*)X_sc, Q, K_out, V_out, Nq, Nk, Nv, K);
    else if (B == 8) hipLaunchKernelGGL(k_gemv_q8_0_soa_fused_qkv<8>, grid, dim3(128), 0, st, (const uint4*)Wq_qs, (const __half*)Wq_sc, (const uint4*)Wk_qs, (const __half*)Wk_sc, (const uint4*)Wv_qs, (const __half*)Wv_sc, (const uint4*)X_qs, (const __half*)X_sc, Q, K_out, V_out, Nq, Nk, Nv, K);
    else {
        int nb = K >> 5;
        for (int bt = 0; bt < B; ++bt) {
            launch_gemv_q8_0_soa_fused_qkv(Wq_qs, Wq_sc, Wk_qs, Wk_sc, Wv_qs, Wv_sc,
                (const uint4*)X_qs + (size_t)bt * nb * 2, (const __half*)X_sc + (size_t)bt * nb,
                Q + (size_t)bt * Nq, K_out + (size_t)bt * Nk, V_out + (size_t)bt * Nv, 1, Nq, Nk, Nv, K, st);
        }
    }
}

void launch_gemv_q8_0_soa_fused_gate_up_swiglu_q8(
    const void* Wg_qs, const void* Wg_sc, const void* Wu_qs, const void* Wu_sc,
    const void* X_qs, const void* X_sc, void* out_qs, void* out_sc, int B, int N, int K, hipStream_t st
) {
    dim3 grid(N / 32);
    if (B == 1)      hipLaunchKernelGGL(k_gemv_q8_0_soa_fused_gate_up_swiglu_q8<1>, grid, dim3(512), 0, st, (const uint4*)Wg_qs, (const __half*)Wg_sc, (const uint4*)Wu_qs, (const __half*)Wu_sc, (const uint4*)X_qs, (const __half*)X_sc, (uint4*)out_qs, (__half*)out_sc, N, K);
    else if (B == 2) hipLaunchKernelGGL(k_gemv_q8_0_soa_fused_gate_up_swiglu_q8<2>, grid, dim3(512), 0, st, (const uint4*)Wg_qs, (const __half*)Wg_sc, (const uint4*)Wu_qs, (const __half*)Wu_sc, (const uint4*)X_qs, (const __half*)X_sc, (uint4*)out_qs, (__half*)out_sc, N, K);
    else if (B == 4) hipLaunchKernelGGL(k_gemv_q8_0_soa_fused_gate_up_swiglu_q8<4>, grid, dim3(512), 0, st, (const uint4*)Wg_qs, (const __half*)Wg_sc, (const uint4*)Wu_qs, (const __half*)Wu_sc, (const uint4*)X_qs, (const __half*)X_sc, (uint4*)out_qs, (__half*)out_sc, N, K);
    else if (B == 8) hipLaunchKernelGGL(k_gemv_q8_0_soa_fused_gate_up_swiglu_q8<8>, grid, dim3(512), 0, st, (const uint4*)Wg_qs, (const __half*)Wg_sc, (const uint4*)Wu_qs, (const __half*)Wu_sc, (const uint4*)X_qs, (const __half*)X_sc, (uint4*)out_qs, (__half*)out_sc, N, K);
    else {
        int nb = K >> 5, nb_out = N >> 5;
        for (int bt = 0; bt < B; ++bt) {
            launch_gemv_q8_0_soa_fused_gate_up_swiglu_q8(Wg_qs, Wg_sc, Wu_qs, Wu_sc,
                (const uint4*)X_qs + (size_t)bt * nb * 2, (const __half*)X_sc + (size_t)bt * nb,
                (uint4*)out_qs + (size_t)bt * nb_out * 2, (__half*)out_sc + (size_t)bt * nb_out, 1, N, K, st);
        }
    }
}

void launch_qwen3_qk_norm_rope_kv_f16(
    float* Q, const float* K, const float* V, const float* qw, const float* kw,
    void* K_cache, void* V_cache, int pos0, int max_ctx, int B, int n_q_heads, int n_kv_heads, float eps, float theta, hipStream_t st
) {
    dim3 grid(n_q_heads + n_kv_heads, B);
    float neg_log2_theta_over_64 = -log2f(theta) / 64.0f;
    hipLaunchKernelGGL(k_qwen3_qk_norm_rope_kv_f16, grid, dim3(32), 0, st,
                       Q, K, V, qw, kw, (__half*)K_cache, (__half*)V_cache, pos0, max_ctx, n_q_heads, n_kv_heads, eps, neg_log2_theta_over_64);
}

void launch_flash_decode_f16_to_q8_0(
    const float* Q, const void* K_cache, const void* V_cache,
    float* partial_O, float* partial_ml, void* out_qs, void* out_sc, void* out_f16,
    int pos0, int max_ctx, int B, int n_q_heads, int n_kv_heads, int n_splits, float scale, hipStream_t st
) {
    int gqa = n_q_heads / n_kv_heads;
    hipLaunchKernelGGL(k_flash_decode_f16_stage1, dim3(n_kv_heads, n_splits, B), dim3(32, gqa), 0, st,
                       Q, (const __half*)K_cache, (const __half*)V_cache, partial_O, partial_ml,
                       pos0, max_ctx, n_q_heads, n_kv_heads, n_splits, scale);
    hipLaunchKernelGGL(k_flash_decode_merge_to_q8_0, dim3(n_kv_heads, B), dim3(32, gqa), 0, st,
                       partial_O, partial_ml, (uint4*)out_qs, (__half*)out_sc, (__half*)out_f16, n_q_heads, n_kv_heads, n_splits);
}

void launch_f16_to_f32_add(const void* src, float* dst, size_t n, hipStream_t st) {
    hipLaunchKernelGGL(k_f16_to_f32_add, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, (const __half*)src, dst, n);
}
void launch_f16_to_f32_copy(const void* src, float* dst, size_t n, hipStream_t st) {
    hipLaunchKernelGGL(k_f16_to_f32_copy, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, (const __half*)src, dst, n);
}
void launch_swiglu_f16(const void* gate, const void* up, void* out, size_t n, hipStream_t st) {
    hipLaunchKernelGGL(k_swiglu_f16, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, (const __half*)gate, (const __half*)up, (__half*)out, n);
}

void launch_argmax(const float* logits, float* blk_val, int32_t* blk_idx, int32_t* out_tok, int vocab, hipStream_t st) {
    int nb = (vocab + 1023) / 1024;
    hipLaunchKernelGGL(k_argmax_stage1, dim3(nb), dim3(256), 0, st, logits, blk_val, blk_idx, vocab);
    hipLaunchKernelGGL(k_argmax_stage2, dim3(1), dim3(256), 0, st, blk_val, blk_idx, nb, out_tok);
}

} // extern "C"
} // namespace squid
