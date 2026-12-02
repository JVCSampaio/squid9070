// SQUID9070 — Precision Same-Session GPU Microbenchmark for llama.cpp b11829 PR #1 & PR #2
// Eliminates Windows P-state / DWM / model-load jitter by alternating Stock vs Candidate
// on the exact same warmed-up GPU with hipEventElapsedTime (50 reps, median + IQR).
//
// Benchmarks:
//   1. PR #1: IQ3_S & IQ2_XXS MMVQ inner-loop (Stock b11829 SWAR __vcmpne4+__vsub4 vs
//             L0 Sign LUT vs Pure-Register SWAR carry-free negation) on real GDDR6 matrix (N=16384, K=5120)
//   2. PR #2: b11829 gated_delta_net_cuda<128, false, false, 4> (Stock strided scalar vs
//             coalesced float4) at H=48 (27B), H=32 (MoE), H=16 (4B), n_tokens=1 and n_tokens=64.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <vector>

#include "iq_tables_ref.cuh"

static __constant__ uint32_t d_iq3s_grid[512];
static __constant__ uint64_t d_iq2xxs_grid[256];
static __constant__ uint8_t  d_ksigns_iq2xs[128] = {
    0,129,130,3,132,5,6,135,136,9,10,139,12,141,142,15,
    144,17,18,147,20,149,150,23,24,153,154,27,156,29,30,159,
    160,33,34,163,36,165,166,39,40,169,170,43,172,45,46,175,
    48,177,178,51,180,53,54,183,184,57,58,187,60,189,190,63,
    192,65,66,195,68,197,198,71,72,201,202,75,204,77,78,207,
    80,209,210,83,212,85,86,215,216,89,90,219,92,221,222,95,
    96,225,226,99,228,101,102,231,232,105,106,235,108,237,238,111,
    240,113,114,243,116,245,246,119,120,249,250,123,252,125,126,255
};
static __constant__ uint32_t d_sign_mask16[16] = {
    0x00000000u, 0x000000FFu, 0x0000FF00u, 0x0000FFFFu,
    0x00FF0000u, 0x00FF00FFu, 0x00FFFF00u, 0x00FFFFFFu,
    0xFF000000u, 0xFF0000FFu, 0xFF00FF00u, 0xFF00FFFFu,
    0xFFFF0000u, 0xFFFF00FFu, 0xFFFFFF00u, 0xFFFFFFFFu
};

// ===== Exact Stock b11829 vendors/hip.h helpers =====
static __device__ __forceinline__ int b11829_vsub4(const int a, const int b) {
    const unsigned int a_large = a | 0x80808080u;
    const unsigned int b_small = b & 0x7f7f7f7fu;
    const unsigned int result_low_7bits = a_large - b_small;
    const unsigned int should_flip_high_1bit = (a ^ ~b) & 0x80808080u;
    return (int)(result_low_7bits ^ should_flip_high_1bit);
}

static __device__ __forceinline__ unsigned int b11829_vcmpne4(unsigned int a, unsigned int b) {
    const unsigned int x = a ^ b;
    const unsigned int ne_low_7bits = ((x & 0x7f7f7f7fu) + 0x7f7f7f7fu) & 0x80808080u;
    const unsigned int ne_high_1bit = x & 0x80808080u;
    const unsigned int ne_any_bit = ne_low_7bits | ne_high_1bit;
    return (ne_any_bit >> 7) * 0xffu;
}

static __device__ __forceinline__ uint32_t b11829_unpack_ksigns(uint8_t v) {
    return (uint32_t)d_ksigns_iq2xs[v & 127] * 0x01010101u;
}

// ===== PR #1 v1 (L0 LUT) =====
static __device__ __forceinline__ int pr1_lut_apply(uint32_t gw, uint32_t nib) {
    const uint32_t m = d_sign_mask16[nib & 0x0Fu];
    return (int)((gw ^ m) + (m & 0x01010101u));
}

// ===== PR #1 v2 (Pure-register SWAR carry-free, 0 VMEM loads) =====
static __device__ __forceinline__ uint32_t pr1_swar_unpack_ksigns_rep(uint8_t v) {
    const uint32_t sb = (uint32_t)v ^ ((__popc((uint32_t)v) & 1u) << 7);
    return sb * 0x01010101u;
}

static __device__ __forceinline__ int pr1_swar_apply(uint32_t gw, uint32_t srep, uint32_t bit_mask) {
    const uint32_t nz = ((srep & bit_mask) + 0x7F7F7F7Fu) & 0x80808080u;
    const uint32_t m1 = nz >> 7;
    const uint32_t m  = nz | (nz - m1);
    return (int)((gw ^ m) + m1);
}

static __device__ __forceinline__ int dp4a(int a, int b, int c) {
#if defined(__GFX11__) || defined(__GFX12__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    return __builtin_amdgcn_sdot4(a, b, c, false);
#endif
}

struct __attribute__((packed)) block_iq3_s_t {
    __half d;
    uint8_t qs[64];
    uint8_t qh[8];
    uint8_t signs[32];
    uint8_t scales[4];
}; // 110 bytes / 256 weights

struct __attribute__((packed)) block_iq2_xxs_t {
    __half d;
    uint16_t qs[32];
}; // 66 bytes / 256 weights

struct block_q8_1_t {
    __half2 ds;
    int32_t qs[8];
};

// MODE: 0 = b11829 Stock, 1 = PR1 L0-LUT, 2 = PR1 Pure-Register SWAR
template <int MODE>
__global__ void __launch_bounds__(256)
k_gemv_iq3_s(const block_iq3_s_t* __restrict__ W, const block_q8_1_t* __restrict__ X, float* __restrict__ Y, int N, int nb) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= N) return;

    const block_iq3_s_t* row_ptr = W + (size_t)row * nb;
    float acc = 0.0f;
    // Mirror llama.cpp MMVQ: 1 lane handles 1 super-block sub-chunk (iqs = 0,2,4,6,8,10,12,14 -> 8 lanes per block)
    const int iqs = (lane & 7) * 2;
    for (int b = (lane >> 3); b < nb; b += 4) {
        const block_iq3_s_t* bq3 = row_ptr + b;
        uint32_t q0, q1, sp;
        memcpy(&q0, bq3->qs + iqs * 2, 4);
        memcpy(&q1, bq3->qs + iqs * 2 + 4, 4);
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&q0);
        const uint8_t* qs_hi = reinterpret_cast<const uint8_t*>(&q1);
        const int qh = bq3->qh[iqs / 2];
        memcpy(&sp, bq3->signs + (iqs / 2) * 4, 4);
        const uint8_t* s8 = reinterpret_cast<const uint8_t*>(&sp);
        const block_q8_1_t* bx = X + b * 8 + (iqs / 2);

        int sumi = 0;
        #pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            uint8_t b0 = (l0 < 4) ? qs[l0 + 0] : qs_hi[l0 - 4];
            uint8_t b1 = (l0 < 4) ? qs[l0 + 1] : qs_hi[l0 - 3];
            uint32_t g0 = d_iq3s_grid[b0 | ((qh << (8 - l0)) & 0x100)];
            uint32_t g1 = d_iq3s_grid[b1 | ((qh << (7 - l0)) & 0x100)];
            int gl, gh;
            if constexpr (MODE == 0) {
                int s0 = b11829_vcmpne4(((s8[l0/2] & 0x03) << 7) | ((s8[l0/2] & 0x0C) << 21), 0);
                int s1 = b11829_vcmpne4(((s8[l0/2] & 0x30) << 3) | ((s8[l0/2] & 0xC0) << 17), 0);
                gl = b11829_vsub4((int)g0 ^ s0, s0);
                gh = b11829_vsub4((int)g1 ^ s1, s1);
            } else if constexpr (MODE == 1) {
                uint32_t sb = s8[l0/2];
                gl = pr1_lut_apply(g0, sb);
                gh = pr1_lut_apply(g1, sb >> 4);
            } else {
                uint32_t srep = (uint32_t)s8[l0/2] * 0x01010101u;
                gl = pr1_swar_apply(g0, srep, 0x08040201u);
                gh = pr1_swar_apply(g1, srep, 0x80402010u);
            }
            sumi = dp4a(gl, bx->qs[l0 + 0], sumi);
            sumi = dp4a(gh, bx->qs[l0 + 1], sumi);
        }
        sumi *= 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 4)) & 0x0F);
        acc += __half2float(bq3->d) * __low2float(bx->ds) * (float)sumi;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) Y[row] = acc;
}

template <int MODE>
__global__ void __launch_bounds__(256)
k_gemv_iq2_xxs(const block_iq2_xxs_t* __restrict__ W, const block_q8_1_t* __restrict__ X, float* __restrict__ Y, int N, int nb) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= N) return;

    const block_iq2_xxs_t* row_ptr = W + (size_t)row * nb;
    float acc = 0.0f;
    const int iqs = (lane & 7) * 2;
    for (int b = (lane >> 3); b < nb; b += 4) {
        const block_iq2_xxs_t* bq2 = row_ptr + b;
        uint32_t q2, aux32;
        memcpy(&q2,    bq2->qs + iqs * 2, 4);
        memcpy(&aux32, bq2->qs + (iqs + 1) * 2, 4);
        const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(&q2);
        const block_q8_1_t* bx = X + b * 8 + (iqs / 2);

        int sumi = 0;
        #pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            uint64_t gp64 = d_iq2xxs_grid[aux8[k0 / 2]];
            uint32_t g0 = (uint32_t)gp64;
            uint32_t g1 = (uint32_t)(gp64 >> 32);
            int gl, gh;
            if constexpr (MODE == 0) {
                uint32_t signs = b11829_unpack_ksigns((uint8_t)(aux32 >> (7 * k0 / 2)));
                int s0 = b11829_vcmpne4(signs & 0x08040201u, 0);
                int s1 = b11829_vcmpne4(signs & 0x80402010u, 0);
                gl = b11829_vsub4((int)g0 ^ s0, s0);
                gh = b11829_vsub4((int)g1 ^ s1, s1);
            } else if constexpr (MODE == 1) {
                uint8_t v = (uint8_t)(aux32 >> (7 * k0 / 2));
                uint32_t sb = (uint32_t)v ^ ((__popc((uint32_t)v) & 1u) << 7);
                gl = pr1_lut_apply(g0, sb);
                gh = pr1_lut_apply(g1, sb >> 4);
            } else {
                uint32_t srep = pr1_swar_unpack_ksigns_rep((uint8_t)(aux32 >> (7 * k0 / 2)));
                gl = pr1_swar_apply(g0, srep, 0x08040201u);
                gh = pr1_swar_apply(g1, srep, 0x80402010u);
            }
            sumi = dp4a(gl, bx->qs[k0 + 0], sumi);
            sumi = dp4a(gh, bx->qs[k0 + 1], sumi);
        }
        int ls = (aux32 >> 27) | 1;
        sumi = sumi * ls / 8;
        acc += __half2float(bq2->d) * __low2float(bx->ds) * (float)sumi;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) Y[row] = acc;
}

// ===== PR #2: Exact b11829 gated_delta_net_cuda<128, false, false, 4> =====
template <int lanes_per_col>
static __device__ __forceinline__ float wsum_seg(float x) {
    for (int off = lanes_per_col / 2; off > 0; off >>= 1) x += __shfl_xor(x, off, 32);
    return x;
}

template <bool USE_VEC4>
__global__ void __launch_bounds__(128, 2)
k_b11829_gdn_128(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ g, const float* __restrict__ beta,
    const float* __restrict__ curr_state, float* __restrict__ dst, float* __restrict__ state,
    int H, int n_tokens)
{
    constexpr int S_v = 128;
    constexpr int cols_per_warp = 4;
    constexpr int lanes_per_col = 32 / cols_per_warp; // 8
    constexpr int rows_per_lane = S_v / lanes_per_col; // 16
    constexpr int n_vec4 = rows_per_lane / 4; // 4

    const int h_idx = blockIdx.x;
    const int lane = threadIdx.x;
    const int col_in_warp = lane / lanes_per_col;
    const int lane_in_col = lane - col_in_warp * lanes_per_col;
    const int col = (blockIdx.z * blockDim.y + threadIdx.y) * cols_per_warp + col_in_warp;

    const int64_t off_s = (int64_t)h_idx * S_v * S_v;
    state += off_s;
    curr_state += off_s + col * S_v;
    dst += (int64_t)h_idx * S_v;

    float s_shard[rows_per_lane];
    if constexpr (USE_VEC4) {
        #pragma unroll
        for (int iv = 0; iv < n_vec4; ++iv) {
            int idx4 = (iv * lanes_per_col + lane_in_col) * 4;
            float4 sv = *reinterpret_cast<const float4*>(curr_state + idx4);
            s_shard[iv*4+0] = sv.x; s_shard[iv*4+1] = sv.y; s_shard[iv*4+2] = sv.z; s_shard[iv*4+3] = sv.w;
        }
    } else {
        #pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            s_shard[r] = curr_state[r * lanes_per_col + lane_in_col];
        }
    }

    for (int t = 0; t < n_tokens; ++t) {
        const float* qt = q + (t * H + h_idx) * S_v;
        const float* kt = k + (t * H + h_idx) * S_v;
        const float* vt = v + (t * H + h_idx) * S_v;
        float g_val = expf(g[t * H + h_idx]);
        float beta_val = beta[t * H + h_idx];
        float kr[rows_per_lane], qr[rows_per_lane];
        if constexpr (USE_VEC4) {
            #pragma unroll
            for (int iv = 0; iv < n_vec4; ++iv) {
                int idx4 = (iv * lanes_per_col + lane_in_col) * 4;
                float4 kv = *reinterpret_cast<const float4*>(kt + idx4);
                float4 qv = *reinterpret_cast<const float4*>(qt + idx4);
                kr[iv*4+0] = kv.x; kr[iv*4+1] = kv.y; kr[iv*4+2] = kv.z; kr[iv*4+3] = kv.w;
                qr[iv*4+0] = qv.x; qr[iv*4+1] = qv.y; qr[iv*4+2] = qv.z; qr[iv*4+3] = qv.w;
            }
        } else {
            #pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                int i = r * lanes_per_col + lane_in_col;
                kr[r] = kt[i]; qr[r] = qt[i];
            }
        }
        float kv_shard = 0.0f;
        #pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) kv_shard += s_shard[r] * kr[r];
        float kv_col = wsum_seg<lanes_per_col>(kv_shard);
        float delta_col = (vt[col] - g_val * kv_col) * beta_val;
        float attn_p = 0.0f;
        #pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            s_shard[r] = g_val * s_shard[r] + kr[r] * delta_col;
            attn_p += s_shard[r] * qr[r];
        }
        float attn_col = wsum_seg<lanes_per_col>(attn_p);
        if (lane_in_col == 0) dst[col] = attn_col * (1.0f / sqrtf(128.0f));
        dst += S_v * H;
    }

    if constexpr (USE_VEC4) {
        #pragma unroll
        for (int iv = 0; iv < n_vec4; ++iv) {
            int idx4 = (iv * lanes_per_col + lane_in_col) * 4;
            *reinterpret_cast<float4*>(state + col * S_v + idx4) =
                make_float4(s_shard[iv*4+0], s_shard[iv*4+1], s_shard[iv*4+2], s_shard[iv*4+3]);
        }
    } else {
        #pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            state[col * S_v + r * lanes_per_col + lane_in_col] = s_shard[r];
        }
    }
}

static float median_ms(std::vector<float>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main() {
    (void)hipMemcpyToSymbol(HIP_SYMBOL(d_iq3s_grid), h_iq3s_grid, sizeof(h_iq3s_grid));
    (void)hipMemcpyToSymbol(HIP_SYMBOL(d_iq2xxs_grid), h_iq2xxs_grid, sizeof(h_iq2xxs_grid));

    hipEvent_t e0, e1;
    (void)hipEventCreate(&e0);
    (void)hipEventCreate(&e1);

    // 1. IQ3_S & IQ2_XXS GDDR6 GEMV (N=16384, K=5120 -> 360 MB IQ3_S / 216 MB IQ2_XXS, 100% GDDR6!)
    const int N = 16384, K = 5120, nb = K / 256;
    const size_t bytes_iq3s = (size_t)N * nb * sizeof(block_iq3_s_t);
    const size_t bytes_iq2x = (size_t)N * nb * sizeof(block_iq2_xxs_t);
    block_iq3_s_t* d_w3 = nullptr;
    block_iq2_xxs_t* d_w2 = nullptr;
    block_q8_1_t* d_x = nullptr;
    float *d_y0 = nullptr, *d_y1 = nullptr, *d_y2 = nullptr;
    (void)hipMalloc(&d_w3, bytes_iq3s);
    (void)hipMalloc(&d_w2, bytes_iq2x);
    (void)hipMalloc(&d_x, nb * 8 * sizeof(block_q8_1_t));
    (void)hipMalloc(&d_y0, N * sizeof(float));
    (void)hipMalloc(&d_y1, N * sizeof(float));
    (void)hipMalloc(&d_y2, N * sizeof(float));
    (void)hipMemset(d_w3, 0x5A, bytes_iq3s);
    (void)hipMemset(d_w2, 0x3C, bytes_iq2x);
    (void)hipMemset(d_x,  0x11, nb * 8 * sizeof(block_q8_1_t));

    // Warmup
    for (int i = 0; i < 10; ++i) {
        k_gemv_iq3_s<0><<<N / 8, 256>>>(d_w3, d_x, d_y0, N, nb);
        k_gemv_iq3_s<2><<<N / 8, 256>>>(d_w3, d_x, d_y2, N, nb);
    }
    (void)hipDeviceSynchronize();

    auto bench_iq3s = [&]() {
        const int R = 40;
        std::vector<float> t0(R), t1(R), t2(R);
        for (int i = 0; i < R; ++i) {
            (void)hipEventRecord(e0); k_gemv_iq3_s<0><<<N / 8, 256>>>(d_w3, d_x, d_y0, N, nb); (void)hipEventRecord(e1); (void)hipEventSynchronize(e1); (void)hipEventElapsedTime(&t0[i], e0, e1);
            (void)hipEventRecord(e0); k_gemv_iq3_s<1><<<N / 8, 256>>>(d_w3, d_x, d_y1, N, nb); (void)hipEventRecord(e1); (void)hipEventSynchronize(e1); (void)hipEventElapsedTime(&t1[i], e0, e1);
            (void)hipEventRecord(e0); k_gemv_iq3_s<2><<<N / 8, 256>>>(d_w3, d_x, d_y2, N, nb); (void)hipEventRecord(e1); (void)hipEventSynchronize(e1); (void)hipEventElapsedTime(&t2[i], e0, e1);
        }
        float m0 = median_ms(t0), m1 = median_ms(t1), m2 = median_ms(t2);
        double gb = bytes_iq3s / 1e9;
        printf("[PR1 IQ3_S   16384x5120] b11829_stock=%.4f ms (%5.1f GB/s) | L0_LUT=%.4f ms (%5.1f GB/s, %+5.2f%%) | SWAR_reg=%.4f ms (%5.1f GB/s, %+5.2f%%)\n",
               m0, gb/(m0/1e3), m1, gb/(m1/1e3), (m0/m1-1)*100, m2, gb/(m2/1e3), (m0/m2-1)*100);
    };
    auto bench_iq2x = [&]() {
        const int R = 40;
        std::vector<float> t0(R), t1(R), t2(R);
        for (int i = 0; i < R; ++i) {
            (void)hipEventRecord(e0); k_gemv_iq2_xxs<0><<<N / 8, 256>>>(d_w2, d_x, d_y0, N, nb); (void)hipEventRecord(e1); (void)hipEventSynchronize(e1); (void)hipEventElapsedTime(&t0[i], e0, e1);
            (void)hipEventRecord(e0); k_gemv_iq2_xxs<1><<<N / 8, 256>>>(d_w2, d_x, d_y1, N, nb); (void)hipEventRecord(e1); (void)hipEventSynchronize(e1); (void)hipEventElapsedTime(&t1[i], e0, e1);
            (void)hipEventRecord(e0); k_gemv_iq2_xxs<2><<<N / 8, 256>>>(d_w2, d_x, d_y2, N, nb); (void)hipEventRecord(e1); (void)hipEventSynchronize(e1); (void)hipEventElapsedTime(&t2[i], e0, e1);
        }
        float m0 = median_ms(t0), m1 = median_ms(t1), m2 = median_ms(t2);
        double gb = bytes_iq2x / 1e9;
        printf("[PR1 IQ2_XXS 16384x5120] b11829_stock=%.4f ms (%5.1f GB/s) | L0_LUT=%.4f ms (%5.1f GB/s, %+5.2f%%) | SWAR_reg=%.4f ms (%5.1f GB/s, %+5.2f%%)\n",
               m0, gb/(m0/1e3), m1, gb/(m1/1e3), (m0/m1-1)*100, m2, gb/(m2/1e3), (m0/m2-1)*100);
    };
    bench_iq3s();
    bench_iq2x();

    (void)hipFree(d_w3); (void)hipFree(d_w2); (void)hipFree(d_x);
    (void)hipFree(d_y0); (void)hipFree(d_y1); (void)hipFree(d_y2);

    // 2. PR #2: b11829 gated_delta_net_cuda<128, false, false, 4> across 48 layers (flush L3!)
    // Use 48 independent layer states (48 * H * 128 * 128 * 4B) to test real GDDR6/L3 traffic!
    for (int H : {48, 32, 16}) {
        for (int NT : {1, 64}) {
            const int NL = 32;
            const size_t state_per_l = (size_t)H * 128 * 128;
            float *dq, *dk, *dv, *dg, *db, *ds_in, *ds_out, *ddst;
            (void)hipMalloc(&dq, (size_t)NT * H * 128 * 4);
            (void)hipMalloc(&dk, (size_t)NT * H * 128 * 4);
            (void)hipMalloc(&dv, (size_t)NT * H * 128 * 4);
            (void)hipMalloc(&dg, (size_t)NT * H * 4);
            (void)hipMalloc(&db, (size_t)NT * H * 4);
            (void)hipMalloc(&ds_in,  NL * state_per_l * 4);
            (void)hipMalloc(&ds_out, NL * state_per_l * 4);
            (void)hipMalloc(&ddst,   (size_t)NT * H * 128 * 4);
            (void)hipMemset(ds_in, 0, NL * state_per_l * 4);
            (void)hipMemset(dq, 0, (size_t)NT * H * 128 * 4);
            (void)hipMemset(dk, 0, (size_t)NT * H * 128 * 4);
            (void)hipMemset(dv, 0, (size_t)NT * H * 128 * 4);
            (void)hipMemset(dg, 0, (size_t)NT * H * 4);
            (void)hipMemset(db, 0, (size_t)NT * H * 4);

            dim3 gd(H, 1, 128 / 16); // cols_per_warp=4, num_warps=4 -> 16 cols/CTA
            dim3 bd(32, 4, 1);
            for (int w = 0; w < 5; ++w) {
                k_b11829_gdn_128<false><<<gd, bd>>>(dq, dk, dv, dg, db, ds_in, ddst, ds_out, H, NT);
                k_b11829_gdn_128<true> <<<gd, bd>>>(dq, dk, dv, dg, db, ds_in, ddst, ds_out, H, NT);
            }
            (void)hipDeviceSynchronize();

            const int R = 25;
            std::vector<float> ts(R), tv(R);
            for (int r = 0; r < R; ++r) {
                (void)hipEventRecord(e0);
                for (int l = 0; l < NL; ++l)
                    k_b11829_gdn_128<false><<<gd, bd>>>(dq, dk, dv, dg, db, ds_in + l*state_per_l, ddst, ds_out + l*state_per_l, H, NT);
                (void)hipEventRecord(e1); (void)hipEventSynchronize(e1); (void)hipEventElapsedTime(&ts[r], e0, e1);

                (void)hipEventRecord(e0);
                for (int l = 0; l < NL; ++l)
                    k_b11829_gdn_128<true> <<<gd, bd>>>(dq, dk, dv, dg, db, ds_in + l*state_per_l, ddst, ds_out + l*state_per_l, H, NT);
                (void)hipEventRecord(e1); (void)hipEventSynchronize(e1); (void)hipEventElapsedTime(&tv[r], e0, e1);
            }
            float ms_s = median_ms(ts), ms_v = median_ms(tv);
            double gb = (double)NL * state_per_l * 4.0 * 2.0 / 1e9; // R+W state
            printf("[PR2 GDN H=%2d NT=%2d x%2dL] b11829_stock=%.4f ms (%6.1f GB/s) | float4=%.4f ms (%6.1f GB/s) | speedup=%+6.2f%%\n",
                   H, NT, NL, ms_s, gb/(ms_s/1e3), ms_v, gb/(ms_v/1e3), (ms_s/ms_v - 1.0)*100.0);

            (void)hipFree(dq); (void)hipFree(dk); (void)hipFree(dv); (void)hipFree(dg); (void)hipFree(db);
            (void)hipFree(ds_in); (void)hipFree(ds_out); (void)hipFree(ddst);
        }
    }
    return 0;
}
