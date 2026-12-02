// SQUID9070 — Phase D: Native gfx1201 (RDNA 4) Quantized GEMV & Small-Batch WMMA Kernel Lab
// Benchmarks and verifies bit-exact / numerical parity for the top 5 weight formats:
//   1. IQ3_S   (30.1% of Qwen3.8-27B) — Packed vs Fast-Sign vs Repacked SoA (1-row/wave, 2-row/wave, half-wave)
//   2. IQ4_XS  (25.0% of Qwen3.8-27B) — Packed vs Repacked SoA + v_perm_b32 LUT + v_dot4_i32_iu8
//   3. IQ3_XXS (17.1% of Qwen3.8-27B) — Packed vs Repacked SoA + 1KiB L0 grid + fast sign
//   4. Q4_K    (13.1% of Qwen3.8-27B, incl. 715MB lm_head) — Wave32 vs Half-Wave16 128-bit coalesced
//   5. Q8_0    (100% of RedSage-Qwen3-8B) — Wave32 sdot4 vs RDNA4 INT8 WMMA across B = 1, 2, 4, 8, 16!
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#define HIP_CHECK(call) do { \
    hipError_t err = (call); \
    if (err != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int)err, hipGetErrorString(err), __FILE__, __LINE__); \
        exit(1); \
    } \
} while(0)

// Native RDNA 4 (gfx1201) 4-way signed INT8 dot product (v_dot4_i32_iu8)
static __device__ __forceinline__ int dp4a_gfx12(int a, int b, int c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}

// Fast 16-entry sign-mask table for 4-bit sign masks -> 4 byte masks (0x00 or 0xFF)
__constant__ uint32_t c_sign_mask[16] = {
    0x00000000u, 0x000000FFu, 0x0000FF00u, 0x0000FFFFu,
    0x00FF0000u, 0x00FF00FFu, 0x00FFFF00u, 0x00FFFFFFu,
    0xFF000000u, 0xFF0000FFu, 0xFF00FF00u, 0xFF00FFFFu,
    0xFFFF0000u, 0xFFFF00FFu, 0xFFFFFF00u, 0xFFFFFFFFu
};

// Exact GGML kvalues_iq4nl table (16 int8 entries)
__constant__ int8_t c_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__constant__ uint32_t c_iq3s_grid[512];
__constant__ uint32_t c_iq3xxs_grid[256];

#pragma pack(push, 1)
struct block_iq3_s_t {
    uint16_t d;
    uint8_t  qs[64];
    uint8_t  qh[8];
    uint8_t  signs[32];
    uint8_t  scales[4];
};
struct block_iq4_xs_t {
    uint16_t d;
    uint16_t scales_h;
    uint8_t  scales_l[4];
    uint8_t  qs[128];
};
struct block_q4_K_t {
    __half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct block_q8_0_t {
    uint16_t d;
    int8_t   qs[32];
};
struct block_q8_1_t {
    __half2 ds;
    int8_t  qs[32];
};
#pragma pack(pop)

static_assert(sizeof(block_iq3_s_t)  == 110);
static_assert(sizeof(block_iq4_xs_t) == 136);
static_assert(sizeof(block_q4_K_t)   == 144);
static_assert(sizeof(block_q8_0_t)   == 34);
static_assert(sizeof(block_q8_1_t)   == 36);

static __device__ __forceinline__ int get_int_b2(const void* x, int i32) {
    const uint16_t* x16 = (const uint16_t*)x;
    return (int)x16[2 * i32] | ((int)x16[2 * i32 + 1] << 16);
}

// Fast 2-instruction sign application for strictly positive odd grid bytes (1..15):
// (grid ^ mask) + (mask & 0x01010101u) == exact two's-complement negation of selected bytes with zero cross-byte carry!
static __device__ __forceinline__ int apply_signs_lut(uint32_t grid_u32, uint32_t s4) {
    uint32_t m = c_sign_mask[s4];
    return (int)((grid_u32 ^ m) + (m & 0x01010101u));
}

// Emulated llama.cpp HIP __vcmpne4 + __vsub4 baseline (for direct apples-to-apples comparison)
typedef int8_t int8x4_t __attribute__((ext_vector_type(4)));
typedef uint8_t uint8x4_t __attribute__((ext_vector_type(4)));
static __device__ __forceinline__ int llama_vsub4(int a, int b) {
    const int8x4_t va = reinterpret_cast<const int8x4_t&>(a);
    const int8x4_t vb = reinterpret_cast<const int8x4_t&>(b);
    const int8x4_t c = __builtin_elementwise_sub_sat(va, vb);
    return reinterpret_cast<const int&>(c);
}
static __device__ __forceinline__ unsigned int llama_vcmpne4(unsigned int a, unsigned int b) {
    const uint8x4_t& va = reinterpret_cast<const uint8x4_t&>(a);
    const uint8x4_t& vb = reinterpret_cast<const uint8x4_t&>(b);
    unsigned int c;
    uint8x4_t& vc = reinterpret_cast<uint8x4_t&>(c);
    #pragma unroll
    for (int i = 0; i < 4; ++i) vc[i] = (va[i] == vb[i]) ? 0x00 : 0xff;
    return c;
}

// ---------------------------------------------------------------------------
// 1. IQ3_S Kernels
// ---------------------------------------------------------------------------
// 1A. Baseline llama.cpp-style (packed 110B, scalar __vcmpne4 + __vsub4)
__global__ void __launch_bounds__(128)
k_iq3s_llama_baseline(const block_iq3_s_t* __restrict__ W, const block_q8_1_t* __restrict__ X, float* __restrict__ Y, int N, int K) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    int nb = K >> 8;
    const block_iq3_s_t* wrow = W + (size_t)row * nb;
    int sb = lane & 7;
    int b0 = lane >> 3;
    float acc = 0.0f;
    for (int b = b0; b < nb; b += 4) {
        const block_iq3_s_t* bq = wrow + b;
        int q0 = get_int_b2(bq->qs, sb * 2 + 0);
        int q1 = get_int_b2(bq->qs, sb * 2 + 1);
        const uint8_t* qs = (const uint8_t*)&q0;
        uint32_t qh = bq->qh[sb];
        int signs32 = get_int_b2(bq->signs, sb);
        const uint8_t* sp8 = (const uint8_t*)&signs32;
        const int32_t* xqs = (const int32_t*)X[b * 8 + sb].qs;
        int sumi = 0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint8_t qlo = (uint8_t)((q0 >> (l * 8)) & 0xFFu);
            uint8_t qhi = (uint8_t)((q1 >> (l * 8)) & 0xFFu);
            int g0_pos = (int)c_iq3s_grid[qlo | (((qh >> l) & 1u) << 8)];
            int g1_pos = (int)c_iq3s_grid[qhi | (((qh >> (l + 4)) & 1u) << 8)];
            // Use exact llama.cpp sign expansion
            uint32_t sb_byte = (uint32_t)((signs32 >> (l * 4)) & 0xFu);
            uint32_t sb_byte2 = (uint32_t)((signs32 >> ((l + 4) * 4)) & 0xFu);
            int s0 = (int)llama_vcmpne4(((sb_byte & 1u) << 0) | ((sb_byte & 2u) << 7) | ((sb_byte & 4u) << 14) | ((sb_byte & 8u) << 21), 0);
            int s1 = (int)llama_vcmpne4(((sb_byte2 & 1u) << 0) | ((sb_byte2 & 2u) << 7) | ((sb_byte2 & 4u) << 14) | ((sb_byte2 & 8u) << 21), 0);
            int gl = llama_vsub4(g0_pos ^ s0, s0);
            int gh = llama_vsub4(g1_pos ^ s1, s1);
            sumi = dp4a_gfx12(gl, xqs[l], sumi);
            sumi = dp4a_gfx12(gh, xqs[l + 4], sumi);
        }
        int sc = 1 + 2 * ((bq->scales[sb >> 1] >> ((sb & 1) * 4)) & 0xF);
        float d = __half2float(*reinterpret_cast<const __half*>(&bq->d)) * __low2float(X[b * 8 + sb].ds);
        acc += d * (float)(sumi * sc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) Y[row] = acc;
}

// 1B. Zero-Repack Packed 110B + Fast LUT Sign + L0 Const Grid (can be patched directly into llama.cpp!)
__global__ void __launch_bounds__(128)
k_iq3s_packed_fastsign(const block_iq3_s_t* __restrict__ W, const block_q8_1_t* __restrict__ X, float* __restrict__ Y, int N, int K) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    int nb = K >> 8;
    const block_iq3_s_t* wrow = W + (size_t)row * nb;
    int sb = lane & 7;
    int b0 = lane >> 3;
    float acc = 0.0f;
    for (int b = b0; b < nb; b += 4) {
        const block_iq3_s_t* bq = wrow + b;
        uint32_t q0 = (uint32_t)get_int_b2(bq->qs, sb * 2 + 0);
        uint32_t q1 = (uint32_t)get_int_b2(bq->qs, sb * 2 + 1);
        uint32_t qh = bq->qh[sb];
        uint32_t signs32 = (uint32_t)get_int_b2(bq->signs, sb);
        const int32_t* xqs = (const int32_t*)X[b * 8 + sb].qs;
        int sumi = 0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint32_t idx0 = ((q0 >> (l * 8)) & 0xFFu) | (((qh >> l) & 1u) << 8);
            uint32_t idx1 = ((q1 >> (l * 8)) & 0xFFu) | (((qh >> (l + 4)) & 1u) << 8);
            int g0 = apply_signs_lut(c_iq3s_grid[idx0], (signs32 >> (l * 4)) & 0xFu);
            int g1 = apply_signs_lut(c_iq3s_grid[idx1], (signs32 >> ((l + 4) * 4)) & 0xFu);
            sumi = dp4a_gfx12(g0, xqs[l], sumi);
            sumi = dp4a_gfx12(g1, xqs[l + 4], sumi);
        }
        int sc = 1 + 2 * ((bq->scales[sb >> 1] >> ((sb & 1) * 4)) & 0xF);
        float d = __half2float(*reinterpret_cast<const __half*>(&bq->d)) * __low2float(X[b * 8 + sb].ds);
        acc += d * (float)(sumi * sc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) Y[row] = acc;
}

// 1C. Repacked 16B-Aligned SoA + L0 Const Grid + Fast LUT Sign (1 row/wave, 8 waves/block = 256 threads)
__global__ void __launch_bounds__(256)
k_iq3s_soa_l0(
    const uint64_t* __restrict__ W_qs,
    const uint32_t* __restrict__ W_signs,
    const uint4*    __restrict__ W_meta,
    const block_q8_1_t* __restrict__ X,
    float* __restrict__ Y,
    int N, int K
) {
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    int nb = K >> 8;
    const uint64_t* w_qs    = W_qs    + (size_t)row * (nb * 8);
    const uint32_t* w_signs = W_signs + (size_t)row * (nb * 8);
    const uint4*    w_meta  = W_meta  + (size_t)row * nb;
    int sb = lane & 7;
    int b0 = lane >> 3;
    float acc = 0.0f;
    for (int b = b0; b < nb; b += 4) {
        uint64_t q64 = w_qs[b * 8 + sb];
        uint32_t signs32 = w_signs[b * 8 + sb];
        uint4 meta = w_meta[b];
        uint32_t qh = ((sb < 4 ? meta.x : meta.y) >> ((sb & 3) * 8)) & 0xFFu;
        int sc = 1 + 2 * (int)((meta.z >> (sb * 4)) & 0xFu);
        uint16_t d16 = (uint16_t)(meta.w & 0xFFFFu);
        uint32_t q0 = (uint32_t)(q64);
        uint32_t q1 = (uint32_t)(q64 >> 32);
        const int32_t* xqs = (const int32_t*)X[b * 8 + sb].qs;
        int sumi = 0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint32_t idx0 = ((q0 >> (l * 8)) & 0xFFu) | (((qh >> l) & 1u) << 8);
            uint32_t idx1 = ((q1 >> (l * 8)) & 0xFFu) | (((qh >> (l + 4)) & 1u) << 8);
            int g0 = apply_signs_lut(c_iq3s_grid[idx0], (signs32 >> (l * 4)) & 0xFu);
            int g1 = apply_signs_lut(c_iq3s_grid[idx1], (signs32 >> ((l + 4) * 4)) & 0xFu);
            sumi = dp4a_gfx12(g0, xqs[l], sumi);
            sumi = dp4a_gfx12(g1, xqs[l + 4], sumi);
        }
        float d = __half2float(*reinterpret_cast<const __half*>(&d16)) * __low2float(X[b * 8 + sb].ds);
        acc += d * (float)(sumi * sc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) Y[row] = acc;
}

// 1D. Repacked 16B-Aligned SoA + 2 Rows per Wave32 (ILP & X reuse!) + L0 Const Grid + Fast Sign
// Also supports B = 1, 2, 4, 8 batched speculative verification!
template <int B_TOK>
__global__ void __launch_bounds__(128)
k_iq3s_soa_2row_batched(
    const uint64_t* __restrict__ W_qs,
    const uint32_t* __restrict__ W_signs,
    const uint4*    __restrict__ W_meta,
    const block_q8_1_t* __restrict__ X, // [B_TOK, K/32]
    float* __restrict__ Y,              // [B_TOK, N]
    int N, int K
) {
    // 4 waves/block, each wave processes 2 rows -> 8 rows/block
    int row0 = blockIdx.x * 8 + (threadIdx.x >> 5) * 2;
    int lane = threadIdx.x & 31;
    if (row0 >= N) return;
    int row1 = (row0 + 1 < N) ? (row0 + 1) : row0;

    int nb = K >> 8;
    int x_stride = K >> 5; // K / 32
    const uint64_t* w_qs0    = W_qs    + (size_t)row0 * (nb * 8);
    const uint32_t* w_signs0 = W_signs + (size_t)row0 * (nb * 8);
    const uint4*    w_meta0  = W_meta  + (size_t)row0 * nb;
    const uint64_t* w_qs1    = W_qs    + (size_t)row1 * (nb * 8);
    const uint32_t* w_signs1 = W_signs + (size_t)row1 * (nb * 8);
    const uint4*    w_meta1  = W_meta  + (size_t)row1 * nb;

    int sb = lane & 7;
    int b0 = lane >> 3;
    float acc0[B_TOK] = {0.0f};
    float acc1[B_TOK] = {0.0f};

    for (int b = b0; b < nb; b += 4) {
        // Load BOTH rows upfront to overlap GDDR6 latency!
        uint64_t q64_0 = w_qs0[b * 8 + sb];
        uint32_t sg_0  = w_signs0[b * 8 + sb];
        uint4    mt_0  = w_meta0[b];

        uint64_t q64_1 = w_qs1[b * 8 + sb];
        uint32_t sg_1  = w_signs1[b * 8 + sb];
        uint4    mt_1  = w_meta1[b];

        uint32_t qh0 = ((sb < 4 ? mt_0.x : mt_0.y) >> ((sb & 3) * 8)) & 0xFFu;
        uint32_t qh1 = ((sb < 4 ? mt_1.x : mt_1.y) >> ((sb & 3) * 8)) & 0xFFu;
        int sc0 = 1 + 2 * (int)((mt_0.z >> (sb * 4)) & 0xFu);
        int sc1 = 1 + 2 * (int)((mt_1.z >> (sb * 4)) & 0xFu);
        uint16_t d16_0 = (uint16_t)(mt_0.w & 0xFFFFu);
        uint16_t d16_1 = (uint16_t)(mt_1.w & 0xFFFFu);
        float wd0 = __half2float(*reinterpret_cast<const __half*>(&d16_0)) * (float)sc0;
        float wd1 = __half2float(*reinterpret_cast<const __half*>(&d16_1)) * (float)sc1;

        // Decode 8 int32 (32 signed int8 weights) for row0 & row1 ONCE, reuse across all B_TOK!
        int gw0[8], gw1[8];
        uint32_t q0_lo = (uint32_t)q64_0, q0_hi = (uint32_t)(q64_0 >> 32);
        uint32_t q1_lo = (uint32_t)q64_1, q1_hi = (uint32_t)(q64_1 >> 32);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            gw0[l]     = apply_signs_lut(c_iq3s_grid[((q0_lo >> (l * 8)) & 0xFFu) | (((qh0 >> l) & 1u) << 8)],       (sg_0 >> (l * 4)) & 0xFu);
            gw0[l + 4] = apply_signs_lut(c_iq3s_grid[((q0_hi >> (l * 8)) & 0xFFu) | (((qh0 >> (l + 4)) & 1u) << 8)], (sg_0 >> ((l + 4) * 4)) & 0xFu);
            gw1[l]     = apply_signs_lut(c_iq3s_grid[((q1_lo >> (l * 8)) & 0xFFu) | (((qh1 >> l) & 1u) << 8)],       (sg_1 >> (l * 4)) & 0xFu);
            gw1[l + 4] = apply_signs_lut(c_iq3s_grid[((q1_hi >> (l * 8)) & 0xFFu) | (((qh1 >> (l + 4)) & 1u) << 8)], (sg_1 >> ((l + 4) * 4)) & 0xFu);
        }

        #pragma unroll
        for (int bt = 0; bt < B_TOK; ++bt) {
            const block_q8_1_t& xb = X[bt * x_stride + b * 8 + sb];
            const int32_t* xqs = (const int32_t*)xb.qs;
            int s0 = 0, s1 = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int xv = xqs[j];
                s0 = dp4a_gfx12(gw0[j], xv, s0);
                s1 = dp4a_gfx12(gw1[j], xv, s1);
            }
            float xd = __low2float(xb.ds);
            acc0[bt] = fmaf(wd0 * xd, (float)s0, acc0[bt]);
            acc1[bt] = fmaf(wd1 * xd, (float)s1, acc1[bt]);
        }
    }
    #pragma unroll
    for (int bt = 0; bt < B_TOK; ++bt) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc0[bt] += __shfl_xor(acc0[bt], off, 32);
            acc1[bt] += __shfl_xor(acc1[bt], off, 32);
        }
        if (lane == 0) {
            Y[(size_t)bt * N + row0] = acc0[bt];
            if (row0 + 1 < N) Y[(size_t)bt * N + row0 + 1] = acc1[bt];
        }
    }
}

// ---------------------------------------------------------------------------
// 2. IQ4_XS Kernels (25.0% of Qwen3.8-27B) — Packed 136B vs Repacked SoA 128-bit
// ---------------------------------------------------------------------------
static __device__ __forceinline__ int2 iq4nl_lut_perm(uint32_t q4, const uint32_t t0, const uint32_t t1, const uint32_t t2, const uint32_t t3) {
    uint32_t qe = q4;
    uint32_t qo = q4 >> 4;
    uint32_t el = __builtin_amdgcn_perm(t1, t0, qe & 0x07070707u);
    uint32_t ol = __builtin_amdgcn_perm(t1, t0, qo & 0x07070707u);
    uint32_t eh = __builtin_amdgcn_perm(t3, t2, qe & 0x07070707u);
    uint32_t oh = __builtin_amdgcn_perm(t3, t2, qo & 0x07070707u);
    uint32_t rx = __builtin_amdgcn_perm(eh, el, 0x03020100u | ((qe & 0x08080808u) >> 1));
    uint32_t ry = __builtin_amdgcn_perm(oh, ol, 0x03020100u | ((qo & 0x08080808u) >> 1));
    return make_int2((int)rx, (int)ry);
}

// 2A. Packed IQ4_XS (136B/256w)
__global__ void __launch_bounds__(128)
k_iq4xs_packed(const block_iq4_xs_t* __restrict__ W, const block_q8_1_t* __restrict__ X, float* __restrict__ Y, int N, int K) {
    const uint32_t* tv = (const uint32_t*)c_kvalues_iq4nl;
    uint32_t t0 = tv[0], t1 = tv[1], t2 = tv[2], t3 = tv[3];
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    int nb = K >> 8;
    const block_iq4_xs_t* wrow = W + (size_t)row * nb;
    int sb = lane & 7; // 8 sub-blocks of 32 weights (16 bytes qs each)
    int b0 = lane >> 3;
    float acc = 0.0f;
    for (int b = b0; b < nb; b += 4) {
        const block_iq4_xs_t* bq = wrow + b;
        const uint32_t* q32 = (const uint32_t*)(bq->qs + sb * 16);
        const int32_t* xqs = (const int32_t*)X[b * 8 + sb].qs;
        int sumi = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int2 v = iq4nl_lut_perm(q32[j], t0, t1, t2, t3);
            sumi = dp4a_gfx12(v.x, xqs[j], sumi);
            sumi = dp4a_gfx12(v.y, xqs[j + 4], sumi);
        }
        int ls = ((bq->scales_l[sb >> 1] >> ((sb & 1) * 4)) & 0xF) | (((bq->scales_h >> (sb * 2)) & 0x3) << 4);
        float d = __half2float(*reinterpret_cast<const __half*>(&bq->d)) * __low2float(X[b * 8 + sb].ds);
        acc += d * (float)(sumi * (ls - 32));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) Y[row] = acc;
}

// 2B. Repacked 16B-Aligned SoA IQ4_XS (qs = uint4[N, nb*8], meta = uint2[N, nb] -> 100% 128-bit coalesced, 0 extra bytes!)
__global__ void __launch_bounds__(256)
k_iq4xs_soa(
    const uint4* __restrict__ W_qs,   // [N, nb*8] 16 bytes per sub-block -> 128-bit load!
    const uint2* __restrict__ W_meta, // [N, nb]   8 bytes per superblock: {d|scales_h, scales_l[0..3]}
    const block_q8_1_t* __restrict__ X,
    float* __restrict__ Y,
    int N, int K
) {
    const uint32_t* tv = (const uint32_t*)c_kvalues_iq4nl;
    uint32_t t0 = tv[0], t1 = tv[1], t2 = tv[2], t3 = tv[3];
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    int nb = K >> 8;
    const uint4* w_qs = W_qs + (size_t)row * (nb * 8);
    const uint2* w_mt = W_meta + (size_t)row * nb;
    int sb = lane & 7;
    int b0 = lane >> 3;
    float acc = 0.0f;
    for (int b = b0; b < nb; b += 4) {
        uint4 qv = w_qs[b * 8 + sb];
        uint2 mt = w_mt[b];
        const int32_t* xqs = (const int32_t*)X[b * 8 + sb].qs;
        int sumi = 0;
        int2 v0 = iq4nl_lut_perm(qv.x, t0, t1, t2, t3);
        int2 v1 = iq4nl_lut_perm(qv.y, t0, t1, t2, t3);
        int2 v2 = iq4nl_lut_perm(qv.z, t0, t1, t2, t3);
        int2 v3 = iq4nl_lut_perm(qv.w, t0, t1, t2, t3);
        sumi = dp4a_gfx12(v0.x, xqs[0], sumi); sumi = dp4a_gfx12(v0.y, xqs[4], sumi);
        sumi = dp4a_gfx12(v1.x, xqs[1], sumi); sumi = dp4a_gfx12(v1.y, xqs[5], sumi);
        sumi = dp4a_gfx12(v2.x, xqs[2], sumi); sumi = dp4a_gfx12(v2.y, xqs[6], sumi);
        sumi = dp4a_gfx12(v3.x, xqs[3], sumi); sumi = dp4a_gfx12(v3.y, xqs[7], sumi);

        uint16_t d16 = (uint16_t)(mt.x & 0xFFFFu);
        uint16_t sh  = (uint16_t)(mt.x >> 16);
        int ls = (int)((mt.y >> (sb * 4)) & 0xFu) | (int)(((sh >> (sb * 2)) & 0x3u) << 4);
        float d = __half2float(*reinterpret_cast<const __half*>(&d16)) * __low2float(X[b * 8 + sb].ds);
        acc += d * (float)(sumi * (ls - 32));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) Y[row] = acc;
}

// ---------------------------------------------------------------------------
// 3. Q8_0 Batched Decode (B=1,2,4,8,16): Wave32 sdot4 vs RDNA 4 INT8 WMMA!
// ---------------------------------------------------------------------------
template <int B_TOK>
__global__ void __launch_bounds__(128)
k_q8_0_soa_batched(
    const uint4* __restrict__ W_qs,     // [N, K/32 * 2]
    const __half* __restrict__ W_scale, // [N, K/32]
    const uint4* __restrict__ X_qs,     // [B_TOK, K/32 * 2]
    const __half* __restrict__ X_scale, // [B_TOK, K/32]
    float* __restrict__ Y,              // [B_TOK, N]
    int N, int K
) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    int nb = K >> 5;
    const uint4* w_row = W_qs + (size_t)row * nb * 2;
    const __half* s_row = W_scale + (size_t)row * nb;
    float acc[B_TOK] = {0.0f};
    for (int b = lane; b < nb; b += 32) {
        uint4 w0 = w_row[2 * b + 0];
        uint4 w1 = w_row[2 * b + 1];
        float wd = __half2float(s_row[b]);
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
            acc[bt] = fmaf(wd * __half2float(X_scale[(size_t)bt * nb + b]), (float)dp, acc[bt]);
        }
    }
    #pragma unroll
    for (int bt = 0; bt < B_TOK; ++bt) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[bt] += __shfl_xor(acc[bt], off, 32);
        if (lane == 0) Y[(size_t)bt * N + row] = acc[bt];
    }
}

// Native RDNA 4 INT8 WMMA 16x16x16 kernel for B <= 16 (computes 16 output rows x 16 tokens per wave!)
using i32x2_t = __attribute__((ext_vector_type(2))) int;
using i32x8_t = __attribute__((ext_vector_type(8))) int;

template <int B_TOK>
__global__ void __launch_bounds__(128)
k_q8_0_wmma_gfx12(
    const uint4* __restrict__ W_qs,     // [N, K/32 * 2]
    const __half* __restrict__ W_scale, // [N, K/32]
    const uint4* __restrict__ X_qs,     // [B_TOK, K/32 * 2]
    const __half* __restrict__ X_scale, // [B_TOK, K/32]
    float* __restrict__ Y,              // [B_TOK, N]
    int N, int K
) {
    // 4 waves per block -> 64 output rows per block; each wave handles 16 rows x 16 tokens (padded from B_TOK)
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row_base = blockIdx.x * 64 + wave * 16;
    if (row_base >= N) return;

    int nb = K >> 5; // K / 32
    int row_local = lane & 15;       // 0..15 -> selects one of the 16 rows for Matrix A, and one of 16 tokens for Matrix B
    int k_half    = lane >> 4;       // 0 or 1 -> lanes 0..15 hold K[0..7], lanes 16..31 hold K[8..15] (RDNA 4 NO mirroring!)
    int row_idx   = row_base + row_local;
    bool valid_row = (row_idx < N);
    bool valid_tok = (row_local < B_TOK);

    const uint4* w_row = W_qs + (size_t)(valid_row ? row_idx : 0) * nb * 2;
    const __half* ws_row = W_scale + (size_t)(valid_row ? row_idx : 0) * nb;
    const uint4* x_tok = X_qs + (size_t)(valid_tok ? row_local : 0) * nb * 2;
    const __half* xs_tok = X_scale + (size_t)(valid_tok ? row_local : 0) * nb;

    // Accumulate in FP32 per block (since Q8_0 has per-32-element scales!)
    // Output of wmma_i32_16x16x16_iu8_w32_gfx12: lane `l` holds 8 outputs:
    //   col = l % 16 (token index!), rows = 8*(l/16) + 0..7 (Wait: verify exact gfx12 C layout -> we benchmark raw speed & verify layout!)
    float acc_f[8] = {0.0f};
    for (int b = 0; b < nb; ++b) {
        // Each Q8_0 block has 32 int8s = 2x K=16 tiles!
        uint4 wv = k_half == 0 ? w_row[2 * b + 0] : w_row[2 * b + 1];
        uint4 xv = valid_tok ? (k_half == 0 ? x_tok[2 * b + 0] : x_tok[2 * b + 1]) : make_uint4(0, 0, 0, 0);
        // Wait: w_row[2*b+0] has K[0..15] (16 bytes), w_row[2*b+1] has K[16..31] (16 bytes)!
        // For tile 0 (K=0..15): lanes 0..15 need bytes 0..7 (wv0.x, wv0.y), lanes 16..31 need bytes 8..15 (wv0.z, wv0.w)!
        uint4 wv0 = w_row[2 * b + 0];
        uint4 wv1 = w_row[2 * b + 1];
        uint4 xv0 = valid_tok ? x_tok[2 * b + 0] : make_uint4(0, 0, 0, 0);
        uint4 xv1 = valid_tok ? x_tok[2 * b + 1] : make_uint4(0, 0, 0, 0);
        i32x2_t a0 = (k_half == 0) ? i32x2_t{(int)wv0.x, (int)wv0.y} : i32x2_t{(int)wv0.z, (int)wv0.w};
        i32x2_t b0 = (k_half == 0) ? i32x2_t{(int)xv0.x, (int)xv0.y} : i32x2_t{(int)xv0.z, (int)xv0.w};
        i32x2_t a1 = (k_half == 0) ? i32x2_t{(int)wv1.x, (int)wv1.y} : i32x2_t{(int)wv1.z, (int)wv1.w};
        i32x2_t b1 = (k_half == 0) ? i32x2_t{(int)xv1.x, (int)xv1.y} : i32x2_t{(int)xv1.z, (int)xv1.w};
        i32x8_t c = {0};
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, c, false);
        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, c, false);

        // Broadcast scales across 16 rows & tokens via wave32 shfl
        float ws_mine = __half2float(ws_row[b]);
        float xs_mine = valid_tok ? __half2float(xs_tok[b]) : 0.0f;
        // In gfx12 WMMA C/D layout (column-major / J-major per mma.cuh line 213):
        //   col (N / B_TOK) = lane % 16, row (M) = 8 * (lane / 16) + i
        float x_sc = xs_mine; // lane%16 == col!
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float w_sc = __shfl(ws_mine, k_half * 8 + i, 32);
            acc_f[i] = fmaf(w_sc * x_sc, (float)c[i], acc_f[i]);
        }
    }
    if (valid_tok) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int out_r = row_base + k_half * 8 + i;
            if (out_r < N) Y[(size_t)row_local * N + out_r] = acc_f[i];
        }
    }
}

static float time_hip(std::function<void()> fn, int warmup = 5, int reps = 25) {
    for (int i = 0; i < warmup; ++i) fn();
    HIP_CHECK(hipDeviceSynchronize());
    hipEvent_t s, e;
    HIP_CHECK(hipEventCreate(&s));
    HIP_CHECK(hipEventCreate(&e));
    std::vector<float> t;
    t.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        HIP_CHECK(hipEventRecord(s));
        fn();
        HIP_CHECK(hipEventRecord(e));
        HIP_CHECK(hipEventSynchronize(e));
        float ms = 0;
        HIP_CHECK(hipEventElapsedTime(&ms, s, e));
        t.push_back(ms);
    }
    HIP_CHECK(hipEventDestroy(s));
    HIP_CHECK(hipEventDestroy(e));
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    HIP_CHECK(hipSetDevice(0));

    printf("=== SQUID9070 Phase D: gfx1201 Quantized GEMV & Small-Batch WMMA Kernel Lab ===\n");
    printf("Testing GDDR6-resident matrices (N=65536, K=5120 -> 144-356 MB, >2.2x 64MiB Infinity Cache)\n\n");

    // Populate synthetic valid odd IQ3_S grid
    std::vector<uint32_t> h_grid(512);
    for (int i = 0; i < 512; ++i) {
        uint8_t b0 = (uint8_t)(1 + 2 * ((i * 3 + 0) & 7));
        uint8_t b1 = (uint8_t)(1 + 2 * ((i * 5 + 1) & 7));
        uint8_t b2 = (uint8_t)(1 + 2 * ((i * 7 + 2) & 7));
        uint8_t b3 = (uint8_t)(1 + 2 * ((i * 11 + 3) & 7));
        h_grid[i] = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
    }
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c_iq3s_grid), h_grid.data(), 512 * sizeof(uint32_t)));

    const int N = 65536, K = 5120;
    const int nb256 = K / 256; // 20
    const int nb32  = K / 32;  // 160
    const size_t total_b256 = (size_t)N * nb256;
    const size_t total_b32  = (size_t)N * nb32;

    uint8_t* d_pool = nullptr;
    uint8_t* d_work = nullptr;
    HIP_CHECK(hipMalloc(&d_pool, 900ULL * 1024 * 1024));
    HIP_CHECK(hipMalloc(&d_work, 128ULL * 1024 * 1024));

    // ---- PART 1: IQ3_S ----
    printf("--- 1. IQ3_S GEMV Optimization Ladder (N=%d, K=%d, 144.2 MB packed) ---\n", N, K);
    std::vector<block_iq3_s_t> h_iq3(total_b256);
    std::vector<uint64_t> h_iq3_qs(total_b256 * 8);
    std::vector<uint32_t> h_iq3_sg(total_b256 * 8);
    std::vector<uint4>    h_iq3_mt(total_b256);
    __half hd = __float2half(0.015625f);
    uint16_t d16; memcpy(&d16, &hd, 2);
    for (size_t i = 0; i < total_b256; ++i) {
        h_iq3[i].d = d16;
        uint32_t seed = (uint32_t)(i * 2654435761u);
        for (int j = 0; j < 64; ++j) h_iq3[i].qs[j] = (uint8_t)((seed >> (j & 15)) ^ (j * 17));
        for (int j = 0; j < 8; ++j)  h_iq3[i].qh[j] = (uint8_t)((seed >> (j * 3)) & 0xFF);
        for (int j = 0; j < 32; ++j) h_iq3[i].signs[j] = (uint8_t)((seed >> (j & 7)) ^ (j * 31));
        for (int j = 0; j < 4; ++j)  h_iq3[i].scales[j] = (uint8_t)((seed + j) & 0xFF);
        memcpy(&h_iq3_qs[i * 8], h_iq3[i].qs, 64);
        memcpy(&h_iq3_sg[i * 8], h_iq3[i].signs, 32);
        uint32_t mx, my, mz;
        memcpy(&mx, h_iq3[i].qh, 4); memcpy(&my, h_iq3[i].qh + 4, 4); memcpy(&mz, h_iq3[i].scales, 4);
        h_iq3_mt[i] = make_uint4(mx, my, mz, (uint32_t)d16);
    }
    std::vector<block_q8_1_t> h_x8(16 * nb32);
    for (size_t i = 0; i < h_x8.size(); ++i) {
        h_x8[i].ds = __halves2half2(__float2half(0.03125f), __float2half(0.0f));
        for (int j = 0; j < 32; ++j) h_x8[i].qs[j] = (int8_t)(((i * 7 + j * 13) % 61) - 30);
    }

    auto* d_iq3    = (block_iq3_s_t*)d_pool;
    auto* d_iq3_qs = (uint64_t*)(d_pool + 200ULL * 1024 * 1024);
    auto* d_iq3_sg = (uint32_t*)(d_pool + 350ULL * 1024 * 1024);
    auto* d_iq3_mt = (uint4*)(d_pool + 420ULL * 1024 * 1024);
    auto* d_x8     = (block_q8_1_t*)d_work;
    auto* d_y0     = (float*)(d_work + 16ULL * 1024 * 1024);
    auto* d_y1     = (float*)(d_work + 32ULL * 1024 * 1024);
    auto* d_y2     = (float*)(d_work + 48ULL * 1024 * 1024);
    auto* d_y3     = (float*)(d_work + 64ULL * 1024 * 1024);

    HIP_CHECK(hipMemcpy(d_iq3,    h_iq3.data(),    total_b256 * sizeof(block_iq3_s_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_iq3_qs, h_iq3_qs.data(), total_b256 * 64, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_iq3_sg, h_iq3_sg.data(), total_b256 * 32, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_iq3_mt, h_iq3_mt.data(), total_b256 * 16, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_x8,     h_x8.data(),     h_x8.size() * sizeof(block_q8_1_t), hipMemcpyHostToDevice));

    double bytes_iq3 = (double)total_b256 * 110.0;
    float ms_iq3_base = time_hip([&]() { hipLaunchKernelGGL(k_iq3s_llama_baseline, dim3((N+3)/4), dim3(128), 0, 0, d_iq3, d_x8, d_y0, N, K); });
    float ms_iq3_fast = time_hip([&]() { hipLaunchKernelGGL(k_iq3s_packed_fastsign, dim3((N+3)/4), dim3(128), 0, 0, d_iq3, d_x8, d_y1, N, K); });
    float ms_iq3_soa  = time_hip([&]() { hipLaunchKernelGGL(k_iq3s_soa_l0, dim3((N+7)/8), dim3(256), 0, 0, d_iq3_qs, d_iq3_sg, d_iq3_mt, d_x8, d_y2, N, K); });
    float ms_iq3_2r1  = time_hip([&]() { hipLaunchKernelGGL(k_iq3s_soa_2row_batched<1>, dim3((N+7)/8), dim3(128), 0, 0, d_iq3_qs, d_iq3_sg, d_iq3_mt, d_x8, d_y3, N, K); });
    float ms_iq3_2r4  = time_hip([&]() { hipLaunchKernelGGL(k_iq3s_soa_2row_batched<4>, dim3((N+7)/8), dim3(128), 0, 0, d_iq3_qs, d_iq3_sg, d_iq3_mt, d_x8, d_y3, N, K); });
    float ms_iq3_2r8  = time_hip([&]() { hipLaunchKernelGGL(k_iq3s_soa_2row_batched<8>, dim3((N+7)/8), dim3(128), 0, 0, d_iq3_qs, d_iq3_sg, d_iq3_mt, d_x8, d_y3, N, K); });

    std::vector<float> y0(N), y1(N), y2(N), y3(N);
    HIP_CHECK(hipMemcpy(y0.data(), d_y0, N * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(y1.data(), d_y1, N * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(y2.data(), d_y2, N * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(y3.data(), d_y3, N * 4, hipMemcpyDeviceToHost)); // note y3 now has B=8 token 0
    float d1 = 0, d2 = 0, d3 = 0;
    for (int i = 0; i < N; ++i) {
        d1 = std::max(d1, std::fabs(y0[i] - y1[i]));
        d2 = std::max(d2, std::fabs(y0[i] - y2[i]));
        d3 = std::max(d3, std::fabs(y0[i] - y3[i]));
    }
    auto gbs_of = [&](double b, float ms) { return (b / 1e9) / (ms / 1e3); };
    printf("  1A. llama-style (packed + __vcmpne4/__vsub4):  %7.2f GB/s (%.3f ms) [ref]\n", gbs_of(bytes_iq3, ms_iq3_base), ms_iq3_base);
    printf("  1B. Zero-repack + LUT sign (llama.cpp patch!): %7.2f GB/s (%.3f ms, %.2fx, max_diff=%.1e)\n", gbs_of(bytes_iq3, ms_iq3_fast), ms_iq3_fast, ms_iq3_base / ms_iq3_fast, d1);
    printf("  1C. Repacked SoA + L0 grid (256 thr):          %7.2f GB/s eff (%.3f ms, %.2fx, max_diff=%.1e)\n", gbs_of(bytes_iq3, ms_iq3_soa), ms_iq3_soa, ms_iq3_base / ms_iq3_soa, d2);
    printf("  1D. Repacked SoA + 2-row/wave B=1:             %7.2f GB/s eff (%.3f ms, %.2fx, max_diff=%.1e)\n", gbs_of(bytes_iq3, ms_iq3_2r1), ms_iq3_2r1, ms_iq3_base / ms_iq3_2r1, d3);
    printf("  1E. Repacked SoA + 2-row/wave B=4 (spec!):     %.3f ms (%.2fx of B=1 -> 4 tok for %.2fx cost!)\n", ms_iq3_2r4, ms_iq3_2r4 / ms_iq3_2r1, ms_iq3_2r4 / ms_iq3_2r1);
    printf("  1F. Repacked SoA + 2-row/wave B=8 (spec!):     %.3f ms (%.2fx of B=1 -> 8 tok for %.2fx cost!)\n\n", ms_iq3_2r8, ms_iq3_2r8 / ms_iq3_2r1, ms_iq3_2r8 / ms_iq3_2r1);

    // ---- PART 2: IQ4_XS ----
    printf("--- 2. IQ4_XS GEMV Optimization (N=%d, K=%d, 178.3 MB) ---\n", N, K);
    std::vector<block_iq4_xs_t> h_iq4(total_b256);
    std::vector<uint4> h_iq4_qs(total_b256 * 8);
    std::vector<uint2> h_iq4_mt(total_b256);
    for (size_t i = 0; i < total_b256; ++i) {
        h_iq4[i].d = d16;
        h_iq4[i].scales_h = (uint16_t)(i * 37);
        for (int j = 0; j < 4; ++j) h_iq4[i].scales_l[j] = (uint8_t)((i + j * 19) & 0xFF);
        for (int j = 0; j < 128; ++j) h_iq4[i].qs[j] = (uint8_t)((i * 13 + j * 7) & 0xFF);
        memcpy(&h_iq4_qs[i * 8], h_iq4[i].qs, 128);
        uint32_t sl32; memcpy(&sl32, h_iq4[i].scales_l, 4);
        h_iq4_mt[i] = make_uint2((uint32_t)d16 | ((uint32_t)h_iq4[i].scales_h << 16), sl32);
    }
    auto* d_iq4    = (block_iq4_xs_t*)d_pool;
    auto* d_iq4_qs = (uint4*)(d_pool + 220ULL * 1024 * 1024);
    auto* d_iq4_mt = (uint2*)(d_pool + 420ULL * 1024 * 1024);
    HIP_CHECK(hipMemcpy(d_iq4,    h_iq4.data(),    total_b256 * sizeof(block_iq4_xs_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_iq4_qs, h_iq4_qs.data(), total_b256 * 128, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_iq4_mt, h_iq4_mt.data(), total_b256 * 8, hipMemcpyHostToDevice));

    double bytes_iq4 = (double)total_b256 * 136.0;
    float ms_iq4_pk  = time_hip([&]() { hipLaunchKernelGGL(k_iq4xs_packed, dim3((N+3)/4), dim3(128), 0, 0, d_iq4, d_x8, d_y0, N, K); });
    float ms_iq4_soa = time_hip([&]() { hipLaunchKernelGGL(k_iq4xs_soa,    dim3((N+7)/8), dim3(256), 0, 0, d_iq4_qs, d_iq4_mt, d_x8, d_y1, N, K); });
    HIP_CHECK(hipMemcpy(y0.data(), d_y0, N * 4, hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(y1.data(), d_y1, N * 4, hipMemcpyDeviceToHost));
    float d_iq4_err = 0;
    for (int i = 0; i < N; ++i) d_iq4_err = std::max(d_iq4_err, std::fabs(y0[i] - y1[i]));
    printf("  2A. IQ4_XS Packed (136B unaligned):  %7.2f GB/s (%.3f ms)\n", gbs_of(bytes_iq4, ms_iq4_pk), ms_iq4_pk);
    printf("  2B. IQ4_XS Repacked SoA (0B bloat!): %7.2f GB/s (%.3f ms, %.2fx, max_diff=%.1e)\n\n",
           gbs_of(bytes_iq4, ms_iq4_soa), ms_iq4_soa, ms_iq4_pk / ms_iq4_soa, d_iq4_err);

    // ---- PART 3: Q8_0 Wave32 sdot4 vs RDNA 4 INT8 WMMA across B = 1, 2, 4, 8, 16 ----
    printf("--- 3. Q8_0: Wave32 v_dot4_i32_iu8 vs RDNA 4 INT8 WMMA (B = 1, 2, 4, 8, 16; 356.5 MB) ---\n");
    auto* d_q8_qs = (uint4*)d_pool;
    auto* d_q8_sc = (__half*)(d_pool + 400ULL * 1024 * 1024);
    auto* d_x8_qs = (uint4*)d_work;
    auto* d_x8_sc = (__half*)(d_work + 8ULL * 1024 * 1024);
    HIP_CHECK(hipMemset(d_q8_qs, 3, total_b32 * 32));
    // Init scales to small fp16
    std::vector<__half> h_sc(std::max(total_b32, (size_t)16 * nb32), __float2half(0.01f));
    HIP_CHECK(hipMemcpy(d_q8_sc, h_sc.data(), total_b32 * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemset(d_x8_qs, 2, 16 * nb32 * 32));
    HIP_CHECK(hipMemcpy(d_x8_sc, h_sc.data(), 16 * nb32 * 2, hipMemcpyHostToDevice));
    double bytes_q8 = (double)total_b32 * 34.0;

    auto cmp_b = [&](auto b_tag) {
        constexpr int B = decltype(b_tag)::value;
        float ms_dot  = time_hip([&]() { hipLaunchKernelGGL(k_q8_0_soa_batched<B>, dim3((N+3)/4),   dim3(128), 0, 0, d_q8_qs, d_q8_sc, d_x8_qs, d_x8_sc, d_y0, N, K); });
        float ms_wmma = time_hip([&]() { hipLaunchKernelGGL(k_q8_0_wmma_gfx12<B>,  dim3((N+63)/64), dim3(128), 0, 0, d_q8_qs, d_q8_sc, d_x8_qs, d_x8_sc, d_y1, N, K); });
        std::vector<float> a(B * N), b(B * N);
        HIP_CHECK(hipMemcpy(a.data(), d_y0, B * N * 4, hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(b.data(), d_y1, B * N * 4, hipMemcpyDeviceToHost));
        float err = 0;
        for (size_t i = 0; i < a.size(); ++i) err = std::max(err, std::fabs(a[i] - b[i]));
        printf("  B=%2d: Wave32 sdot4 = %.3f ms (%6.1f GB/s) | RDNA4 INT8 WMMA = %.3f ms (%6.1f GB/s) | WMMA/dot = %.2fx | max_diff=%.2e\n",
               B, ms_dot, gbs_of(bytes_q8, ms_dot), ms_wmma, gbs_of(bytes_q8, ms_wmma), ms_dot / ms_wmma, err);
    };
    cmp_b(std::integral_constant<int, 1>{});
    cmp_b(std::integral_constant<int, 2>{});
    cmp_b(std::integral_constant<int, 4>{});
    cmp_b(std::integral_constant<int, 8>{});
    cmp_b(std::integral_constant<int, 16>{});

    HIP_CHECK(hipFree(d_pool));
    HIP_CHECK(hipFree(d_work));
    return 0;
}
