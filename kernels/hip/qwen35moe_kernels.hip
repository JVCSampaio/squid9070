// SQUID9070 — Native RDNA 4 (gfx1201) Hyper-Fused HIP Kernels for Qwen3.5/3.6-MoE (KAT-Coder 35B-A3B)
// Wave 2 Optimizations:
//   - Hardware unaligned 128-bit/64-bit/32-bit vector loads (global_load_b128/b64/b32 via memcpy) across ALL 8 quant types!
//   - Fused GDN QKV+Gate+Alpha+Beta (1 launch vs 3 -> -60 launches/tok!)
//   - Fused Full-Attn Q+K+V (1 launch vs 3 -> -20 launches/tok!)
//   - Mega-Fused GDN Conv1D+SiLU+L2Norm & LDS-cached Recurrence+GatedRMSNorm+Q8_1 (2 launches vs 4 -> -60 launches/tok!)
//   - 65-WG full-CU MoE Router+SharedGate + Shared-Expert-First Gate+Up+SwiGLU+Q8_1 (eliminates tail stall!)
//   - Zero-loop half-wave 16-lane 9-expert Down+WeightedAdd with LDS-cached topk_ids/w
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>
#include <type_traits>
#include "quant_tables.cuh"

namespace squid_moe {

using squid::c_sign_mask16;
using squid::c_iq2xxs_grid;
using squid::c_iq3xxs_grid;
using squid::c_iq2s_grid;

static __device__ __forceinline__ int dp4a_g12(int a, int b, int c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}

static __device__ __forceinline__ float w32_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

static __device__ __forceinline__ float w16_sum(float v) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

static __device__ __forceinline__ float w32_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

static __device__ __forceinline__ int apply_signs_nz(uint32_t gword, uint32_t nib) {
    uint32_t m = c_sign_mask16[nib & 0x0Fu];
    return (int)((gword ^ m) + (m & 0x01010101u));
}

static __device__ __forceinline__ uint32_t unpack_ksigns8(uint8_t v) {
    return (uint32_t)v ^ ((__popc((uint32_t)v) & 1u) << 7);
}

// Cached unaligned vector loads (preserves L0/L1/L2 reuse of shared hmask/qh/qs across sub-blocks sb=0..7!)
static __device__ __forceinline__ uint32_t load_u32(const void* p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}
static __device__ __forceinline__ uint2 load_u64(const void* p) {
    uint2 v;
    memcpy(&v, p, 8);
    return v;
}
static __device__ __forceinline__ uint4 load_u128(const void* p) {
    uint4 v;
    memcpy(&v, p, 16);
    return v;
}
static __device__ __forceinline__ float half_bits_to_float(uint16_t u) {
    __half h;
    memcpy(&h, &u, 2);
    return __half2float(h);
}

#pragma pack(push, 1)
struct raw_q8_0    { uint16_t d; int8_t qs[32]; };                                                        // 34B
struct raw_q3_k    { uint8_t hmask[32]; uint8_t qs[64]; uint8_t scales[12]; uint16_t d; };                // 110B
struct raw_q4_k    { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; };                   // 144B
struct raw_q5_k    { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };   // 176B
struct raw_q6_k    { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };                   // 210B
struct raw_iq2_xxs { uint16_t d; uint16_t qs[32]; };                                                      // 66B
struct raw_iq3_xxs { uint16_t d; uint8_t qs[96]; };                                                       // 98B
struct raw_iq2_s   { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t scales[8]; };                     // 82B
#pragma pack(pop)

static_assert(sizeof(raw_q8_0) == 34 && sizeof(raw_q3_k) == 110 && sizeof(raw_q4_k) == 144 &&
              sizeof(raw_q5_k) == 176 && sizeof(raw_q6_k) == 210 && sizeof(raw_iq2_xxs) == 66 &&
              sizeof(raw_iq3_xxs) == 98 && sizeof(raw_iq2_s) == 82);

enum MoeKind : int {
    MK_F32     = 0,
    MK_Q8_0    = 8,
    MK_Q3_K    = 11,
    MK_Q4_K    = 12,
    MK_Q5_K    = 13,
    MK_Q6_K    = 14,
    MK_IQ2_XXS = 16,
    MK_IQ3_XXS = 18,
    MK_IQ2_S   = 22,
};

template <int KIND>
static __device__ __host__ constexpr __forceinline__ size_t row_bytes_k(int K) {
    if constexpr (KIND == MK_Q8_0)    return (size_t)(K >> 5) * 34;
    if constexpr (KIND == MK_Q3_K)    return (size_t)(K >> 8) * 110;
    if constexpr (KIND == MK_Q4_K)    return (size_t)(K >> 8) * 144;
    if constexpr (KIND == MK_Q5_K)    return (size_t)(K >> 8) * 176;
    if constexpr (KIND == MK_Q6_K)    return (size_t)(K >> 8) * 210;
    if constexpr (KIND == MK_IQ2_XXS) return (size_t)(K >> 8) * 66;
    if constexpr (KIND == MK_IQ3_XXS) return (size_t)(K >> 8) * 98;
    if constexpr (KIND == MK_IQ2_S)   return (size_t)(K >> 8) * 82;
    return 0;
}

static __device__ __forceinline__ int get_q3_scale(const uint8_t* scales, int is) {
    int lo = (is < 8) ? (scales[is] & 0x0F) : (scales[is - 8] >> 4);
    int hi = ((scales[8 + (is & 3)] >> (2 * (is >> 2))) & 3) << 4;
    return (lo | hi) - 32;
}

// ============================================================================
// 1. Vectorized 128-bit Sub-Block Evaluator (all 8 quant types, 4x fewer loads!)
// ============================================================================
template <int KIND>
static __device__ __forceinline__ float eval_sb_x(
    const uint8_t* __restrict__ w_row, int blk, int sb, uint4 x0, uint4 x1, float2 xds
) {
    if constexpr (KIND == MK_Q8_0) {
        const raw_q8_0* r = reinterpret_cast<const raw_q8_0*>(w_row) + (size_t)blk * 8 + sb;
        uint4 q0 = load_u128(r->qs + 0);
        uint4 q1 = load_u128(r->qs + 16);
        int dp = 0;
        dp = dp4a_g12((int)q0.x, (int)x0.x, dp); dp = dp4a_g12((int)q0.y, (int)x0.y, dp);
        dp = dp4a_g12((int)q0.z, (int)x0.z, dp); dp = dp4a_g12((int)q0.w, (int)x0.w, dp);
        dp = dp4a_g12((int)q1.x, (int)x1.x, dp); dp = dp4a_g12((int)q1.y, (int)x1.y, dp);
        dp = dp4a_g12((int)q1.z, (int)x1.z, dp); dp = dp4a_g12((int)q1.w, (int)x1.w, dp);
        return half_bits_to_float(r->d) * xds.x * (float)dp;
    } else if constexpr (KIND == MK_Q3_K) {
        const raw_q3_k* r = reinterpret_cast<const raw_q3_k*>(w_row) + blk;
        int half_id = sb >> 2;
        int shift   = (sb & 3) * 2;
        const uint8_t* qp = r->qs + half_id * 32;
        uint4 q0 = load_u128(qp + 0), q1 = load_u128(qp + 16);
        uint4 h0 = load_u128(r->hmask + 0), h1 = load_u128(r->hmask + 16);
        auto mk = [&](uint32_t qw, uint32_t hw) -> int {
            uint32_t ql  = (qw >> shift) & 0x03030303u;
            uint32_t neg = ((~hw >> sb) & 0x01010101u) * 0xFCu;
            return (int)(ql | neg);
        };
        int sum0 = 0, sum1 = 0;
        sum0 = dp4a_g12(mk(q0.x, h0.x), (int)x0.x, sum0);
        sum0 = dp4a_g12(mk(q0.y, h0.y), (int)x0.y, sum0);
        sum0 = dp4a_g12(mk(q0.z, h0.z), (int)x0.z, sum0);
        sum0 = dp4a_g12(mk(q0.w, h0.w), (int)x0.w, sum0);
        sum1 = dp4a_g12(mk(q1.x, h1.x), (int)x1.x, sum1);
        sum1 = dp4a_g12(mk(q1.y, h1.y), (int)x1.y, sum1);
        sum1 = dp4a_g12(mk(q1.z, h1.z), (int)x1.z, sum1);
        sum1 = dp4a_g12(mk(q1.w, h1.w), (int)x1.w, sum1);
        int sc0 = get_q3_scale(r->scales, 2 * sb + 0);
        int sc1 = get_q3_scale(r->scales, 2 * sb + 1);
        return half_bits_to_float(r->d) * xds.x * ((float)sc0 * (float)sum0 + (float)sc1 * (float)sum1);
    } else if constexpr (KIND == MK_Q4_K) {
        const raw_q4_k* r = reinterpret_cast<const raw_q4_k*>(w_row) + blk;
        float d    = half_bits_to_float(r->d);
        float dmin = half_bits_to_float(r->dmin);
        uint8_t sc, m;
        if (sb < 4) {
            sc = r->scales[sb] & 63;
            m  = r->scales[sb + 4] & 63;
        } else {
            sc = (r->scales[sb + 4] & 0x0F) | ((r->scales[sb - 4] >> 6) << 4);
            m  = (r->scales[sb + 4] >> 4)   | ((r->scales[sb]     >> 6) << 4);
        }
        const uint8_t* qp = r->qs + (sb >> 1) * 32;
        uint4 q0 = load_u128(qp + 0), q1 = load_u128(qp + 16);
        int sh = (sb & 1) ? 4 : 0;
        int dp = 0;
        dp = dp4a_g12((int)((q0.x >> sh) & 0x0F0F0F0Fu), (int)x0.x, dp);
        dp = dp4a_g12((int)((q0.y >> sh) & 0x0F0F0F0Fu), (int)x0.y, dp);
        dp = dp4a_g12((int)((q0.z >> sh) & 0x0F0F0F0Fu), (int)x0.z, dp);
        dp = dp4a_g12((int)((q0.w >> sh) & 0x0F0F0F0Fu), (int)x0.w, dp);
        dp = dp4a_g12((int)((q1.x >> sh) & 0x0F0F0F0Fu), (int)x1.x, dp);
        dp = dp4a_g12((int)((q1.y >> sh) & 0x0F0F0F0Fu), (int)x1.y, dp);
        dp = dp4a_g12((int)((q1.z >> sh) & 0x0F0F0F0Fu), (int)x1.z, dp);
        dp = dp4a_g12((int)((q1.w >> sh) & 0x0F0F0F0Fu), (int)x1.w, dp);
        return d * (float)sc * xds.x * (float)dp - dmin * (float)m * xds.y;
    } else if constexpr (KIND == MK_Q5_K) {
        const raw_q5_k* r = reinterpret_cast<const raw_q5_k*>(w_row) + blk;
        float d    = half_bits_to_float(r->d);
        float dmin = half_bits_to_float(r->dmin);
        uint8_t sc, m;
        if (sb < 4) {
            sc = r->scales[sb] & 63;
            m  = r->scales[sb + 4] & 63;
        } else {
            sc = (r->scales[sb + 4] & 0x0F) | ((r->scales[sb - 4] >> 6) << 4);
            m  = (r->scales[sb + 4] >> 4)   | ((r->scales[sb]     >> 6) << 4);
        }
        const uint8_t* qp = r->qs + (sb >> 1) * 32;
        uint4 q0 = load_u128(qp + 0), q1 = load_u128(qp + 16);
        uint4 h0 = load_u128(r->qh + 0), h1 = load_u128(r->qh + 16);
        int sh = (sb & 1) ? 4 : 0;
        auto mk = [&](uint32_t qlw, uint32_t qhw) -> int {
            return (int)(((qlw >> sh) & 0x0F0F0F0Fu) | (((qhw >> sb) & 0x01010101u) << 4));
        };
        int dp = 0;
        dp = dp4a_g12(mk(q0.x, h0.x), (int)x0.x, dp); dp = dp4a_g12(mk(q0.y, h0.y), (int)x0.y, dp);
        dp = dp4a_g12(mk(q0.z, h0.z), (int)x0.z, dp); dp = dp4a_g12(mk(q0.w, h0.w), (int)x0.w, dp);
        dp = dp4a_g12(mk(q1.x, h1.x), (int)x1.x, dp); dp = dp4a_g12(mk(q1.y, h1.y), (int)x1.y, dp);
        dp = dp4a_g12(mk(q1.z, h1.z), (int)x1.z, dp); dp = dp4a_g12(mk(q1.w, h1.w), (int)x1.w, dp);
        return d * (float)sc * xds.x * (float)dp - dmin * (float)m * xds.y;
    } else if constexpr (KIND == MK_Q6_K) {
        const raw_q6_k* r = reinterpret_cast<const raw_q6_k*>(w_row) + blk;
        int half_id = sb >> 2, quad = sb & 3;
        const uint8_t* ql = r->ql + half_id * 64 + ((quad & 1) ? 32 : 0);
        const uint8_t* qh = r->qh + half_id * 32;
        int ql_sh = (quad >= 2) ? 4 : 0;
        int qh_sh = quad * 2;
        uint4 l0 = load_u128(ql + 0), l1 = load_u128(ql + 16);
        uint4 h0 = load_u128(qh + 0), h1 = load_u128(qh + 16);
        auto mk = [&](uint32_t qlw, uint32_t qhw) -> int {
            uint32_t v  = ((qlw >> ql_sh) & 0x0F0F0F0Fu) | (((qhw >> qh_sh) << 4) & 0x30303030u);
            uint32_t lo = ((v & 0x00FF00FFu) | 0x01000100u) - 0x00200020u;
            uint32_t hi = (((v >> 8) & 0x00FF00FFu) | 0x01000100u) - 0x00200020u;
            return (int)((lo & 0x00FF00FFu) | ((hi & 0x00FF00FFu) << 8));
        };
        int sum0 = 0, sum1 = 0;
        sum0 = dp4a_g12(mk(l0.x, h0.x), (int)x0.x, sum0);
        sum0 = dp4a_g12(mk(l0.y, h0.y), (int)x0.y, sum0);
        sum0 = dp4a_g12(mk(l0.z, h0.z), (int)x0.z, sum0);
        sum0 = dp4a_g12(mk(l0.w, h0.w), (int)x0.w, sum0);
        sum1 = dp4a_g12(mk(l1.x, h1.x), (int)x1.x, sum1);
        sum1 = dp4a_g12(mk(l1.y, h1.y), (int)x1.y, sum1);
        sum1 = dp4a_g12(mk(l1.z, h1.z), (int)x1.z, sum1);
        sum1 = dp4a_g12(mk(l1.w, h1.w), (int)x1.w, sum1);
        return half_bits_to_float(r->d) * xds.x * ((float)r->scales[2 * sb] * (float)sum0 + (float)r->scales[2 * sb + 1] * (float)sum1);
    } else if constexpr (KIND == MK_IQ2_XXS) {
        const raw_iq2_xxs* r = reinterpret_cast<const raw_iq2_xxs*>(w_row) + blk;
        uint2 pack = load_u64(r->qs + sb * 4);
        uint32_t qidx = pack.x, aux32 = pack.y;
        uint32_t xw[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };
        int sumi = 0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t* gp = reinterpret_cast<const uint32_t*>(c_iq2xxs_grid + ((qidx >> (8 * l)) & 0xFFu));
            uint32_t sbyte = unpack_ksigns8((uint8_t)(aux32 >> (7 * l)));
            sumi = dp4a_g12(apply_signs_nz(gp[0], sbyte),      (int)xw[2 * l + 0], sumi);
            sumi = dp4a_g12(apply_signs_nz(gp[1], sbyte >> 4), (int)xw[2 * l + 1], sumi);
        }
        float ls = 0.5f + (float)(aux32 >> 28);
        return half_bits_to_float(r->d) * 0.25f * xds.x * ls * (float)sumi;
    } else if constexpr (KIND == MK_IQ3_XXS) {
        const raw_iq3_xxs* r = reinterpret_cast<const raw_iq3_xxs*>(w_row) + blk;
        uint2 qp = load_u64(r->qs + sb * 8);
        uint32_t q_lo = qp.x, q_hi = qp.y;
        uint32_t aux  = load_u32(r->qs + 64 + sb * 4);
        uint32_t sb0 = unpack_ksigns8((uint8_t)(aux));
        uint32_t sb1 = unpack_ksigns8((uint8_t)(aux >> 7));
        uint32_t sb2 = unpack_ksigns8((uint8_t)(aux >> 14));
        uint32_t sb3 = unpack_ksigns8((uint8_t)(aux >> 21));
        int dp = 0;
        dp = dp4a_g12(apply_signs_nz(c_iq3xxs_grid[(q_lo >>  0) & 0xFFu], sb0),      (int)x0.x, dp);
        dp = dp4a_g12(apply_signs_nz(c_iq3xxs_grid[(q_lo >>  8) & 0xFFu], sb0 >> 4), (int)x0.y, dp);
        dp = dp4a_g12(apply_signs_nz(c_iq3xxs_grid[(q_lo >> 16) & 0xFFu], sb1),      (int)x0.z, dp);
        dp = dp4a_g12(apply_signs_nz(c_iq3xxs_grid[(q_lo >> 24) & 0xFFu], sb1 >> 4), (int)x0.w, dp);
        dp = dp4a_g12(apply_signs_nz(c_iq3xxs_grid[(q_hi >>  0) & 0xFFu], sb2),      (int)x1.x, dp);
        dp = dp4a_g12(apply_signs_nz(c_iq3xxs_grid[(q_hi >>  8) & 0xFFu], sb2 >> 4), (int)x1.y, dp);
        dp = dp4a_g12(apply_signs_nz(c_iq3xxs_grid[(q_hi >> 16) & 0xFFu], sb3),      (int)x1.z, dp);
        dp = dp4a_g12(apply_signs_nz(c_iq3xxs_grid[(q_hi >> 24) & 0xFFu], sb3 >> 4), (int)x1.w, dp);
        float sc = half_bits_to_float(r->d) * (0.5f * (float)(aux >> 28) + 0.25f);
        return sc * xds.x * (float)dp;
    } else if constexpr (KIND == MK_IQ2_S) {
        const raw_iq2_s* r = reinterpret_cast<const raw_iq2_s*>(w_row) + blk;
        uint32_t qsw = load_u32(r->qs + sb * 4);
        uint32_t sgw = load_u32(r->qs + 32 + sb * 4);
        uint32_t qh  = r->qh[sb];
        uint8_t scb  = r->scales[sb];
        float ls0 = 0.5f + (float)(scb & 0x0F);
        float ls1 = 0.5f + (float)(scb >> 4);
        int sum0 = 0, sum1 = 0;
        {
            const uint32_t* gp0 = reinterpret_cast<const uint32_t*>(c_iq2s_grid + (((qsw >>  0) & 0xFFu) | ((qh << 8) & 0x300u)));
            const uint32_t* gp1 = reinterpret_cast<const uint32_t*>(c_iq2s_grid + (((qsw >>  8) & 0xFFu) | ((qh << 6) & 0x300u)));
            sum0 = dp4a_g12(apply_signs_nz(gp0[0], sgw >>  0), (int)x0.x, sum0);
            sum0 = dp4a_g12(apply_signs_nz(gp0[1], sgw >>  4), (int)x0.y, sum0);
            sum0 = dp4a_g12(apply_signs_nz(gp1[0], sgw >>  8), (int)x0.z, sum0);
            sum0 = dp4a_g12(apply_signs_nz(gp1[1], sgw >> 12), (int)x0.w, sum0);
        }
        {
            const uint32_t* gp2 = reinterpret_cast<const uint32_t*>(c_iq2s_grid + (((qsw >> 16) & 0xFFu) | ((qh << 4) & 0x300u)));
            const uint32_t* gp3 = reinterpret_cast<const uint32_t*>(c_iq2s_grid + (((qsw >> 24) & 0xFFu) | ((qh << 2) & 0x300u)));
            sum1 = dp4a_g12(apply_signs_nz(gp2[0], sgw >> 16), (int)x1.x, sum1);
            sum1 = dp4a_g12(apply_signs_nz(gp2[1], sgw >> 20), (int)x1.y, sum1);
            sum1 = dp4a_g12(apply_signs_nz(gp3[0], sgw >> 24), (int)x1.z, sum1);
            sum1 = dp4a_g12(apply_signs_nz(gp3[1], sgw >> 28), (int)x1.w, sum1);
        }
        return half_bits_to_float(r->d) * 0.25f * xds.x * (ls0 * (float)sum0 + ls1 * (float)sum1);
    }
    return 0.0f;
}

// ============================================================================
// 2. High-Bandwidth Wave32 Dense GEMV + Fused Multi-Projection GEMVs!
// ============================================================================
template <int KIND, bool ADD_RES>
__global__ void __launch_bounds__(128)
k_moe_dense_gemv_b1_2row(
    const void* __restrict__ W,
    const uint4* __restrict__ x_qs,
    const float2* __restrict__ x_ds,
    float* __restrict__ Y,
    int N, int K
) {
    int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
    int lane = threadIdx.x & 31;
    if (row0 >= N) return;
    bool has1 = (row0 + 1 < N);
    int n_sb = K >> 8;
    int blk_in_w = lane >> 3, sb = lane & 7;
    size_t rb = row_bytes_k<KIND>(K);
    const uint8_t* w0 = (const uint8_t*)W + (size_t)row0 * rb;
    const uint8_t* w1 = has1 ? (w0 + rb) : w0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = blk_in_w; b < n_sb; b += 4) {
        int xblk = b * 8 + sb;
        uint4 x0 = x_qs[2 * xblk + 0], x1 = x_qs[2 * xblk + 1];
        float2 xds = x_ds[xblk];
        acc0 += eval_sb_x<KIND>(w0, b, sb, x0, x1, xds);
        acc1 += eval_sb_x<KIND>(w1, b, sb, x0, x1, xds);
    }
    float s0 = w32_sum(acc0), s1 = w32_sum(acc1);
    if (lane == 0) {
        if constexpr (ADD_RES) { Y[row0] += s0; if (has1) Y[row0 + 1] += s1; }
        else                   { Y[row0]  = s0; if (has1) Y[row0 + 1]  = s1; }
    }
}

// Fused Full-Attn Q (N_q) + K (N_k) + V (N_v) into ONE launch (eliminates 20 launches/tok + tiny K/V tail!)
template <int KIND>
__global__ void __launch_bounds__(128)
k_moe_fa_qkv_b1_fused(
    const void* __restrict__ Wq, const void* __restrict__ Wk, const void* __restrict__ Wv,
    const uint4* __restrict__ x_qs, const float2* __restrict__ x_ds,
    float* __restrict__ Yq, float* __restrict__ Yk, float* __restrict__ Yv,
    int N_q, int N_k, int N_v, int K
) {
    int bx = blockIdx.x;
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int bq = N_q >> 3, bk = N_k >> 3;
    const void* W; float* Y; int row0; int N_lim;
    if (bx < bq) {
        W = Wq; Y = Yq; row0 = (bx * 4 + wave) * 2; N_lim = N_q;
    } else if (bx < bq + bk) {
        W = Wk; Y = Yk; row0 = ((bx - bq) * 4 + wave) * 2; N_lim = N_k;
    } else {
        W = Wv; Y = Yv; row0 = ((bx - bq - bk) * 4 + wave) * 2; N_lim = N_v;
    }
    if (row0 >= N_lim) return;
    int n_sb = K >> 8;
    int blk_in_w = lane >> 3, sb = lane & 7;
    size_t rb = row_bytes_k<KIND>(K);
    const uint8_t* w0 = (const uint8_t*)W + (size_t)row0 * rb;
    const uint8_t* w1 = w0 + rb;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = blk_in_w; b < n_sb; b += 4) {
        int xblk = b * 8 + sb;
        uint4 x0 = x_qs[2 * xblk + 0], x1 = x_qs[2 * xblk + 1];
        float2 xds = x_ds[xblk];
        acc0 += eval_sb_x<KIND>(w0, b, sb, x0, x1, xds);
        acc1 += eval_sb_x<KIND>(w1, b, sb, x0, x1, xds);
    }
    float s0 = w32_sum(acc0), s1 = w32_sum(acc1);
    if (lane == 0) { Y[row0] = s0; Y[row0 + 1] = s1; }
}

// Fused GDN QKV (8192) + Gate (4096) + Alpha (32) + Beta (32) into ONE SINGLE LAUNCH (-60 launches/tok!)
template <int QKV_KIND, int AB_KIND>
__global__ void __launch_bounds__(128)
k_moe_gdn_qkv_gate_ab_b1_fused(
    const void* __restrict__ W_qkv, const void* __restrict__ W_gate,
    const void* __restrict__ W_a,   const void* __restrict__ W_b,
    const uint4* __restrict__ x_qs, const float2* __restrict__ x_ds,
    const float* __restrict__ x_f32,
    float* __restrict__ Y_qkv, float* __restrict__ Y_gate,
    float* __restrict__ Y_a,   float* __restrict__ Y_b,
    int N_qkv, int N_gate, int N_ab, int K
) {
    int bx = blockIdx.x;
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int b_qkv  = N_qkv >> 3;
    int b_gate = N_gate >> 3;

    if (bx < b_qkv + b_gate) {
        const void* W = (bx < b_qkv) ? W_qkv : W_gate;
        float*      Y = (bx < b_qkv) ? Y_qkv : Y_gate;
        int row0 = (((bx < b_qkv) ? bx : (bx - b_qkv)) * 4 + wave) * 2;
        int n_sb = K >> 8;
        int blk_in_w = lane >> 3, sb = lane & 7;
        size_t rb = row_bytes_k<QKV_KIND>(K);
        const uint8_t* w0 = (const uint8_t*)W + (size_t)row0 * rb;
        const uint8_t* w1 = w0 + rb;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int b = blk_in_w; b < n_sb; b += 4) {
            int xblk = b * 8 + sb;
            uint4 x0 = x_qs[2 * xblk + 0], x1 = x_qs[2 * xblk + 1];
            float2 xds = x_ds[xblk];
            acc0 += eval_sb_x<QKV_KIND>(w0, b, sb, x0, x1, xds);
            acc1 += eval_sb_x<QKV_KIND>(w1, b, sb, x0, x1, xds);
        }
        float s0 = w32_sum(acc0), s1 = w32_sum(acc1);
        if (lane == 0) { Y[row0] = s0; Y[row0 + 1] = s1; }
    } else {
        int ab_blk = bx - (b_qkv + b_gate);
        int idx = ab_blk * 4 + wave; // 4 rows per workgroup -> 16 blocks for 64 rows
        if (idx >= 2 * N_ab) return;
        bool is_b = (idx >= N_ab);
        int row = is_b ? (idx - N_ab) : idx;
        if constexpr (AB_KIND == MK_F32) {
            const float* wr = reinterpret_cast<const float*>(is_b ? W_b : W_a) + (size_t)row * K;
            float acc = 0.0f;
            for (int k = lane * 4; k < K; k += 128) {
                float4 wv = *reinterpret_cast<const float4*>(wr + k);
                float4 xv = *reinterpret_cast<const float4*>(x_f32 + k);
                acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
            }
            float s = w32_sum(acc);
            if (lane == 0) (is_b ? Y_b : Y_a)[row] = s;
        } else {
            int n_sb = K >> 8;
            int blk_in_w = lane >> 3, sb = lane & 7;
            const uint8_t* wr = reinterpret_cast<const uint8_t*>(is_b ? W_b : W_a) + (size_t)row * row_bytes_k<AB_KIND>(K);
            float acc = 0.0f;
            for (int b = blk_in_w; b < n_sb; b += 4) {
                int xblk = b * 8 + sb;
                acc += eval_sb_x<AB_KIND>(wr, b, sb, x_qs[2 * xblk], x_qs[2 * xblk + 1], x_ds[xblk]);
            }
            float s = w32_sum(acc);
            if (lane == 0) (is_b ? Y_b : Y_a)[row] = s;
        }
    }
}

// Hoisted-Weight Batched Dense GEMV (B_TOK = 2..8): unpacks Q6_K/Q5_K/Q4_K/Q3_K/Q8_0 ONCE per super-block
// and reuses unpacked int8 weights across ALL B_TOK tokens (2.5x faster speculative --lookup verify!)
template <int KIND, int B_TOK, bool ADD_RES>
__global__ void __launch_bounds__(128)
k_moe_dense_gemv_batched(
    const void* __restrict__ W,
    const uint4* __restrict__ x_qs,
    const float2* __restrict__ x_ds,
    float* __restrict__ Y,
    int N, int K
) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    int n_sb = K >> 8, nb_x = K >> 5;
    int blk_in_w = lane >> 3, sb = lane & 7;
    const uint8_t* wr = (const uint8_t*)W + (size_t)row * row_bytes_k<KIND>(K);

    float acc[B_TOK];
    #pragma unroll
    for (int bt = 0; bt < B_TOK; ++bt) acc[bt] = 0.0f;

    for (int b = blk_in_w; b < n_sb; b += 4) {
        int xblk = b * 8 + sb;
        if constexpr (KIND == MK_Q6_K) {
            const raw_q6_k* r = reinterpret_cast<const raw_q6_k*>(wr) + b;
            int half_id = sb >> 2, quad = sb & 3;
            const uint8_t* ql = r->ql + half_id * 64 + ((quad & 1) ? 32 : 0);
            const uint8_t* qh = r->qh + half_id * 32;
            int ql_sh = (quad >= 2) ? 4 : 0, qh_sh = quad * 2;
            uint4 l0 = load_u128(ql + 0), l1 = load_u128(ql + 16);
            uint4 h0 = load_u128(qh + 0), h1 = load_u128(qh + 16);
            auto mk = [&](uint32_t qlw, uint32_t qhw) -> int {
                uint32_t v  = ((qlw >> ql_sh) & 0x0F0F0F0Fu) | (((qhw >> qh_sh) << 4) & 0x30303030u);
                uint32_t lo = ((v & 0x00FF00FFu) | 0x01000100u) - 0x00200020u;
                uint32_t hi = (((v >> 8) & 0x00FF00FFu) | 0x01000100u) - 0x00200020u;
                return (int)((lo & 0x00FF00FFu) | ((hi & 0x00FF00FFu) << 8));
            };
            int g0 = mk(l0.x, h0.x), g1 = mk(l0.y, h0.y), g2 = mk(l0.z, h0.z), g3 = mk(l0.w, h0.w);
            int g4 = mk(l1.x, h1.x), g5 = mk(l1.y, h1.y), g6 = mk(l1.z, h1.z), g7 = mk(l1.w, h1.w);
            float d = half_bits_to_float(r->d);
            float d0 = d * (float)r->scales[2 * sb], d1 = d * (float)r->scales[2 * sb + 1];
            #pragma unroll
            for (int bt = 0; bt < B_TOK; ++bt) {
                const uint4* xq = x_qs + (size_t)bt * nb_x * 2;
                uint4 x0 = xq[2 * xblk + 0], x1 = xq[2 * xblk + 1];
                int s0 = dp4a_g12(g3, (int)x0.w, dp4a_g12(g2, (int)x0.z, dp4a_g12(g1, (int)x0.y, dp4a_g12(g0, (int)x0.x, 0))));
                int s1 = dp4a_g12(g7, (int)x1.w, dp4a_g12(g6, (int)x1.z, dp4a_g12(g5, (int)x1.y, dp4a_g12(g4, (int)x1.x, 0))));
                acc[bt] += x_ds[(size_t)bt * nb_x + xblk].x * (d0 * (float)s0 + d1 * (float)s1);
            }
        } else if constexpr (KIND == MK_Q3_K) {
            const raw_q3_k* r = reinterpret_cast<const raw_q3_k*>(wr) + b;
            int half_id = sb >> 2, shift = (sb & 3) * 2;
            const uint8_t* qp = r->qs + half_id * 32;
            uint4 q0 = load_u128(qp + 0), q1 = load_u128(qp + 16);
            uint4 h0 = load_u128(r->hmask + 0), h1 = load_u128(r->hmask + 16);
            auto mk = [&](uint32_t qw, uint32_t hw) -> int {
                return (int)(((qw >> shift) & 0x03030303u) | (((~hw >> sb) & 0x01010101u) * 0xFCu));
            };
            int g0 = mk(q0.x, h0.x), g1 = mk(q0.y, h0.y), g2 = mk(q0.z, h0.z), g3 = mk(q0.w, h0.w);
            int g4 = mk(q1.x, h1.x), g5 = mk(q1.y, h1.y), g6 = mk(q1.z, h1.z), g7 = mk(q1.w, h1.w);
            float d = half_bits_to_float(r->d);
            float d0 = d * (float)get_q3_scale(r->scales, 2 * sb + 0);
            float d1 = d * (float)get_q3_scale(r->scales, 2 * sb + 1);
            #pragma unroll
            for (int bt = 0; bt < B_TOK; ++bt) {
                const uint4* xq = x_qs + (size_t)bt * nb_x * 2;
                uint4 x0 = xq[2 * xblk + 0], x1 = xq[2 * xblk + 1];
                int s0 = dp4a_g12(g3, (int)x0.w, dp4a_g12(g2, (int)x0.z, dp4a_g12(g1, (int)x0.y, dp4a_g12(g0, (int)x0.x, 0))));
                int s1 = dp4a_g12(g7, (int)x1.w, dp4a_g12(g6, (int)x1.z, dp4a_g12(g5, (int)x1.y, dp4a_g12(g4, (int)x1.x, 0))));
                acc[bt] += x_ds[(size_t)bt * nb_x + xblk].x * (d0 * (float)s0 + d1 * (float)s1);
            }
        } else if constexpr (KIND == MK_Q5_K || KIND == MK_Q4_K) {
            float dl, ml;
            int g0, g1, g2, g3, g4, g5, g6, g7;
            if constexpr (KIND == MK_Q5_K) {
                const raw_q5_k* r = reinterpret_cast<const raw_q5_k*>(wr) + b;
                uint8_t sc = (sb < 4) ? (r->scales[sb] & 63) : ((r->scales[sb + 4] & 0x0F) | ((r->scales[sb - 4] >> 6) << 4));
                uint8_t m  = (sb < 4) ? (r->scales[sb + 4] & 63) : ((r->scales[sb + 4] >> 4) | ((r->scales[sb] >> 6) << 4));
                dl = half_bits_to_float(r->d) * (float)sc; ml = half_bits_to_float(r->dmin) * (float)m;
                const uint8_t* qp = r->qs + (sb >> 1) * 32;
                uint4 q0 = load_u128(qp + 0), q1 = load_u128(qp + 16);
                uint4 h0 = load_u128(r->qh + 0), h1 = load_u128(r->qh + 16);
                int sh = (sb & 1) ? 4 : 0;
                auto mk = [&](uint32_t qlw, uint32_t qhw) -> int { return (int)(((qlw >> sh) & 0x0F0F0F0Fu) | (((qhw >> sb) & 0x01010101u) << 4)); };
                g0 = mk(q0.x, h0.x); g1 = mk(q0.y, h0.y); g2 = mk(q0.z, h0.z); g3 = mk(q0.w, h0.w);
                g4 = mk(q1.x, h1.x); g5 = mk(q1.y, h1.y); g6 = mk(q1.z, h1.z); g7 = mk(q1.w, h1.w);
            } else {
                const raw_q4_k* r = reinterpret_cast<const raw_q4_k*>(wr) + b;
                uint8_t sc = (sb < 4) ? (r->scales[sb] & 63) : ((r->scales[sb + 4] & 0x0F) | ((r->scales[sb - 4] >> 6) << 4));
                uint8_t m  = (sb < 4) ? (r->scales[sb + 4] & 63) : ((r->scales[sb + 4] >> 4) | ((r->scales[sb] >> 6) << 4));
                dl = half_bits_to_float(r->d) * (float)sc; ml = half_bits_to_float(r->dmin) * (float)m;
                const uint8_t* qp = r->qs + (sb >> 1) * 32;
                uint4 q0 = load_u128(qp + 0), q1 = load_u128(qp + 16);
                int sh = (sb & 1) ? 4 : 0;
                g0 = (int)((q0.x >> sh) & 0x0F0F0F0Fu); g1 = (int)((q0.y >> sh) & 0x0F0F0F0Fu);
                g2 = (int)((q0.z >> sh) & 0x0F0F0F0Fu); g3 = (int)((q0.w >> sh) & 0x0F0F0F0Fu);
                g4 = (int)((q1.x >> sh) & 0x0F0F0F0Fu); g5 = (int)((q1.y >> sh) & 0x0F0F0F0Fu);
                g6 = (int)((q1.z >> sh) & 0x0F0F0F0Fu); g7 = (int)((q1.w >> sh) & 0x0F0F0F0Fu);
            }
            #pragma unroll
            for (int bt = 0; bt < B_TOK; ++bt) {
                const uint4* xq = x_qs + (size_t)bt * nb_x * 2;
                uint4 x0 = xq[2 * xblk + 0], x1 = xq[2 * xblk + 1];
                int dp = dp4a_g12(g7, (int)x1.w, dp4a_g12(g6, (int)x1.z, dp4a_g12(g5, (int)x1.y, dp4a_g12(g4, (int)x1.x,
                         dp4a_g12(g3, (int)x0.w, dp4a_g12(g2, (int)x0.z, dp4a_g12(g1, (int)x0.y, dp4a_g12(g0, (int)x0.x, 0))))))));
                float2 xds = x_ds[(size_t)bt * nb_x + xblk];
                acc[bt] += dl * xds.x * (float)dp - ml * xds.y;
            }
        } else {
            #pragma unroll
            for (int bt = 0; bt < B_TOK; ++bt) {
                const uint4* xq = x_qs + (size_t)bt * nb_x * 2;
                uint4 x0 = xq[2 * xblk + 0], x1 = xq[2 * xblk + 1];
                float2 xds = x_ds[(size_t)bt * nb_x + xblk];
                acc[bt] += eval_sb_x<KIND>(wr, b, sb, x0, x1, xds);
            }
        }
    }
    #pragma unroll
    for (int bt = 0; bt < B_TOK; ++bt) {
        float s = w32_sum(acc[bt]);
        if (lane == 0) {
            if constexpr (ADD_RES) Y[(size_t)bt * N + row] += s;
            else                   Y[(size_t)bt * N + row]  = s;
        }
    }
}

__global__ void __launch_bounds__(256)
k_moe_ab_f32_fused(
    const float* __restrict__ W_a, const float* __restrict__ W_b,
    const float* __restrict__ X, float* __restrict__ Y_a, float* __restrict__ Y_b,
    int B, int N, int K
) {
    __shared__ float s_part[8];
    int idx = blockIdx.x, bt = blockIdx.y;
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    if (bt >= B || idx >= 2 * N) return;
    bool is_b = (idx >= N);
    int row = is_b ? (idx - N) : idx;
    const float* wr = (is_b ? W_b : W_a) + (size_t)row * K;
    const float* xr = X + (size_t)bt * K;
    float acc = 0.0f;
    for (int k = tid * 4; k < K; k += 256 * 4) {
        float4 wv = *reinterpret_cast<const float4*>(wr + k);
        float4 xv = *reinterpret_cast<const float4*>(xr + k);
        acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
    }
    acc = w32_sum(acc);
    if (lane == 0) s_part[wave] = acc;
    __syncthreads();
    if (wave == 0) {
        float t = (lane < 8) ? s_part[lane] : 0.0f;
        t = w32_sum(t);
        if (lane == 0) (is_b ? Y_b : Y_a)[(size_t)bt * N + row] = t;
    }
}

template <int KIND>
__global__ void __launch_bounds__(64)
k_moe_ab_quant_fused(
    const void* __restrict__ W_a, const void* __restrict__ W_b,
    const uint4* __restrict__ x_qs, const float2* __restrict__ x_ds,
    float* __restrict__ Y_a, float* __restrict__ Y_b,
    int B, int N, int K
) {
    int idx = blockIdx.x * 2 + (threadIdx.x >> 5);
    int bt = blockIdx.y, lane = threadIdx.x & 31;
    if (bt >= B || idx >= 2 * N) return;
    bool is_b = (idx >= N);
    int row = is_b ? (idx - N) : idx;
    int n_sb = K >> 8, nb_x = K >> 5;
    int blk_in_w = lane >> 3, sb = lane & 7;
    const uint8_t* wr = (const uint8_t*)(is_b ? W_b : W_a) + (size_t)row * row_bytes_k<KIND>(K);
    const uint4* xq = x_qs + (size_t)bt * nb_x * 2;
    const float2* xds_b = x_ds + (size_t)bt * nb_x;
    float acc = 0.0f;
    for (int b = blk_in_w; b < n_sb; b += 4) {
        int xblk = b * 8 + sb;
        acc += eval_sb_x<KIND>(wr, b, sb, xq[2 * xblk], xq[2 * xblk + 1], xds_b[xblk]);
    }
    float s = w32_sum(acc);
    if (lane == 0) (is_b ? Y_b : Y_a)[(size_t)bt * N + row] = s;
}

// ============================================================================
// 2b. MEGA-FUSED B=1 GDN (2 Launches Total vs 4 -> -60 launches/tok!)
//     GDN-A: Conv1D(k=4, 8192) + SiLU + In-Register L2-Norm(Q, K) -> 64 WGs × 1 Wave32
//     GDN-B: LDS-Cached Q/K Recurrence (32 WGs × 8 Waves) + In-LDS Gated RMSNorm + Q8_1 Quant!
// ============================================================================
__global__ void __launch_bounds__(32)
k_moe_gdn_conv_l2_b1(
    const float* __restrict__ qkv_in, // [8192]
    const float* __restrict__ conv_w, // [8192, 4]
    float* __restrict__ conv_state,   // [3, 8192]
    float* __restrict__ conv_out,     // [8192]
    int C, int n_k_heads, float eps
) {
    int h = blockIdx.x; // 0 .. 63 (0..15=Q, 16..31=K, 32..63=V)
    int lane = threadIdx.x;
    int c0 = h * 128 + lane * 4;
    if (c0 >= C) return;

    float4 s0 = *reinterpret_cast<const float4*>(conv_state + 0 * (size_t)C + c0);
    float4 s1 = *reinterpret_cast<const float4*>(conv_state + 1 * (size_t)C + c0);
    float4 s2 = *reinterpret_cast<const float4*>(conv_state + 2 * (size_t)C + c0);
    float4 x  = *reinterpret_cast<const float4*>(qkv_in + c0);

    float4 w0 = *reinterpret_cast<const float4*>(conv_w + (size_t)(c0 + 0) * 4);
    float4 w1 = *reinterpret_cast<const float4*>(conv_w + (size_t)(c0 + 1) * 4);
    float4 w2 = *reinterpret_cast<const float4*>(conv_w + (size_t)(c0 + 2) * 4);
    float4 w3 = *reinterpret_cast<const float4*>(conv_w + (size_t)(c0 + 3) * 4);

    auto silu = [](float y) { return y / (1.0f + exp2f(-y * 1.4426950408889634f)); };
    float4 sy = make_float4(
        silu(fmaf(s0.x, w0.x, fmaf(s1.x, w0.y, fmaf(s2.x, w0.z, x.x * w0.w)))),
        silu(fmaf(s0.y, w1.x, fmaf(s1.y, w1.y, fmaf(s2.y, w1.z, x.y * w1.w)))),
        silu(fmaf(s0.z, w2.x, fmaf(s1.z, w2.y, fmaf(s2.z, w2.z, x.z * w2.w)))),
        silu(fmaf(s0.w, w3.x, fmaf(s1.w, w3.y, fmaf(s2.w, w3.z, x.w * w3.w))))
    );

    *reinterpret_cast<float4*>(conv_state + 0 * (size_t)C + c0) = s1;
    *reinterpret_cast<float4*>(conv_state + 1 * (size_t)C + c0) = s2;
    *reinterpret_cast<float4*>(conv_state + 2 * (size_t)C + c0) = x;

    if (h < 2 * n_k_heads) {
        float sq = w32_sum(sy.x * sy.x + sy.y * sy.y + sy.z * sy.z + sy.w * sy.w);
        float inv = rsqrtf(sq + eps);
        sy.x *= inv; sy.y *= inv; sy.z *= inv; sy.w *= inv;
    }
    *reinterpret_cast<float4*>(conv_out + c0) = sy;
}

__global__ void __launch_bounds__(256)
k_moe_gdn_recur_norm_q8_b1(
    const float* __restrict__ conv_out,  // [8192]
    const float* __restrict__ alpha_raw, // [32]
    const float* __restrict__ beta_raw,  // [32]
    const float* __restrict__ ssm_a,     // [32]
    const float* __restrict__ dt_bias,   // [32]
    float* __restrict__ S_state,         // [32, 128, 128]
    const float* __restrict__ z_gate,    // [32, 128]
    const float* __restrict__ ssm_norm,  // [128]
    uint4* __restrict__ out_qs,          // [(32*128)/32 * 2]
    float2* __restrict__ out_ds,         // [(32*128)/32]
    int n_k_heads, int n_v_heads, float eps
) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[128];
    __shared__ float s_out[128];

    int h = blockIdx.x;
    int tid = threadIdx.x;
    int wave = tid >> 5, lane = tid & 31;
    int kh = h % n_k_heads;

    if (wave == 0) {
        *reinterpret_cast<float4*>(s_q + lane * 4) = *reinterpret_cast<const float4*>(conv_out + (size_t)kh * 128 + lane * 4);
        *reinterpret_cast<float4*>(s_k + lane * 4) = *reinterpret_cast<const float4*>(conv_out + (size_t)(n_k_heads + kh) * 128 + lane * 4);
        *reinterpret_cast<float4*>(s_v + lane * 4) = *reinterpret_cast<const float4*>(conv_out + (size_t)(2 * n_k_heads + h) * 128 + lane * 4);
    }
    __syncthreads();

    float4 qv = *reinterpret_cast<const float4*>(s_q + lane * 4);
    float4 kv = *reinterpret_cast<const float4*>(s_k + lane * 4);
    float ar = alpha_raw[h] + dt_bias[h];
    float sp = (ar > 20.0f) ? ar : log1pf(expf(ar));
    float g  = exp2f(sp * ssm_a[h] * 1.4426950408889634f);
    float beta = 1.0f / (1.0f + exp2f(-beta_raw[h] * 1.4426950408889634f));
    const float scale = 0.08838834764831845f;

    float4* S_head = reinterpret_cast<float4*>(S_state + (size_t)h * 128 * 128);
    for (int col = wave; col < 128; col += 8) {
        float4* s_ptr = S_head + col * 32 + lane;
        float4 s = *s_ptr;
        float vv = s_v[col];
        float kv_dot = w32_sum(s.x * kv.x + s.y * kv.y + s.z * kv.z + s.w * kv.w);
        float delta = (vv - g * kv_dot) * beta;
        s.x = fmaf(g, s.x, kv.x * delta);
        s.y = fmaf(g, s.y, kv.y * delta);
        s.z = fmaf(g, s.z, kv.z * delta);
        s.w = fmaf(g, s.w, kv.w * delta);
        *s_ptr = s;
        float out_dot = w32_sum(s.x * qv.x + s.y * qv.y + s.z * qv.z + s.w * qv.w);
        if (lane == 0) s_out[col] = out_dot * scale;
    }

    __syncthreads();
    if (wave == 0) {
        float4 o = *reinterpret_cast<const float4*>(s_out + lane * 4);
        float4 z = *reinterpret_cast<const float4*>(z_gate + (size_t)h * 128 + lane * 4);
        float4 w = *reinterpret_cast<const float4*>(ssm_norm + lane * 4);
        float sq = w32_sum(o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w);
        float irms = rsqrtf(sq / 128.0f + eps);
        auto silu = [](float v) { return v / (1.0f + exp2f(-v * 1.4426950408889634f)); };
        float v[4] = {
            o.x * irms * w.x * silu(z.x),
            o.y * irms * w.y * silu(z.y),
            o.z * irms * w.z * silu(z.z),
            o.w * irms * w.w * silu(z.w)
        };
        int sub_blk = lane >> 3, sub_lane = lane & 7;
        float lmax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        lmax = fmaxf(lmax, __shfl_xor(lmax, 4, 32));
        lmax = fmaxf(lmax, __shfl_xor(lmax, 2, 32));
        lmax = fmaxf(lmax, __shfl_xor(lmax, 1, 32));
        float sc = lmax / 127.0f;
        float isc = (lmax > 0.0f) ? (127.0f / lmax) : 0.0f;
        uint32_t qw = 0;
        float lsum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int q = max(-127, min(127, __float2int_rn(v[i] * isc)));
            lsum += (float)q;
            qw |= ((uint32_t)(uint8_t)(int8_t)q) << (i * 8);
        }
        lsum += __shfl_xor(lsum, 4, 32);
        lsum += __shfl_xor(lsum, 2, 32);
        lsum += __shfl_xor(lsum, 1, 32);
        int bl = sub_blk * 8;
        uint32_t w0 = __shfl(qw, bl + 0, 32), w1 = __shfl(qw, bl + 1, 32);
        uint32_t w2 = __shfl(qw, bl + 2, 32), w3 = __shfl(qw, bl + 3, 32);
        uint32_t w4 = __shfl(qw, bl + 4, 32), w5 = __shfl(qw, bl + 5, 32);
        uint32_t w6 = __shfl(qw, bl + 6, 32), w7 = __shfl(qw, bl + 7, 32);
        if (sub_lane == 0) {
            int bi = h * 4 + sub_blk;
            out_ds[bi] = make_float2(sc, sc * lsum);
            out_qs[2 * bi + 0] = make_uint4(w0, w1, w2, w3);
            out_qs[2 * bi + 1] = make_uint4(w4, w5, w6, w7);
        }
    }
}

// ============================================================================
// 3. Token Embedding Lookup (Q6_K for dynamic-v2, Q3_K for I-Mini) -> FP32 [B, d_model]
// ============================================================================
__global__ void k_moe_embed_q6_k(
    const raw_q6_k* __restrict__ emb, const int32_t* __restrict__ toks, float* __restrict__ out, int B, int d_model
) {
    int bt = blockIdx.y;
    int sub = blockIdx.x * blockDim.x + threadIdx.x;
    int n_sub = d_model >> 5;
    if (bt >= B || sub >= n_sub) return;
    int tok = toks[bt];
    int blk = sub >> 3, sb = sub & 7;
    const raw_q6_k* r = emb + (size_t)tok * (d_model >> 8) + blk;
    int half_id = sb >> 2, quad = sb & 3;
    const uint8_t* ql = r->ql + half_id * 64 + ((quad & 1) ? 32 : 0);
    const uint8_t* qh = r->qh + half_id * 32;
    int ql_sh = (quad >= 2) ? 4 : 0, qh_sh = quad * 2;
    float d = half_bits_to_float(r->d);
    float d0 = d * (float)r->scales[2 * sb], d1 = d * (float)r->scales[2 * sb + 1];
    float* dst = out + (size_t)bt * d_model + sub * 32;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int q = ((ql[i] >> ql_sh) & 0x0F) | (((qh[i] >> qh_sh) & 0x03) << 4);
        dst[i] = ((i < 16) ? d0 : d1) * (float)(q - 32);
    }
}

__global__ void k_moe_embed_q3_k(
    const raw_q3_k* __restrict__ emb, const int32_t* __restrict__ toks, float* __restrict__ out, int B, int d_model
) {
    int bt = blockIdx.y;
    int sub = blockIdx.x * blockDim.x + threadIdx.x;
    int n_sub = d_model >> 5;
    if (bt >= B || sub >= n_sub) return;
    int tok = toks[bt];
    int blk = sub >> 3, sb = sub & 7;
    const raw_q3_k* r = emb + (size_t)tok * (d_model >> 8) + blk;
    int half_id = sb >> 2, shift = (sb & 3) * 2;
    const uint8_t* qp = r->qs + half_id * 32;
    float d = half_bits_to_float(r->d);
    float d0 = d * (float)get_q3_scale(r->scales, 2 * sb + 0);
    float d1 = d * (float)get_q3_scale(r->scales, 2 * sb + 1);
    uint8_t hm_mask = (uint8_t)(1u << sb);
    float* dst = out + (size_t)bt * d_model + sub * 32;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        int q = (int)((qp[i] >> shift) & 3) - ((r->hmask[i] & hm_mask) ? 0 : 4);
        dst[i] = ((i < 16) ? d0 : d1) * (float)q;
    }
}

// ============================================================================
// 4. MEGA-FUSED MoE Kernels (Full 64-CU Saturation + Zero Shared-Expert Tail Stall!)
// ============================================================================

// 4a-fused. B=1 MEGA-FUSED Post-Attn RMSNorm + Q8_1 Quant + FP16 Router Logits (256 rows, 2x less BW & -40 MiB VRAM!) + Shared Expert Gate!
__global__ void __launch_bounds__(128)
k_moe_norm_router_shexp_b1(
    const float* __restrict__ hidden,    // [2048]
    const float* __restrict__ norm_w,    // [2048]
    const __half* __restrict__ W_router, // [256, 2048] FP16 (40 MiB saved vs F32!)
    const float* __restrict__ W_shexp,   // [2048]
    uint4* __restrict__ out_qs,          // [64 * 2]
    float2* __restrict__ out_ds,         // [64]
    float* __restrict__ out_logits,      // [256]
    float* __restrict__ out_shexp_gate,  // [1]
    int n_experts, int K, float eps
) {
    __shared__ float s_x[2048];
    __shared__ float s_red[4];
    int bx = blockIdx.x, tid = threadIdx.x;
    int wave = tid >> 5, lane = tid & 31;

    float sq = 0.0f;
    for (int k = tid * 4; k < K; k += 512) {
        float4 h = *reinterpret_cast<const float4*>(hidden + k);
        float4 w = *reinterpret_cast<const float4*>(norm_w + k);
        sq += h.x * h.x + h.y * h.y + h.z * h.z + h.w * h.w;
        *reinterpret_cast<float4*>(s_x + k) = make_float4(h.x * w.x, h.y * w.y, h.z * w.z, h.w * w.w);
    }
    sq = w32_sum(sq);
    if (lane == 0) s_red[wave] = sq;
    __syncthreads();
    if (wave == 0) {
        float t = (lane < 4) ? s_red[lane] : 0.0f;
        t = w32_sum(t);
        if (lane == 0) s_red[0] = rsqrtf(t / (float)K + eps);
    }
    __syncthreads();
    float inv_rms = s_red[0];

    int router_blocks = (n_experts + 3) >> 2; // 64 blocks
    if (bx < router_blocks) {
        int row = bx * 4 + wave;
        if (row >= n_experts) return;
        const __half* wr = W_router + (size_t)row * K;
        float acc = 0.0f;
        for (int k = lane * 8; k < K; k += 256) {
            uint4 wp = *reinterpret_cast<const uint4*>(wr + k);
            float4 xa = *reinterpret_cast<const float4*>(s_x + k + 0);
            float4 xb = *reinterpret_cast<const float4*>(s_x + k + 4);
            float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wp.x));
            float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wp.y));
            float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&wp.z));
            float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&wp.w));
            acc = fmaf(w0.x, xa.x, fmaf(w0.y, xa.y, fmaf(w1.x, xa.z, fmaf(w1.y, xa.w,
                  fmaf(w2.x, xb.x, fmaf(w2.y, xb.y, fmaf(w3.x, xb.z, fmaf(w3.y, xb.w, acc))))))));
        }
        acc = w32_sum(acc) * inv_rms;
        if (lane == 0) out_logits[row] = acc;
    } else {
        float acc = 0.0f;
        for (int k = tid * 4; k < K; k += 512) {
            float4 wv = *reinterpret_cast<const float4*>(W_shexp + k);
            float4 xv = *reinterpret_cast<const float4*>(s_x + k);
            acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
        }
        acc = w32_sum(acc) * inv_rms;
        if (lane == 0) s_red[wave] = acc;
        __syncthreads();
        if (wave == 0) {
            float t = (lane < 4) ? s_red[lane] : 0.0f;
            t = w32_sum(t);
            if (lane == 0) out_shexp_gate[0] = 1.0f / (1.0f + exp2f(-t * 1.4426950408889634f));
        }

        int nb = K >> 5;
        for (int b = wave; b < nb; b += 4) {
            float val = s_x[b * 32 + lane] * inv_rms;
            float amax = w32_max(fabsf(val));
            float sc = amax / 127.0f;
            float isc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = max(-127, min(127, __float2int_rn(val * isc)));
            float qsum = w32_sum((float)q);
            uint32_t b0 = (uint32_t)(uint8_t)(int8_t)q;
            uint32_t packed = b0 | (__shfl(b0, lane ^ 1, 32) << 8)
                                 | (__shfl(b0, lane ^ 2, 32) << 16)
                                 | (__shfl(b0, lane ^ 3, 32) << 24);
            uint32_t w0 = __shfl(packed, 0,  32), w1 = __shfl(packed, 4,  32);
            uint32_t w2 = __shfl(packed, 8,  32), w3 = __shfl(packed, 12, 32);
            uint32_t w4 = __shfl(packed, 16, 32), w5 = __shfl(packed, 20, 32);
            uint32_t w6 = __shfl(packed, 24, 32), w7 = __shfl(packed, 28, 32);
            if (lane == 0) {
                out_ds[b] = make_float2(sc, sc * qsum);
                out_qs[2 * b + 0] = make_uint4(w0, w1, w2, w3);
                out_qs[2 * b + 1] = make_uint4(w4, w5, w6, w7);
            }
        }
    }
}

// 4a. FP16 Router Logits (256 rows) + Shared Expert Gate (1 F32 row + sigmoid) (for B > 1 prefill/verify)
__global__ void __launch_bounds__(128)
k_moe_router_logits_shexp(
    const __half* __restrict__ W_router, // [256, 2048] FP16
    const float* __restrict__ W_shexp,   // [2048]
    const float* __restrict__ X,         // [B, 2048]
    float* __restrict__ out_logits,      // [B, 256]
    float* __restrict__ out_shexp_gate,  // [B]
    int B, int n_experts, int K
) {
    int bx = blockIdx.x, bt = blockIdx.y;
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    if (bt >= B) return;
    const float* xr = X + (size_t)bt * K;
    int router_blocks = (n_experts + 3) >> 2;

    if (bx < router_blocks) {
        int row = bx * 4 + wave;
        if (row >= n_experts) return;
        const __half* wr = W_router + (size_t)row * K;
        float acc = 0.0f;
        for (int k = lane * 8; k < K; k += 256) {
            uint4 wp = *reinterpret_cast<const uint4*>(wr + k);
            float4 xa = *reinterpret_cast<const float4*>(xr + k + 0);
            float4 xb = *reinterpret_cast<const float4*>(xr + k + 4);
            float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wp.x));
            float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wp.y));
            float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&wp.z));
            float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&wp.w));
            acc = fmaf(w0.x, xa.x, fmaf(w0.y, xa.y, fmaf(w1.x, xa.z, fmaf(w1.y, xa.w,
                  fmaf(w2.x, xb.x, fmaf(w2.y, xb.y, fmaf(w3.x, xb.z, fmaf(w3.y, xb.w, acc))))))));
        }
        acc = w32_sum(acc);
        if (lane == 0) out_logits[(size_t)bt * n_experts + row] = acc;
    } else {
        __shared__ float s_part[4];
        float acc = 0.0f;
        for (int k = tid * 4; k < K; k += 128 * 4) {
            float4 wv = *reinterpret_cast<const float4*>(W_shexp + k);
            float4 xv = *reinterpret_cast<const float4*>(xr + k);
            acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
        }
        acc = w32_sum(acc);
        if (lane == 0) s_part[wave] = acc;
        __syncthreads();
        if (wave == 0) {
            float t = (lane < 4) ? s_part[lane] : 0.0f;
            t = w32_sum(t);
            if (lane == 0) out_shexp_gate[bt] = 1.0f / (1.0f + exp2f(-t * 1.4426950408889634f));
        }
    }
}

// 4b. Softmax(256) + Deterministic Wave32 Top-8 + Weight Renormalization
__global__ void __launch_bounds__(32)
k_moe_softmax_topk8(
    const float* __restrict__ logits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_w,
    int B, int n_experts
) {
    int bt = blockIdx.x, lane = threadIdx.x;
    if (bt >= B) return;
    const float* lg = logits + (size_t)bt * n_experts;

    float v[8];
    float lmax = -1e30f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = lane + i * 32;
        v[i] = (idx < n_experts) ? lg[idx] : -1e30f;
        lmax = fmaxf(lmax, v[i]);
    }
    float gmax = w32_max(lmax);

    float lsum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = lane + i * 32;
        v[i] = (idx < n_experts) ? expf(v[i] - gmax) : 0.0f;
        lsum += v[i];
    }
    float inv_sum = 1.0f / w32_sum(lsum);
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= inv_sum;

    int32_t chosen_id[8];
    float chosen_w[8];
    float w_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float best_v = -1.0f;
        int best_i = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (v[i] > best_v) { best_v = v[i]; best_i = lane + i * 32; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(best_v, off, 32);
            int   oi = __shfl_xor(best_i, off, 32);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        chosen_id[k] = best_i;
        chosen_w[k]  = best_v;
        w_sum += best_v;
        if ((best_i & 31) == lane) {
            int slot_i = best_i >> 5;
            #pragma unroll
            for (int i = 0; i < 8; ++i) { if (i == slot_i) v[i] = -1.0f; }
        }
    }
    if (lane < 8) {
        float renorm = (w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f;
        topk_ids[(size_t)bt * 8 + lane] = chosen_id[lane];
        topk_w[(size_t)bt * 8 + lane]   = chosen_w[lane] * renorm;
    }
}

// 4c. MEGA-FUSED MoE Gate + Up + SwiGLU -> Q8_1 SoA across ALL 9 Experts (shared expert launched FIRST at by=0!)
template <int EXP_KIND, int SHEXP_KIND>
__global__ void __launch_bounds__(256)
k_moe_gate_up_swiglu_q8(
    const void* __restrict__ W_gate_exps,
    const void* __restrict__ W_up_exps,
    const void* __restrict__ W_gate_shexp,
    const void* __restrict__ W_up_shexp,
    const int32_t* __restrict__ topk_ids,
    const uint4* __restrict__ x_qs,
    const float2* __restrict__ x_ds,
    uint4* __restrict__ out_qs,
    float2* __restrict__ out_ds,
    int d_ff, int K
) {
    __shared__ float s_val[32];
    int blk_out = blockIdx.x;
    int by      = blockIdx.y; // 0 = SHARED EXPERT (launched FIRST!), 1..8 = routed experts 0..7!
    int bt      = blockIdx.z;
    int tid     = threadIdx.x;
    int wave    = tid >> 5;
    int lane    = tid & 31;

    int row_base = blk_out * 32;
    int n_sb = K >> 8, nb_x = K >> 5;
    int blk_in_w = lane >> 3, sb = lane & 7;
    const uint4*  xq_b  = x_qs + (size_t)bt * nb_x * 2;
    const float2* xds_b = x_ds + (size_t)bt * nb_x;

    int out_slot = (by == 0) ? 8 : (by - 1);
    auto silu = [](float g) { return g / (1.0f + exp2f(-g * 1.4426950408889634f)); };

    if (by > 0) {
        int eid = topk_ids[(size_t)bt * 8 + (by - 1)];
        size_t rb = row_bytes_k<EXP_KIND>(K);
        size_t e_off = (size_t)eid * d_ff * rb;
        const uint8_t* wg_e = (const uint8_t*)W_gate_exps + e_off;
        const uint8_t* wu_e = (const uint8_t*)W_up_exps   + e_off;

        #pragma unroll 1
        for (int r = 0; r < 4; ++r) {
            int row = row_base + wave * 4 + r;
            const uint8_t* wg = wg_e + (size_t)row * rb;
            const uint8_t* wu = wu_e + (size_t)row * rb;
            float ag = 0.0f, au = 0.0f;
            for (int b = blk_in_w; b < n_sb; b += 4) {
                int xblk = b * 8 + sb;
                uint4 x0 = xq_b[2 * xblk + 0], x1 = xq_b[2 * xblk + 1];
                float2 xds = xds_b[xblk];
                ag += eval_sb_x<EXP_KIND>(wg, b, sb, x0, x1, xds);
                au += eval_sb_x<EXP_KIND>(wu, b, sb, x0, x1, xds);
            }
            float g = w32_sum(ag), u = w32_sum(au);
            if (lane == 0) s_val[wave * 4 + r] = silu(g) * u;
        }
    } else {
        size_t rb = row_bytes_k<SHEXP_KIND>(K);
        const uint8_t* wg_e = (const uint8_t*)W_gate_shexp;
        const uint8_t* wu_e = (const uint8_t*)W_up_shexp;

        #pragma unroll 1
        for (int r = 0; r < 4; ++r) {
            int row = row_base + wave * 4 + r;
            const uint8_t* wg = wg_e + (size_t)row * rb;
            const uint8_t* wu = wu_e + (size_t)row * rb;
            float ag = 0.0f, au = 0.0f;
            for (int b = blk_in_w; b < n_sb; b += 4) {
                int xblk = b * 8 + sb;
                uint4 x0 = xq_b[2 * xblk + 0], x1 = xq_b[2 * xblk + 1];
                float2 xds = xds_b[xblk];
                ag += eval_sb_x<SHEXP_KIND>(wg, b, sb, x0, x1, xds);
                au += eval_sb_x<SHEXP_KIND>(wu, b, sb, x0, x1, xds);
            }
            float g = w32_sum(ag), u = w32_sum(au);
            if (lane == 0) s_val[wave * 4 + r] = silu(g) * u;
        }
    }

    __syncthreads();
    if (wave == 0) {
        float val = s_val[lane];
        float amax = w32_max(fabsf(val));
        float sc = amax / 127.0f;
        float isc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(val * isc)));
        float qsum = w32_sum((float)q);
        uint32_t b0 = (uint32_t)(uint8_t)(int8_t)q;
        uint32_t packed = b0 | (__shfl(b0, lane ^ 1, 32) << 8)
                             | (__shfl(b0, lane ^ 2, 32) << 16)
                             | (__shfl(b0, lane ^ 3, 32) << 24);
        uint32_t w0 = __shfl(packed, 0,  32), w1 = __shfl(packed, 4,  32);
        uint32_t w2 = __shfl(packed, 8,  32), w3 = __shfl(packed, 12, 32);
        uint32_t w4 = __shfl(packed, 16, 32), w5 = __shfl(packed, 20, 32);
        uint32_t w6 = __shfl(packed, 24, 32), w7 = __shfl(packed, 28, 32);
        if (lane == 0) {
            int nb_ff = d_ff >> 5;
            size_t slot_idx = (size_t)bt * 9 + out_slot;
            out_ds[slot_idx * nb_ff + blk_out] = make_float2(sc, sc * qsum);
            out_qs[slot_idx * nb_ff * 2 + 2 * blk_out + 0] = make_uint4(w0, w1, w2, w3);
            out_qs[slot_idx * nb_ff * 2 + 2 * blk_out + 1] = make_uint4(w4, w5, w6, w7);
        }
    }
}

// 4d. MEGA-FUSED MoE Down-Proj + Weighted Reduction + Shared Expert + Residual Add (ZERO K-LOOP, 0 warnings!)
template <int EXP_KIND, int SHEXP_KIND>
__global__ void __launch_bounds__(128)
k_moe_down_weighted_add_k512(
    const void* __restrict__ W_down_exps,
    const void* __restrict__ W_down_shexp,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const float* __restrict__ shexp_gate,
    const uint4* __restrict__ inter_qs,
    const float2* __restrict__ inter_ds,
    float* __restrict__ Y_hidden,
    int N
) {
    __shared__ int32_t s_eid[8];
    __shared__ float   s_ew[8];
    __shared__ float   s_sw;

    int tid = threadIdx.x;
    int bt  = blockIdx.y;
    if (tid < 8) {
        s_eid[tid] = topk_ids[(size_t)bt * 8 + tid];
        s_ew[tid]  = topk_w[(size_t)bt * 8 + tid];
    } else if (tid == 8) {
        s_sw = shexp_gate[bt];
    }
    __syncthreads();

    int wave  = tid >> 5;
    int lane  = tid & 31;
    int half  = lane >> 4;
    int hlane = lane & 15;
    int row   = (blockIdx.x * 4 + wave) * 2 + half;
    if (row >= N) return;

    int blk  = hlane >> 3;
    int sb   = hlane & 7;
    int xblk = hlane;

    constexpr size_t RB_EXP = row_bytes_k<EXP_KIND>(512);
    constexpr size_t RB_SH  = row_bytes_k<SHEXP_KIND>(512);
    const size_t exp_stride = (size_t)N * RB_EXP;

    float total = 0.0f;
    {
        const uint8_t* wr = (const uint8_t*)W_down_shexp + (size_t)row * RB_SH;
        size_t si = (size_t)bt * 9 + 8;
        uint4 x0 = inter_qs[si * 32 + 2 * xblk + 0];
        uint4 x1 = inter_qs[si * 32 + 2 * xblk + 1];
        float2 xds = inter_ds[si * 16 + xblk];
        total = s_sw * eval_sb_x<SHEXP_KIND>(wr, blk, sb, x0, x1, xds);
    }

    #pragma unroll 1
    for (int e = 0; e < 8; ++e) {
        const uint8_t* wr = (const uint8_t*)W_down_exps + (size_t)s_eid[e] * exp_stride + (size_t)row * RB_EXP;
        size_t si = (size_t)bt * 9 + e;
        uint4 x0 = inter_qs[si * 32 + 2 * xblk + 0];
        uint4 x1 = inter_qs[si * 32 + 2 * xblk + 1];
        float2 xds = inter_ds[si * 16 + xblk];
        total = fmaf(s_ew[e], eval_sb_x<EXP_KIND>(wr, blk, sb, x0, x1, xds), total);
    }

    float s = w16_sum(total);
    if (hlane == 0) {
        Y_hidden[(size_t)bt * N + row] += s;
    }
}

// ============================================================================
// 5. Dequantize Any of the 8 Quant Types -> FP16 (Vectorized for rocBLAS Prefill!)
// ============================================================================
static __device__ __forceinline__ void write_i8x4_scaled(__half* dst, int packed, float sc) {
    const int8_t* b = reinterpret_cast<const int8_t*>(&packed);
    dst[0] = __float2half((float)b[0] * sc);
    dst[1] = __float2half((float)b[1] * sc);
    dst[2] = __float2half((float)b[2] * sc);
    dst[3] = __float2half((float)b[3] * sc);
}

template <int KIND>
__global__ void k_moe_dequant_f16(const void* __restrict__ W, __half* __restrict__ dst, size_t n_sb) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t blk = idx >> 3;
    int sb = (int)(idx & 7);
    if (blk >= n_sb) return;
    __half* o = dst + blk * 256 + sb * 32;

    if constexpr (KIND == MK_Q8_0) {
        const raw_q8_0* r = (const raw_q8_0*)W + blk * 8 + sb;
        float d = half_bits_to_float(r->d);
        #pragma unroll
        for (int i = 0; i < 32; ++i) o[i] = __float2half(d * (float)r->qs[i]);
    } else if constexpr (KIND == MK_Q3_K) {
        const raw_q3_k* r = (const raw_q3_k*)W + blk;
        int half_id = sb >> 2, shift = (sb & 3) * 2;
        const uint8_t* qp = r->qs + half_id * 32;
        uint8_t hm_mask = (uint8_t)(1u << sb);
        float d = half_bits_to_float(r->d);
        float d0 = d * (float)get_q3_scale(r->scales, 2 * sb + 0);
        float d1 = d * (float)get_q3_scale(r->scales, 2 * sb + 1);
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            int q = (int)((qp[i] >> shift) & 3) - ((r->hmask[i] & hm_mask) ? 0 : 4);
            o[i] = __float2half(((i < 16) ? d0 : d1) * (float)q);
        }
    } else if constexpr (KIND == MK_Q4_K) {
        const raw_q4_k* r = (const raw_q4_k*)W + blk;
        float d = half_bits_to_float(r->d), dmin = half_bits_to_float(r->dmin);
        uint8_t sc = (sb < 4) ? (r->scales[sb] & 63) : ((r->scales[sb + 4] & 0x0F) | ((r->scales[sb - 4] >> 6) << 4));
        uint8_t m  = (sb < 4) ? (r->scales[sb + 4] & 63) : ((r->scales[sb + 4] >> 4) | ((r->scales[sb] >> 6) << 4));
        float dl = d * (float)sc, ml = dmin * (float)m;
        const uint8_t* qp = r->qs + (sb >> 1) * 32;
        int sh = (sb & 1) ? 4 : 0;
        #pragma unroll
        for (int i = 0; i < 32; ++i) o[i] = __float2half(dl * (float)((qp[i] >> sh) & 0x0F) - ml);
    } else if constexpr (KIND == MK_Q5_K) {
        const raw_q5_k* r = (const raw_q5_k*)W + blk;
        float d = half_bits_to_float(r->d), dmin = half_bits_to_float(r->dmin);
        uint8_t sc = (sb < 4) ? (r->scales[sb] & 63) : ((r->scales[sb + 4] & 0x0F) | ((r->scales[sb - 4] >> 6) << 4));
        uint8_t m  = (sb < 4) ? (r->scales[sb + 4] & 63) : ((r->scales[sb + 4] >> 4) | ((r->scales[sb] >> 6) << 4));
        float dl = d * (float)sc, ml = dmin * (float)m;
        const uint8_t* qp = r->qs + (sb >> 1) * 32;
        int sh = (sb & 1) ? 4 : 0;
        uint8_t hm_mask = (uint8_t)(1u << sb);
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            int q = ((qp[i] >> sh) & 0x0F) | ((r->qh[i] & hm_mask) ? 16 : 0);
            o[i] = __float2half(dl * (float)q - ml);
        }
    } else if constexpr (KIND == MK_Q6_K) {
        const raw_q6_k* r = (const raw_q6_k*)W + blk;
        int half_id = sb >> 2, quad = sb & 3;
        const uint8_t* ql = r->ql + half_id * 64 + ((quad & 1) ? 32 : 0);
        const uint8_t* qh = r->qh + half_id * 32;
        int ql_sh = (quad >= 2) ? 4 : 0, qh_sh = quad * 2;
        float d = half_bits_to_float(r->d);
        float d0 = d * (float)r->scales[2 * sb], d1 = d * (float)r->scales[2 * sb + 1];
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            int q = ((ql[i] >> ql_sh) & 0x0F) | (((qh[i] >> qh_sh) & 0x03) << 4);
            o[i] = __float2half(((i < 16) ? d0 : d1) * (float)(q - 32));
        }
    } else if constexpr (KIND == MK_IQ2_XXS) {
        const raw_iq2_xxs* r = (const raw_iq2_xxs*)W + blk;
        uint2 pack = load_u64(r->qs + sb * 4);
        uint32_t qidx = pack.x, aux32 = pack.y;
        float dl = half_bits_to_float(r->d) * 0.25f * (0.5f + (float)(aux32 >> 28));
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t* gp = reinterpret_cast<const uint32_t*>(c_iq2xxs_grid + ((qidx >> (8 * l)) & 0xFFu));
            uint32_t sbyte = unpack_ksigns8((uint8_t)(aux32 >> (7 * l)));
            write_i8x4_scaled(o + l * 8 + 0, apply_signs_nz(gp[0], sbyte),      dl);
            write_i8x4_scaled(o + l * 8 + 4, apply_signs_nz(gp[1], sbyte >> 4), dl);
        }
    } else if constexpr (KIND == MK_IQ3_XXS) {
        const raw_iq3_xxs* r = (const raw_iq3_xxs*)W + blk;
        uint2 qp = load_u64(r->qs + sb * 8);
        uint32_t q_lo = qp.x, q_hi = qp.y;
        uint32_t aux  = load_u32(r->qs + 64 + sb * 4);
        float sc = half_bits_to_float(r->d) * (0.5f * (float)(aux >> 28) + 0.25f);
        uint32_t sb0 = unpack_ksigns8((uint8_t)(aux));
        uint32_t sb1 = unpack_ksigns8((uint8_t)(aux >> 7));
        uint32_t sb2 = unpack_ksigns8((uint8_t)(aux >> 14));
        uint32_t sb3 = unpack_ksigns8((uint8_t)(aux >> 21));
        write_i8x4_scaled(o +  0, apply_signs_nz(c_iq3xxs_grid[(q_lo >>  0) & 0xFFu], sb0),      sc);
        write_i8x4_scaled(o +  4, apply_signs_nz(c_iq3xxs_grid[(q_lo >>  8) & 0xFFu], sb0 >> 4), sc);
        write_i8x4_scaled(o +  8, apply_signs_nz(c_iq3xxs_grid[(q_lo >> 16) & 0xFFu], sb1),      sc);
        write_i8x4_scaled(o + 12, apply_signs_nz(c_iq3xxs_grid[(q_lo >> 24) & 0xFFu], sb1 >> 4), sc);
        write_i8x4_scaled(o + 16, apply_signs_nz(c_iq3xxs_grid[(q_hi >>  0) & 0xFFu], sb2),      sc);
        write_i8x4_scaled(o + 20, apply_signs_nz(c_iq3xxs_grid[(q_hi >>  8) & 0xFFu], sb2 >> 4), sc);
        write_i8x4_scaled(o + 24, apply_signs_nz(c_iq3xxs_grid[(q_hi >> 16) & 0xFFu], sb3),      sc);
        write_i8x4_scaled(o + 28, apply_signs_nz(c_iq3xxs_grid[(q_hi >> 24) & 0xFFu], sb3 >> 4), sc);
    } else if constexpr (KIND == MK_IQ2_S) {
        const raw_iq2_s* r = (const raw_iq2_s*)W + blk;
        uint32_t qsw = load_u32(r->qs + sb * 4);
        uint32_t sgw = load_u32(r->qs + 32 + sb * 4);
        uint32_t qh = r->qh[sb];
        float d = half_bits_to_float(r->d) * 0.25f;
        float dl0 = d * (0.5f + (float)(r->scales[sb] & 0x0F));
        float dl1 = d * (0.5f + (float)(r->scales[sb] >> 4));
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t* gp = reinterpret_cast<const uint32_t*>(c_iq2s_grid + (((qsw >> (8 * l)) & 0xFFu) | ((qh << (8 - 2 * l)) & 0x300u)));
            float dl = (l < 2) ? dl0 : dl1;
            write_i8x4_scaled(o + l * 8 + 0, apply_signs_nz(gp[0], sgw >> (8 * l)),     dl);
            write_i8x4_scaled(o + l * 8 + 4, apply_signs_nz(gp[1], sgw >> (8 * l + 4)), dl);
        }
    }
}

// ============================================================================
// 6. Device-Pointer `d_pos` Full-Attention Kernels (FP16 / Q8_0 / Q4_0 KV)
// ============================================================================
__global__ void __launch_bounds__(32)
k_moe_qk_norm_imrope_kv_f16_dpos(
    const float* __restrict__ QG_full, const float* __restrict__ K_in, const float* __restrict__ V_in,
    const float* __restrict__ qw, const float* __restrict__ kw,
    float* __restrict__ Q_out, float* __restrict__ Gate_out,
    __half* __restrict__ K_cache, __half* __restrict__ V_cache,
    const int32_t* __restrict__ d_pos_ptr,
    int pos0_imm, int max_ctx, int n_q_heads, int n_kv_heads, float eps, float neg_log2_theta_over_32
) {
    int h = blockIdx.x, bt = blockIdx.y, lane = threadIdx.x;
    int pos = (d_pos_ptr ? *d_pos_ptr : pos0_imm) + bt;
    float freq = (float)pos * exp2f(neg_log2_theta_over_32 * (float)lane);
    float cs, sn;
    __sincosf(freq, &sn, &cs);

    if (h < n_q_heads) {
        const float* src_q = QG_full + ((size_t)bt * n_q_heads + h) * 512;
        const float* src_g = src_q + 256;
        float* dst_q = Q_out    + ((size_t)bt * n_q_heads + h) * 256;
        float* dst_g = Gate_out + ((size_t)bt * n_q_heads + h) * 256;
        float v[8], sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            v[k] = src_q[lane + k * 32];
            sq += v[k] * v[k];
            dst_g[lane + k * 32] = src_g[lane + k * 32];
        }
        float irms = rsqrtf(w32_sum(sq) / 256.0f + eps);
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] *= irms * qw[lane + k * 32];
        dst_q[lane]      = v[0] * cs - v[1] * sn;
        dst_q[lane + 32] = v[0] * sn + v[1] * cs;
        #pragma unroll
        for (int k = 2; k < 8; ++k) dst_q[lane + k * 32] = v[k];
    } else {
        int kvh = h - n_q_heads;
        if (kvh >= n_kv_heads) return;
        const float* src_k = K_in + ((size_t)bt * n_kv_heads + kvh) * 256;
        const float* src_v = V_in + ((size_t)bt * n_kv_heads + kvh) * 256;
        float v[8], sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) { v[k] = src_k[lane + k * 32]; sq += v[k] * v[k]; }
        float irms = rsqrtf(w32_sum(sq) / 256.0f + eps);
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] *= irms * kw[lane + k * 32];
        size_t kv_off = ((size_t)kvh * max_ctx + pos) * 256;
        __half* kc = K_cache + kv_off;
        __half* vc = V_cache + kv_off;
        kc[lane]      = __float2half(v[0] * cs - v[1] * sn);
        kc[lane + 32] = __float2half(v[0] * sn + v[1] * cs);
        #pragma unroll
        for (int k = 2; k < 8; ++k) kc[lane + k * 32] = __float2half(v[k]);
        #pragma unroll
        for (int k = 0; k < 8; ++k) vc[lane + k * 32] = __float2half(src_v[lane + k * 32]);
    }
}

__global__ void __launch_bounds__(256)
k_moe_flash_decode_f16_stage1_dpos(
    const float* __restrict__ Q, const __half* __restrict__ K_cache, const __half* __restrict__ V_cache,
    float* __restrict__ partial_O, float* __restrict__ partial_ml,
    const int32_t* __restrict__ d_pos_ptr,
    int pos0_imm, int max_ctx, int n_q_heads, int n_kv_heads, int n_splits, float scale
) {
    int kvh = blockIdx.x, sp = blockIdx.y, bt = blockIdx.z;
    int lane = threadIdx.x;
    int gqa = n_q_heads / n_kv_heads;
    int qh = kvh * gqa + threadIdx.y;
    if (qh >= n_q_heads) return;

    int seq_len = (d_pos_ptr ? *d_pos_ptr : pos0_imm) + bt + 1;
    int chunk = (seq_len + n_splits - 1) / n_splits;
    int t_start = sp * chunk, t_end = min(seq_len, t_start + chunk);

    const float* qp = Q + ((size_t)bt * n_q_heads + qh) * 256 + lane * 8;
    float4 qa = *reinterpret_cast<const float4*>(qp + 0), qb = *reinterpret_cast<const float4*>(qp + 4);
    const float qs = scale * 1.4426950408889634f;
    qa.x *= qs; qa.y *= qs; qa.z *= qs; qa.w *= qs;
    qb.x *= qs; qb.y *= qs; qb.z *= qs; qb.w *= qs;

    float m = -1e30f, l = 0.0f;
    float4 oa = make_float4(0, 0, 0, 0), ob = make_float4(0, 0, 0, 0);
    const __half* kp = K_cache + ((size_t)kvh * max_ctx + t_start) * 256 + lane * 8;
    const __half* vp = V_cache + ((size_t)kvh * max_ctx + t_start) * 256 + lane * 8;

    for (int t = t_start; t < t_end; ++t) {
        uint4 kpk = *reinterpret_cast<const uint4*>(kp);
        uint4 vpk = *reinterpret_cast<const uint4*>(vp);
        kp += 256; vp += 256;
        float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&kpk.x));
        float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&kpk.y));
        float2 k2 = __half22float2(*reinterpret_cast<const __half2*>(&kpk.z));
        float2 k3 = __half22float2(*reinterpret_cast<const __half2*>(&kpk.w));
        float dot = fmaf(qa.x, k0.x, fmaf(qa.y, k0.y, fmaf(qa.z, k1.x, fmaf(qa.w, k1.y,
                    fmaf(qb.x, k2.x, fmaf(qb.y, k2.y, fmaf(qb.z, k3.x, qb.w * k3.y)))))));
        float score = w32_sum(dot);
        float m_new = fmaxf(m, score);
        float alpha = exp2f(m - m_new);
        float p     = exp2f(score - m_new);
        l = fmaf(l, alpha, p);
        m = m_new;
        float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&vpk.x));
        float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&vpk.y));
        float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&vpk.z));
        float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&vpk.w));
        oa.x = fmaf(oa.x, alpha, p * v0.x); oa.y = fmaf(oa.y, alpha, p * v0.y);
        oa.z = fmaf(oa.z, alpha, p * v1.x); oa.w = fmaf(oa.w, alpha, p * v1.y);
        ob.x = fmaf(ob.x, alpha, p * v2.x); ob.y = fmaf(ob.y, alpha, p * v2.y);
        ob.z = fmaf(ob.z, alpha, p * v3.x); ob.w = fmaf(ob.w, alpha, p * v3.y);
    }
    size_t oi = ((size_t)bt * n_q_heads + qh) * n_splits + sp;
    *reinterpret_cast<float4*>(partial_O + oi * 256 + lane * 8 + 0) = oa;
    *reinterpret_cast<float4*>(partial_O + oi * 256 + lane * 8 + 4) = ob;
    if (lane == 0) { partial_ml[oi * 2 + 0] = m; partial_ml[oi * 2 + 1] = l; }
}

template <int KV_TYPE>
__global__ void __launch_bounds__(32)
k_moe_qk_norm_imrope_kv_quant_dpos(
    const float* __restrict__ QG_full, const float* __restrict__ K_in, const float* __restrict__ V_in,
    const float* __restrict__ qw, const float* __restrict__ kw,
    float* __restrict__ Q_out, float* __restrict__ Gate_out,
    uint8_t* __restrict__ K_cache, __half* __restrict__ K_scale,
    uint8_t* __restrict__ V_cache, __half* __restrict__ V_scale,
    const int32_t* __restrict__ d_pos_ptr,
    int pos0_imm, int max_ctx, int n_q_heads, int n_kv_heads, float eps, float neg_log2_theta_over_32
) {
    int h = blockIdx.x, bt = blockIdx.y, lane = threadIdx.x;
    int pos = (d_pos_ptr ? *d_pos_ptr : pos0_imm) + bt;
    int d0 = lane * 8;
    auto apply_rope = [&](float (&v)[8]) {
        float partner[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) partner[k] = __shfl(v[k], lane ^ 4, 32);
        if (lane < 8) {
            int base_r = (lane & 3) * 8;
            bool is_hi = (lane >= 4);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float freq = (float)pos * exp2f(neg_log2_theta_over_32 * (float)(base_r + k));
                float sn, cs;
                __sincosf(freq, &sn, &cs);
                v[k] = is_hi ? (partner[k] * sn + v[k] * cs) : (v[k] * cs - partner[k] * sn);
            }
        }
    };
    if (h < n_q_heads) {
        const float* src_q = QG_full + ((size_t)bt * n_q_heads + h) * 512 + d0;
        const float* src_g = src_q + 256;
        float* dst_q = Q_out + ((size_t)bt * n_q_heads + h) * 256 + d0;
        float* dst_g = Gate_out + ((size_t)bt * n_q_heads + h) * 256 + d0;
        float4 qa = *reinterpret_cast<const float4*>(src_q + 0), qb = *reinterpret_cast<const float4*>(src_q + 4);
        *reinterpret_cast<float4*>(dst_g + 0) = *reinterpret_cast<const float4*>(src_g + 0);
        *reinterpret_cast<float4*>(dst_g + 4) = *reinterpret_cast<const float4*>(src_g + 4);
        float sq = w32_sum(qa.x*qa.x + qa.y*qa.y + qa.z*qa.z + qa.w*qa.w + qb.x*qb.x + qb.y*qb.y + qb.z*qb.z + qb.w*qb.w);
        float irms = rsqrtf(sq / 256.0f + eps);
        float4 wa = *reinterpret_cast<const float4*>(qw + d0 + 0), wb = *reinterpret_cast<const float4*>(qw + d0 + 4);
        float v[8] = { qa.x*irms*wa.x, qa.y*irms*wa.y, qa.z*irms*wa.z, qa.w*irms*wa.w,
                       qb.x*irms*wb.x, qb.y*irms*wb.y, qb.z*irms*wb.z, qb.w*irms*wb.w };
        apply_rope(v);
        *reinterpret_cast<float4*>(dst_q + 0) = make_float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<float4*>(dst_q + 4) = make_float4(v[4], v[5], v[6], v[7]);
    } else {
        int kvh = h - n_q_heads;
        if (kvh >= n_kv_heads) return;
        const float* src_k = K_in + ((size_t)bt * n_kv_heads + kvh) * 256 + d0;
        const float* src_v = V_in + ((size_t)bt * n_kv_heads + kvh) * 256 + d0;
        float4 ka = *reinterpret_cast<const float4*>(src_k + 0), kb = *reinterpret_cast<const float4*>(src_k + 4);
        float sq = w32_sum(ka.x*ka.x + ka.y*ka.y + ka.z*ka.z + ka.w*ka.w + kb.x*kb.x + kb.y*kb.y + kb.z*kb.z + kb.w*kb.w);
        float irms = rsqrtf(sq / 256.0f + eps);
        float4 wa = *reinterpret_cast<const float4*>(kw + d0 + 0), wb = *reinterpret_cast<const float4*>(kw + d0 + 4);
        float kv[8] = { ka.x*irms*wa.x, ka.y*irms*wa.y, ka.z*irms*wa.z, ka.w*irms*wa.w,
                        kb.x*irms*wb.x, kb.y*irms*wb.y, kb.z*irms*wb.z, kb.w*irms*wb.w };
        apply_rope(kv);
        float4 va = *reinterpret_cast<const float4*>(src_v + 0), vb = *reinterpret_cast<const float4*>(src_v + 4);
        float vv[8] = { va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w };
        int sub_blk = lane >> 2, sub_lane = lane & 3;
        size_t tok_idx = (size_t)kvh * max_ctx + pos;
        auto quant_store = [&](const float (&vec)[8], uint8_t* dst_c, __half* dst_s) {
            float lmax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) lmax = fmaxf(lmax, fabsf(vec[i]));
            lmax = fmaxf(lmax, __shfl_xor(lmax, 2, 32));
            lmax = fmaxf(lmax, __shfl_xor(lmax, 1, 32));
            if constexpr (KV_TYPE == 1) {
                float sc = lmax / 127.0f, isc = (lmax > 0.0f) ? (127.0f / lmax) : 0.0f;
                uint32_t w0 = 0, w1 = 0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    w0 |= ((uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(vec[i] * isc)))) << (i * 8);
                    w1 |= ((uint32_t)(uint8_t)(int8_t)max(-127, min(127, __float2int_rn(vec[i + 4] * isc)))) << (i * 8);
                }
                *reinterpret_cast<uint2*>(dst_c + tok_idx * 256 + lane * 8) = make_uint2(w0, w1);
                if (sub_lane == 0) dst_s[tok_idx * 8 + sub_blk] = __float2half(sc);
            } else {
                float sc = lmax / 7.0f, isc = (lmax > 0.0f) ? (7.0f / lmax) : 0.0f;
                uint32_t w = 0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) w |= ((uint32_t)max(0, min(15, __float2int_rn(vec[i] * isc) + 8))) << (i * 4);
                *reinterpret_cast<uint32_t*>(dst_c + tok_idx * 128 + lane * 4) = w;
                if (sub_lane == 0) dst_s[tok_idx * 8 + sub_blk] = __float2half(sc);
            }
        };
        quant_store(kv, K_cache, K_scale);
        quant_store(vv, V_cache, V_scale);
    }
}

template <int KV_TYPE>
__global__ void __launch_bounds__(256)
k_moe_flash_decode_quant_stage1_dpos(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ K_cache, const __half* __restrict__ K_scale,
    const uint8_t* __restrict__ V_cache, const __half* __restrict__ V_scale,
    float* __restrict__ partial_O, float* __restrict__ partial_ml,
    const int32_t* __restrict__ d_pos_ptr,
    int pos0_imm, int max_ctx, int n_q_heads, int n_kv_heads, int n_splits, float scale
) {
    int kvh = blockIdx.x, sp = blockIdx.y, bt = blockIdx.z;
    int lane = threadIdx.x, sub_blk = lane >> 2;
    int gqa = n_q_heads / n_kv_heads;
    int qh = kvh * gqa + threadIdx.y;
    if (qh >= n_q_heads) return;

    int seq_len = (d_pos_ptr ? *d_pos_ptr : pos0_imm) + bt + 1;
    int chunk = (seq_len + n_splits - 1) / n_splits;
    int t_start = sp * chunk, t_end = min(seq_len, t_start + chunk);

    const float* qp = Q + ((size_t)bt * n_q_heads + qh) * 256 + lane * 8;
    float4 qa = *reinterpret_cast<const float4*>(qp + 0), qb = *reinterpret_cast<const float4*>(qp + 4);
    const float qs = scale * 1.4426950408889634f;
    qa.x *= qs; qa.y *= qs; qa.z *= qs; qa.w *= qs;
    qb.x *= qs; qb.y *= qs; qb.z *= qs; qb.w *= qs;

    float m = -1e30f, l = 0.0f;
    float4 oa = make_float4(0, 0, 0, 0), ob = make_float4(0, 0, 0, 0);
    size_t base_tok = (size_t)kvh * max_ctx + t_start;
    constexpr int STRIDE = (KV_TYPE == 1) ? 256 : 128;
    constexpr int LOFF   = (KV_TYPE == 1) ? 8   : 4;
    const uint8_t* kp = K_cache + base_tok * STRIDE + lane * LOFF;
    const uint8_t* vp = V_cache + base_tok * STRIDE + lane * LOFF;
    const __half*  ks = K_scale + base_tok * 8 + sub_blk;
    const __half*  vs = V_scale + base_tok * 8 + sub_blk;

    for (int t = t_start; t < t_end; ++t) {
        float ksc = __half2float(*ks), vsc = __half2float(*vs);
        ks += 8; vs += 8;
        float dot = 0.0f;
        if constexpr (KV_TYPE == 1) {
            uint2 kw = *reinterpret_cast<const uint2*>(kp);
            const int8_t* kb0 = reinterpret_cast<const int8_t*>(&kw.x);
            const int8_t* kb1 = reinterpret_cast<const int8_t*>(&kw.y);
            dot = ksc * (fmaf(qa.x, (float)kb0[0], fmaf(qa.y, (float)kb0[1], fmaf(qa.z, (float)kb0[2], fmaf(qa.w, (float)kb0[3],
                         fmaf(qb.x, (float)kb1[0], fmaf(qb.y, (float)kb1[1], fmaf(qb.z, (float)kb1[2], qb.w * (float)kb1[3]))))))));
        } else {
            uint32_t kw = *reinterpret_cast<const uint32_t*>(kp);
            dot = ksc * (fmaf(qa.x, (float)((int)((kw >>  0) & 15) - 8), fmaf(qa.y, (float)((int)((kw >>  4) & 15) - 8),
                         fmaf(qa.z, (float)((int)((kw >>  8) & 15) - 8), fmaf(qa.w, (float)((int)((kw >> 12) & 15) - 8),
                         fmaf(qb.x, (float)((int)((kw >> 16) & 15) - 8), fmaf(qb.y, (float)((int)((kw >> 20) & 15) - 8),
                         fmaf(qb.z, (float)((int)((kw >> 24) & 15) - 8), qb.w * (float)((int)((kw >> 28) & 15) - 8)))))))));
        }
        kp += STRIDE;
        float score = w32_sum(dot);
        float m_new = fmaxf(m, score);
        float alpha = exp2f(m - m_new);
        float p     = exp2f(score - m_new);
        l = fmaf(l, alpha, p);
        m = m_new;
        float pv = p * vsc;
        if constexpr (KV_TYPE == 1) {
            uint2 vw = *reinterpret_cast<const uint2*>(vp);
            const int8_t* vb0 = reinterpret_cast<const int8_t*>(&vw.x);
            const int8_t* vb1 = reinterpret_cast<const int8_t*>(&vw.y);
            oa.x = fmaf(oa.x, alpha, pv * (float)vb0[0]); oa.y = fmaf(oa.y, alpha, pv * (float)vb0[1]);
            oa.z = fmaf(oa.z, alpha, pv * (float)vb0[2]); oa.w = fmaf(oa.w, alpha, pv * (float)vb0[3]);
            ob.x = fmaf(ob.x, alpha, pv * (float)vb1[0]); ob.y = fmaf(ob.y, alpha, pv * (float)vb1[1]);
            ob.z = fmaf(ob.z, alpha, pv * (float)vb1[2]); ob.w = fmaf(ob.w, alpha, pv * (float)vb1[3]);
        } else {
            uint32_t vw = *reinterpret_cast<const uint32_t*>(vp);
            oa.x = fmaf(oa.x, alpha, pv * (float)((int)((vw >>  0) & 15) - 8));
            oa.y = fmaf(oa.y, alpha, pv * (float)((int)((vw >>  4) & 15) - 8));
            oa.z = fmaf(oa.z, alpha, pv * (float)((int)((vw >>  8) & 15) - 8));
            oa.w = fmaf(oa.w, alpha, pv * (float)((int)((vw >> 12) & 15) - 8));
            ob.x = fmaf(ob.x, alpha, pv * (float)((int)((vw >> 16) & 15) - 8));
            ob.y = fmaf(ob.y, alpha, pv * (float)((int)((vw >> 20) & 15) - 8));
            ob.z = fmaf(ob.z, alpha, pv * (float)((int)((vw >> 24) & 15) - 8));
            ob.w = fmaf(ob.w, alpha, pv * (float)((int)((vw >> 28) & 15) - 8));
        }
        vp += STRIDE;
    }
    size_t oi = ((size_t)bt * n_q_heads + qh) * n_splits + sp;
    *reinterpret_cast<float4*>(partial_O + oi * 256 + lane * 8 + 0) = oa;
    *reinterpret_cast<float4*>(partial_O + oi * 256 + lane * 8 + 4) = ob;
    if (lane == 0) { partial_ml[oi * 2 + 0] = m; partial_ml[oi * 2 + 1] = l; }
}

__global__ void __launch_bounds__(256)
k_moe_flash_merge_gated_q8_1(
    const float* __restrict__ partial_O, const float* __restrict__ partial_ml,
    const float* __restrict__ Gate,
    uint4* __restrict__ out_qs, float2* __restrict__ out_ds, __half* __restrict__ out_f16,
    int n_q_heads, int n_kv_heads, int n_splits
) {
    int kvh = blockIdx.x, bt = blockIdx.y, lane = threadIdx.x;
    int gqa = n_q_heads / n_kv_heads;
    int qh = kvh * gqa + threadIdx.y;
    if (qh >= n_q_heads) return;
    size_t base = ((size_t)bt * n_q_heads + qh) * n_splits;
    float m_max = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) m_max = fmaxf(m_max, partial_ml[(base + sp) * 2]);
    float l_tot = 0.0f;
    float4 oa = make_float4(0, 0, 0, 0), ob = make_float4(0, 0, 0, 0);
    for (int sp = 0; sp < n_splits; ++sp) {
        float ms = partial_ml[(base + sp) * 2], ls = partial_ml[(base + sp) * 2 + 1];
        if (ls <= 0.0f) continue;
        float w = exp2f(ms - m_max);
        l_tot += ls * w;
        float4 sa = *reinterpret_cast<const float4*>(partial_O + (base + sp) * 256 + lane * 8 + 0);
        float4 sb = *reinterpret_cast<const float4*>(partial_O + (base + sp) * 256 + lane * 8 + 4);
        oa.x = fmaf(sa.x, w, oa.x); oa.y = fmaf(sa.y, w, oa.y); oa.z = fmaf(sa.z, w, oa.z); oa.w = fmaf(sa.w, w, oa.w);
        ob.x = fmaf(sb.x, w, ob.x); ob.y = fmaf(sb.y, w, ob.y); ob.z = fmaf(sb.z, w, ob.z); ob.w = fmaf(sb.w, w, ob.w);
    }
    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    size_t goff = ((size_t)bt * n_q_heads + qh) * 256 + lane * 8;
    float4 ga = *reinterpret_cast<const float4*>(Gate + goff + 0), gb = *reinterpret_cast<const float4*>(Gate + goff + 4);
    auto sig = [](float x) { return 1.0f / (1.0f + exp2f(-x * 1.4426950408889634f)); };
    float v[8] = {
        oa.x * inv_l * sig(ga.x), oa.y * inv_l * sig(ga.y), oa.z * inv_l * sig(ga.z), oa.w * inv_l * sig(ga.w),
        ob.x * inv_l * sig(gb.x), ob.y * inv_l * sig(gb.y), ob.z * inv_l * sig(gb.z), ob.w * inv_l * sig(gb.w)
    };
    if (out_f16) {
        __half* dh = out_f16 + goff;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dh[i] = __float2half(v[i]);
    }
    int sub_blk = lane >> 2, sub_lane = lane & 3;
    float lmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) lmax = fmaxf(lmax, fabsf(v[i]));
    lmax = fmaxf(lmax, __shfl_xor(lmax, 2, 32));
    lmax = fmaxf(lmax, __shfl_xor(lmax, 1, 32));
    float sc = lmax / 127.0f, isc = (lmax > 0.0f) ? (127.0f / lmax) : 0.0f;
    uint32_t qw0 = 0, qw1 = 0;
    float lsum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q0 = max(-127, min(127, __float2int_rn(v[i] * isc)));
        int q1 = max(-127, min(127, __float2int_rn(v[i + 4] * isc)));
        lsum += (float)(q0 + q1);
        qw0 |= ((uint32_t)(uint8_t)(int8_t)q0) << (i * 8);
        qw1 |= ((uint32_t)(uint8_t)(int8_t)q1) << (i * 8);
    }
    lsum += __shfl_xor(lsum, 2, 32);
    lsum += __shfl_xor(lsum, 1, 32);
    int bl = sub_blk * 4;
    uint32_t w0 = __shfl(qw0, bl + 0, 32), w1 = __shfl(qw1, bl + 0, 32);
    uint32_t w2 = __shfl(qw0, bl + 1, 32), w3 = __shfl(qw1, bl + 1, 32);
    uint32_t w4 = __shfl(qw0, bl + 2, 32), w5 = __shfl(qw1, bl + 2, 32);
    uint32_t w6 = __shfl(qw0, bl + 3, 32), w7 = __shfl(qw1, bl + 3, 32);
    if (sub_lane == 0) {
        int nb_tot = n_q_heads * 8;
        int bi = qh * 8 + sub_blk;
        out_ds[(size_t)bt * nb_tot + bi] = make_float2(sc, sc * lsum);
        out_qs[(size_t)bt * nb_tot * 2 + 2 * bi + 0] = make_uint4(w0, w1, w2, w3);
        out_qs[(size_t)bt * nb_tot * 2 + 2 * bi + 1] = make_uint4(w4, w5, w6, w7);
    }
}

// Zero-bubble pinned-host-ring completion writer + state advance inside static hipGraph!
// h_ring_dev[0] = completed_seq (monotonic counter), h_ring_dev[1 + (seq & 255)] = generated token!
__global__ void k_moe_advance_state(
    int32_t* d_pos, int32_t* d_tok_cur, const int32_t* d_out_tok,
    int32_t* d_seq_dev, int32_t* h_ring_dev, int copy_tok
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int32_t tok = d_out_tok ? *d_out_tok : 0;
        if (d_pos) *d_pos += 1;
        if (copy_tok && d_tok_cur) *d_tok_cur = tok;
        if (d_seq_dev && h_ring_dev) {
            int32_t s = *d_seq_dev + 1;
            *d_seq_dev = s;
            h_ring_dev[1 + (s & 255)] = tok;
            __threadfence_system();
            h_ring_dev[0] = s;
        }
    }
}

// ============================================================================
// Dispatch Helpers & Extern "C" Launchers
// ============================================================================
template <int KIND>
static void dispatch_dense_gemv(const void* W, const void* xq, const void* xds, float* Y, int B, int N, int K, bool add_res, hipStream_t st) {
    if (B == 1) {
        dim3 g2((N + 7) / 8);
        if (add_res) hipLaunchKernelGGL((k_moe_dense_gemv_b1_2row<KIND, true>),  g2, dim3(128), 0, st, W, (const uint4*)xq, (const float2*)xds, Y, N, K);
        else         hipLaunchKernelGGL((k_moe_dense_gemv_b1_2row<KIND, false>), g2, dim3(128), 0, st, W, (const uint4*)xq, (const float2*)xds, Y, N, K);
        return;
    }
    dim3 g((N + 3) / 4);
    auto go = [&](auto bt) {
        constexpr int BC = decltype(bt)::value;
        if (add_res) hipLaunchKernelGGL((k_moe_dense_gemv_batched<KIND, BC, true>),  g, dim3(128), 0, st, W, (const uint4*)xq, (const float2*)xds, Y, N, K);
        else         hipLaunchKernelGGL((k_moe_dense_gemv_batched<KIND, BC, false>), g, dim3(128), 0, st, W, (const uint4*)xq, (const float2*)xds, Y, N, K);
    };
    if      (B == 2) go(std::integral_constant<int, 2>{});
    else if (B == 3) go(std::integral_constant<int, 3>{});
    else if (B == 4) go(std::integral_constant<int, 4>{});
    else if (B == 5) go(std::integral_constant<int, 5>{});
    else if (B == 6) go(std::integral_constant<int, 6>{});
    else if (B == 7) go(std::integral_constant<int, 7>{});
    else if (B == 8) go(std::integral_constant<int, 8>{});
    else {
        for (int b0 = 0; b0 < B; b0 += 8) {
            int ch = (B - b0 < 8) ? (B - b0) : 8;
            int nb_x = K >> 5;
            dispatch_dense_gemv<KIND>(W, (const uint4*)xq + (size_t)b0 * nb_x * 2, (const float2*)xds + (size_t)b0 * nb_x,
                                      Y + (size_t)b0 * N, ch, N, K, add_res, st);
        }
    }
}

template <int EK, int SK>
static void dispatch_moe_ffn_pair(
    const void* W_ge, const void* W_ue, const void* W_de,
    const void* W_gs, const void* W_us, const void* W_ds,
    const int32_t* topk_ids, const float* topk_w, const float* shexp_gate,
    const void* x_qs, const void* x_ds, void* inter_qs, void* inter_ds, float* /*unused*/,
    float* Y_hidden, int B, int N, int d_ff, int K, hipStream_t st
) {
    dim3 g_gu(d_ff / 32, 9, B);
    hipLaunchKernelGGL((k_moe_gate_up_swiglu_q8<EK, SK>), g_gu, dim3(256), 0, st,
                       W_ge, W_ue, W_gs, W_us, topk_ids, (const uint4*)x_qs, (const float2*)x_ds,
                       (uint4*)inter_qs, (float2*)inter_ds, d_ff, K);
    dim3 g_dn((N + 7) / 8, B);
    hipLaunchKernelGGL((k_moe_down_weighted_add_k512<EK, SK>), g_dn, dim3(128), 0, st,
                       W_de, W_ds, topk_ids, topk_w, shexp_gate, (const uint4*)inter_qs, (const float2*)inter_ds,
                       Y_hidden, N);
}

} // namespace squid_moe

extern "C" {

void launch_moe_dense_gemv(int kind, const void* W, const void* xq, const void* xds, float* Y, int B, int N, int K, bool add_res, hipStream_t st) {
    using namespace squid_moe;
    switch (kind) {
        case MK_Q8_0:    dispatch_dense_gemv<MK_Q8_0>   (W, xq, xds, Y, B, N, K, add_res, st); break;
        case MK_Q3_K:    dispatch_dense_gemv<MK_Q3_K>   (W, xq, xds, Y, B, N, K, add_res, st); break;
        case MK_Q4_K:    dispatch_dense_gemv<MK_Q4_K>   (W, xq, xds, Y, B, N, K, add_res, st); break;
        case MK_Q5_K:    dispatch_dense_gemv<MK_Q5_K>   (W, xq, xds, Y, B, N, K, add_res, st); break;
        case MK_Q6_K:    dispatch_dense_gemv<MK_Q6_K>   (W, xq, xds, Y, B, N, K, add_res, st); break;
        case MK_IQ2_XXS: dispatch_dense_gemv<MK_IQ2_XXS>(W, xq, xds, Y, B, N, K, add_res, st); break;
        case MK_IQ3_XXS: dispatch_dense_gemv<MK_IQ3_XXS>(W, xq, xds, Y, B, N, K, add_res, st); break;
        case MK_IQ2_S:   dispatch_dense_gemv<MK_IQ2_S>  (W, xq, xds, Y, B, N, K, add_res, st); break;
    }
}

void launch_moe_fa_qkv_b1(
    int kind, const void* Wq, const void* Wk, const void* Wv,
    const void* xq, const void* xds, float* Yq, float* Yk, float* Yv,
    int N_q, int N_k, int N_v, int K, hipStream_t st
) {
    using namespace squid_moe;
    dim3 g((N_q + N_k + N_v) / 8);
    if      (kind == MK_Q3_K) hipLaunchKernelGGL((k_moe_fa_qkv_b1_fused<MK_Q3_K>), g, dim3(128), 0, st, Wq, Wk, Wv, (const uint4*)xq, (const float2*)xds, Yq, Yk, Yv, N_q, N_k, N_v, K);
    else if (kind == MK_Q4_K) hipLaunchKernelGGL((k_moe_fa_qkv_b1_fused<MK_Q4_K>), g, dim3(128), 0, st, Wq, Wk, Wv, (const uint4*)xq, (const float2*)xds, Yq, Yk, Yv, N_q, N_k, N_v, K);
    else if (kind == MK_Q5_K) hipLaunchKernelGGL((k_moe_fa_qkv_b1_fused<MK_Q5_K>), g, dim3(128), 0, st, Wq, Wk, Wv, (const uint4*)xq, (const float2*)xds, Yq, Yk, Yv, N_q, N_k, N_v, K);
    else if (kind == MK_Q6_K) hipLaunchKernelGGL((k_moe_fa_qkv_b1_fused<MK_Q6_K>), g, dim3(128), 0, st, Wq, Wk, Wv, (const uint4*)xq, (const float2*)xds, Yq, Yk, Yv, N_q, N_k, N_v, K);
}

void launch_moe_gdn_qkv_gate_ab_b1(
    int qkv_kind, int ab_kind,
    const void* W_qkv, const void* W_gate, const void* W_a, const void* W_b,
    const void* xq, const void* xds, const float* x_f32,
    float* Y_qkv, float* Y_gate, float* Y_a, float* Y_b,
    int N_qkv, int N_gate, int N_ab, int K, hipStream_t st
) {
    using namespace squid_moe;
    dim3 g((N_qkv + N_gate) / 8 + (2 * N_ab + 3) / 4);
    if      (qkv_kind == MK_Q6_K && ab_kind == MK_F32)  hipLaunchKernelGGL((k_moe_gdn_qkv_gate_ab_b1_fused<MK_Q6_K, MK_F32>),  g, dim3(128), 0, st, W_qkv, W_gate, W_a, W_b, (const uint4*)xq, (const float2*)xds, x_f32, Y_qkv, Y_gate, Y_a, Y_b, N_qkv, N_gate, N_ab, K);
    else if (qkv_kind == MK_Q5_K && ab_kind == MK_F32)  hipLaunchKernelGGL((k_moe_gdn_qkv_gate_ab_b1_fused<MK_Q5_K, MK_F32>),  g, dim3(128), 0, st, W_qkv, W_gate, W_a, W_b, (const uint4*)xq, (const float2*)xds, x_f32, Y_qkv, Y_gate, Y_a, Y_b, N_qkv, N_gate, N_ab, K);
    else if (qkv_kind == MK_Q3_K && ab_kind == MK_Q3_K) hipLaunchKernelGGL((k_moe_gdn_qkv_gate_ab_b1_fused<MK_Q3_K, MK_Q3_K>), g, dim3(128), 0, st, W_qkv, W_gate, W_a, W_b, (const uint4*)xq, (const float2*)xds, x_f32, Y_qkv, Y_gate, Y_a, Y_b, N_qkv, N_gate, N_ab, K);
    else if (qkv_kind == MK_Q4_K && ab_kind == MK_Q4_K) hipLaunchKernelGGL((k_moe_gdn_qkv_gate_ab_b1_fused<MK_Q4_K, MK_Q4_K>), g, dim3(128), 0, st, W_qkv, W_gate, W_a, W_b, (const uint4*)xq, (const float2*)xds, x_f32, Y_qkv, Y_gate, Y_a, Y_b, N_qkv, N_gate, N_ab, K);
    else if (qkv_kind == MK_Q3_K && ab_kind == MK_F32)  hipLaunchKernelGGL((k_moe_gdn_qkv_gate_ab_b1_fused<MK_Q3_K, MK_F32>),  g, dim3(128), 0, st, W_qkv, W_gate, W_a, W_b, (const uint4*)xq, (const float2*)xds, x_f32, Y_qkv, Y_gate, Y_a, Y_b, N_qkv, N_gate, N_ab, K);
    else if (qkv_kind == MK_Q4_K && ab_kind == MK_F32)  hipLaunchKernelGGL((k_moe_gdn_qkv_gate_ab_b1_fused<MK_Q4_K, MK_F32>),  g, dim3(128), 0, st, W_qkv, W_gate, W_a, W_b, (const uint4*)xq, (const float2*)xds, x_f32, Y_qkv, Y_gate, Y_a, Y_b, N_qkv, N_gate, N_ab, K);
}

void launch_moe_gdn_fused_b1(
    const float* qkv_in, const float* conv_w, float* conv_state, float* conv_out,
    const float* alpha_raw, const float* beta_raw, const float* ssm_a, const float* dt_bias,
    float* S_state, const float* z_gate, const float* ssm_norm,
    void* out_qs, void* out_ds,
    int C, int n_k_heads, int n_v_heads, float eps, hipStream_t st
) {
    hipLaunchKernelGGL(squid_moe::k_moe_gdn_conv_l2_b1, dim3(C / 128), dim3(32), 0, st,
                       qkv_in, conv_w, conv_state, conv_out, C, n_k_heads, eps);
    hipLaunchKernelGGL(squid_moe::k_moe_gdn_recur_norm_q8_b1, dim3(n_v_heads), dim3(256), 0, st,
                       conv_out, alpha_raw, beta_raw, ssm_a, dt_bias, S_state, z_gate, ssm_norm,
                       (uint4*)out_qs, (float2*)out_ds, n_k_heads, n_v_heads, eps);
}

void launch_moe_ab_f32(const float* W_a, const float* W_b, const float* X, float* Y_a, float* Y_b, int B, int N, int K, hipStream_t st) {
    hipLaunchKernelGGL(squid_moe::k_moe_ab_f32_fused, dim3(2 * N, B), dim3(256), 0, st, W_a, W_b, X, Y_a, Y_b, B, N, K);
}

void launch_moe_ab_quant(int kind, const void* W_a, const void* W_b, const void* xq, const void* xds, float* Y_a, float* Y_b, int B, int N, int K, hipStream_t st) {
    using namespace squid_moe;
    dim3 g((2 * N + 1) / 2, B);
    if      (kind == MK_Q3_K) hipLaunchKernelGGL((k_moe_ab_quant_fused<MK_Q3_K>), g, dim3(64), 0, st, W_a, W_b, (const uint4*)xq, (const float2*)xds, Y_a, Y_b, B, N, K);
    else if (kind == MK_Q4_K) hipLaunchKernelGGL((k_moe_ab_quant_fused<MK_Q4_K>), g, dim3(64), 0, st, W_a, W_b, (const uint4*)xq, (const float2*)xds, Y_a, Y_b, B, N, K);
    else if (kind == MK_Q5_K) hipLaunchKernelGGL((k_moe_ab_quant_fused<MK_Q5_K>), g, dim3(64), 0, st, W_a, W_b, (const uint4*)xq, (const float2*)xds, Y_a, Y_b, B, N, K);
    else if (kind == MK_Q6_K) hipLaunchKernelGGL((k_moe_ab_quant_fused<MK_Q6_K>), g, dim3(64), 0, st, W_a, W_b, (const uint4*)xq, (const float2*)xds, Y_a, Y_b, B, N, K);
}

void launch_moe_embed(int kind, const void* emb, const int32_t* toks, float* out, int B, int d_model, hipStream_t st) {
    int n_sub = d_model >> 5;
    dim3 g((n_sub + 63) / 64, B);
    if (kind == squid_moe::MK_Q6_K)
        hipLaunchKernelGGL(squid_moe::k_moe_embed_q6_k, g, dim3(64), 0, st, (const squid_moe::raw_q6_k*)emb, toks, out, B, d_model);
    else if (kind == squid_moe::MK_Q3_K)
        hipLaunchKernelGGL(squid_moe::k_moe_embed_q3_k, g, dim3(64), 0, st, (const squid_moe::raw_q3_k*)emb, toks, out, B, d_model);
}

void launch_moe_norm_router_and_ffn_b1(
    int exp_kind, int shexp_kind,
    const float* hidden, const float* norm_w,
    const void* W_router_f16, const float* W_shexp_gate,
    const void* W_ge, const void* W_ue, const void* W_de,
    const void* W_gs, const void* W_us, const void* W_ds,
    void* x_qs, void* x_ds,
    float* d_router_logits, int32_t* d_topk_ids, float* d_topk_w, float* d_shexp_gate,
    void* d_inter_qs, void* d_inter_ds, float* d_shexp_f32, float* Y_hidden,
    int d_model, int n_experts, int d_ff, float eps, hipStream_t st
) {
    using namespace squid_moe;
    dim3 g_r((n_experts + 3) / 4 + 1);
    hipLaunchKernelGGL(k_moe_norm_router_shexp_b1, g_r, dim3(128), 0, st,
                       hidden, norm_w, (const __half*)W_router_f16, W_shexp_gate,
                       (uint4*)x_qs, (float2*)x_ds, d_router_logits, d_shexp_gate, n_experts, d_model, eps);
    hipLaunchKernelGGL(k_moe_softmax_topk8, dim3(1), dim3(32), 0, st,
                       d_router_logits, d_topk_ids, d_topk_w, 1, n_experts);

    if      (exp_kind == MK_Q3_K    && shexp_kind == MK_Q8_0) dispatch_moe_ffn_pair<MK_Q3_K,    MK_Q8_0>(W_ge, W_ue, W_de, W_gs, W_us, W_ds, d_topk_ids, d_topk_w, d_shexp_gate, x_qs, x_ds, d_inter_qs, d_inter_ds, d_shexp_f32, Y_hidden, 1, d_model, d_ff, d_model, st);
    else if (exp_kind == MK_IQ3_XXS && shexp_kind == MK_Q8_0) dispatch_moe_ffn_pair<MK_IQ3_XXS, MK_Q8_0>(W_ge, W_ue, W_de, W_gs, W_us, W_ds, d_topk_ids, d_topk_w, d_shexp_gate, x_qs, x_ds, d_inter_qs, d_inter_ds, d_shexp_f32, Y_hidden, 1, d_model, d_ff, d_model, st);
    else if (exp_kind == MK_IQ2_XXS && shexp_kind == MK_Q8_0) dispatch_moe_ffn_pair<MK_IQ2_XXS, MK_Q8_0>(W_ge, W_ue, W_de, W_gs, W_us, W_ds, d_topk_ids, d_topk_w, d_shexp_gate, x_qs, x_ds, d_inter_qs, d_inter_ds, d_shexp_f32, Y_hidden, 1, d_model, d_ff, d_model, st);
    else if (exp_kind == MK_Q3_K    && shexp_kind == MK_Q5_K) dispatch_moe_ffn_pair<MK_Q3_K,    MK_Q5_K>(W_ge, W_ue, W_de, W_gs, W_us, W_ds, d_topk_ids, d_topk_w, d_shexp_gate, x_qs, x_ds, d_inter_qs, d_inter_ds, d_shexp_f32, Y_hidden, 1, d_model, d_ff, d_model, st);
    else if (exp_kind == MK_Q3_K    && shexp_kind == MK_Q4_K) dispatch_moe_ffn_pair<MK_Q3_K,    MK_Q4_K>(W_ge, W_ue, W_de, W_gs, W_us, W_ds, d_topk_ids, d_topk_w, d_shexp_gate, x_qs, x_ds, d_inter_qs, d_inter_ds, d_shexp_f32, Y_hidden, 1, d_model, d_ff, d_model, st);
    else if (exp_kind == MK_IQ2_S   && shexp_kind == MK_Q4_K) dispatch_moe_ffn_pair<MK_IQ2_S,   MK_Q4_K>(W_ge, W_ue, W_de, W_gs, W_us, W_ds, d_topk_ids, d_topk_w, d_shexp_gate, x_qs, x_ds, d_inter_qs, d_inter_ds, d_shexp_f32, Y_hidden, 1, d_model, d_ff, d_model, st);
    else if (exp_kind == MK_IQ2_S   && shexp_kind == MK_Q5_K) dispatch_moe_ffn_pair<MK_IQ2_S,   MK_Q5_K>(W_ge, W_ue, W_de, W_gs, W_us, W_ds, d_topk_ids, d_topk_w, d_shexp_gate, x_qs, x_ds, d_inter_qs, d_inter_ds, d_shexp_f32, Y_hidden, 1, d_model, d_ff, d_model, st);
    else if (exp_kind == MK_Q4_K    && shexp_kind == MK_Q8_0) dispatch_moe_ffn_pair<MK_Q4_K,    MK_Q8_0>(W_ge, W_ue, W_de, W_gs, W_us, W_ds, d_topk_ids, d_topk_w, d_shexp_gate, x_qs, x_ds, d_inter_qs, d_inter_ds, d_shexp_f32, Y_hidden, 1, d_model, d_ff, d_model, st);
}

void launch_moe_router_and_ffn(
    int exp_kind, int shexp_kind,
    const void* W_router_f16, const float* W_shexp_gate,
    const void* W_ge, const void* W_ue, const void* W_de,
    const void* W_gs, const void* W_us, const void* W_ds,
    const float* X_norm, const void* x_qs, const void* x_ds,
    float* d_router_logits, int32_t* d_topk_ids, float* d_topk_w, float* d_shexp_gate,
    void* d_inter_qs, void* d_inter_ds, float* d_shexp_f32, float* Y_hidden,
    int B, int d_model, int n_experts, int d_ff, hipStream_t st
) {
    using namespace squid_moe;
    dim3 g_r((n_experts + 3) / 4 + 1, B);
    hipLaunchKernelGGL(k_moe_router_logits_shexp, g_r, dim3(128), 0, st,
                       (const __half*)W_router_f16, W_shexp_gate, X_norm, d_router_logits, d_shexp_gate, B, n_experts, d_model);
    hipLaunchKernelGGL(k_moe_softmax_topk8, dim3(B), dim3(32), 0, st,
                       d_router_logits, d_topk_ids, d_topk_w, B, n_experts);

    if      (exp_kind == MK_Q3_K    && shexp_kind == MK_Q8_0) dispatch_moe_ffn_pair<MK_Q3_K,    MK_Q8_0>(W_ge, W_ue, W_de, W_gs, W_us, W_ds, d_topk_ids, d_topk_w, d_shexp_gate, x_qs, x_ds, d_inter_qs, d_inter_ds, d_shexp_f32, Y_hidden, B, d_model, d_ff, d_model, st);
    else if (exp_kind == MK_IQ3_XXS && shexp_kind == MK_Q8_0) dispatch_moe_ffn_pair<MK_IQ3_XXS, MK_Q8_0>(W_ge, W_ue, W_de, W_gs, W_us, W_ds, d_topk_ids, d_topk_w, d_shexp_gate, x_qs, x_ds, d_inter_qs, d_inter_ds, d_shexp_f32, Y_hidden, B, d_model, d_ff, d_model, st);
    else if (exp_kind == MK_IQ2_XXS && shexp_kind == MK_Q8_0) dispatch_moe_ffn_pair<MK_IQ2_XXS, MK_Q8_0>(W_ge, W_ue, W_de, W_gs, W_us, W_ds, d_topk_ids, d_topk_w, d_shexp_gate, x_qs, x_ds, d_inter_qs, d_inter_ds, d_shexp_f32, Y_hidden, B, d_model, d_ff, d_model, st);
    else if (exp_kind == MK_Q3_K    && shexp_kind == MK_Q5_K) dispatch_moe_ffn_pair<MK_Q3_K,    MK_Q5_K>(W_ge, W_ue, W_de, W_gs, W_us, W_ds, d_topk_ids, d_topk_w, d_shexp_gate, x_qs, x_ds, d_inter_qs, d_inter_ds, d_shexp_f32, Y_hidden, B, d_model, d_ff, d_model, st);
    else if (exp_kind == MK_Q3_K    && shexp_kind == MK_Q4_K) dispatch_moe_ffn_pair<MK_Q3_K,    MK_Q4_K>(W_ge, W_ue, W_de, W_gs, W_us, W_ds, d_topk_ids, d_topk_w, d_shexp_gate, x_qs, x_ds, d_inter_qs, d_inter_ds, d_shexp_f32, Y_hidden, B, d_model, d_ff, d_model, st);
    else if (exp_kind == MK_IQ2_S   && shexp_kind == MK_Q4_K) dispatch_moe_ffn_pair<MK_IQ2_S,   MK_Q4_K>(W_ge, W_ue, W_de, W_gs, W_us, W_ds, d_topk_ids, d_topk_w, d_shexp_gate, x_qs, x_ds, d_inter_qs, d_inter_ds, d_shexp_f32, Y_hidden, B, d_model, d_ff, d_model, st);
    else if (exp_kind == MK_IQ2_S   && shexp_kind == MK_Q5_K) dispatch_moe_ffn_pair<MK_IQ2_S,   MK_Q5_K>(W_ge, W_ue, W_de, W_gs, W_us, W_ds, d_topk_ids, d_topk_w, d_shexp_gate, x_qs, x_ds, d_inter_qs, d_inter_ds, d_shexp_f32, Y_hidden, B, d_model, d_ff, d_model, st);
    else if (exp_kind == MK_Q4_K    && shexp_kind == MK_Q8_0) dispatch_moe_ffn_pair<MK_Q4_K,    MK_Q8_0>(W_ge, W_ue, W_de, W_gs, W_us, W_ds, d_topk_ids, d_topk_w, d_shexp_gate, x_qs, x_ds, d_inter_qs, d_inter_ds, d_shexp_f32, Y_hidden, B, d_model, d_ff, d_model, st);
}

void launch_moe_dequant_f16(int kind, const void* W, void* dst, size_t n_sb, hipStream_t st) {
    using namespace squid_moe;
    size_t n_threads = n_sb * 8;
    dim3 g((unsigned)((n_threads + 255) / 256));
    switch (kind) {
        case MK_Q8_0:    hipLaunchKernelGGL((k_moe_dequant_f16<MK_Q8_0>),    g, dim3(256), 0, st, W, (__half*)dst, n_sb); break;
        case MK_Q3_K:    hipLaunchKernelGGL((k_moe_dequant_f16<MK_Q3_K>),    g, dim3(256), 0, st, W, (__half*)dst, n_sb); break;
        case MK_Q4_K:    hipLaunchKernelGGL((k_moe_dequant_f16<MK_Q4_K>),    g, dim3(256), 0, st, W, (__half*)dst, n_sb); break;
        case MK_Q5_K:    hipLaunchKernelGGL((k_moe_dequant_f16<MK_Q5_K>),    g, dim3(256), 0, st, W, (__half*)dst, n_sb); break;
        case MK_Q6_K:    hipLaunchKernelGGL((k_moe_dequant_f16<MK_Q6_K>),    g, dim3(256), 0, st, W, (__half*)dst, n_sb); break;
        case MK_IQ2_XXS: hipLaunchKernelGGL((k_moe_dequant_f16<MK_IQ2_XXS>), g, dim3(256), 0, st, W, (__half*)dst, n_sb); break;
        case MK_IQ3_XXS: hipLaunchKernelGGL((k_moe_dequant_f16<MK_IQ3_XXS>), g, dim3(256), 0, st, W, (__half*)dst, n_sb); break;
        case MK_IQ2_S:   hipLaunchKernelGGL((k_moe_dequant_f16<MK_IQ2_S>),   g, dim3(256), 0, st, W, (__half*)dst, n_sb); break;
    }
}

void launch_moe_attn_f16_dpos(
    const float* QG_full, const float* K_in, const float* V_in, const float* qw, const float* kw,
    float* Q_out, float* Gate_out, void* K_cache, void* V_cache,
    float* partial_O, float* partial_ml, void* out_qs, void* out_ds, void* out_f16,
    const int32_t* d_pos_ptr, int pos0_imm, int max_ctx, int B, int n_q_heads, int n_kv_heads,
    int n_splits, float eps, float theta, hipStream_t st
) {
    float neg_log2_theta_over_32 = -log2f(theta) / 32.0f;
    hipLaunchKernelGGL(squid_moe::k_moe_qk_norm_imrope_kv_f16_dpos, dim3(n_q_heads + n_kv_heads, B), dim3(32), 0, st,
                       QG_full, K_in, V_in, qw, kw, Q_out, Gate_out, (__half*)K_cache, (__half*)V_cache,
                       d_pos_ptr, pos0_imm, max_ctx, n_q_heads, n_kv_heads, eps, neg_log2_theta_over_32);
    int gqa = n_q_heads / n_kv_heads;
    hipLaunchKernelGGL(squid_moe::k_moe_flash_decode_f16_stage1_dpos, dim3(n_kv_heads, n_splits, B), dim3(32, gqa), 0, st,
                       Q_out, (const __half*)K_cache, (const __half*)V_cache, partial_O, partial_ml,
                       d_pos_ptr, pos0_imm, max_ctx, n_q_heads, n_kv_heads, n_splits, 1.0f / sqrtf(256.0f));
    hipLaunchKernelGGL(squid_moe::k_moe_flash_merge_gated_q8_1, dim3(n_kv_heads, B), dim3(32, gqa), 0, st,
                       partial_O, partial_ml, Gate_out, (uint4*)out_qs, (float2*)out_ds, (__half*)out_f16,
                       n_q_heads, n_kv_heads, n_splits);
}

void launch_moe_attn_quant_dpos(
    int kv_type,
    const float* QG_full, const float* K_in, const float* V_in, const float* qw, const float* kw,
    float* Q_out, float* Gate_out, void* K_cache, void* K_scale, void* V_cache, void* V_scale,
    float* partial_O, float* partial_ml, void* out_qs, void* out_ds, void* out_f16,
    const int32_t* d_pos_ptr, int pos0_imm, int max_ctx, int B, int n_q_heads, int n_kv_heads,
    int n_splits, float eps, float theta, hipStream_t st
) {
    float neg_log2_theta_over_32 = -log2f(theta) / 32.0f;
    int gqa = n_q_heads / n_kv_heads;
    if (kv_type == 1) {
        hipLaunchKernelGGL((squid_moe::k_moe_qk_norm_imrope_kv_quant_dpos<1>), dim3(n_q_heads + n_kv_heads, B), dim3(32), 0, st,
                           QG_full, K_in, V_in, qw, kw, Q_out, Gate_out, (uint8_t*)K_cache, (__half*)K_scale,
                           (uint8_t*)V_cache, (__half*)V_scale, d_pos_ptr, pos0_imm, max_ctx, n_q_heads, n_kv_heads, eps, neg_log2_theta_over_32);
        hipLaunchKernelGGL((squid_moe::k_moe_flash_decode_quant_stage1_dpos<1>), dim3(n_kv_heads, n_splits, B), dim3(32, gqa), 0, st,
                           Q_out, (const uint8_t*)K_cache, (const __half*)K_scale, (const uint8_t*)V_cache, (const __half*)V_scale,
                           partial_O, partial_ml, d_pos_ptr, pos0_imm, max_ctx, n_q_heads, n_kv_heads, n_splits, 1.0f / sqrtf(256.0f));
    } else {
        hipLaunchKernelGGL((squid_moe::k_moe_qk_norm_imrope_kv_quant_dpos<2>), dim3(n_q_heads + n_kv_heads, B), dim3(32), 0, st,
                           QG_full, K_in, V_in, qw, kw, Q_out, Gate_out, (uint8_t*)K_cache, (__half*)K_scale,
                           (uint8_t*)V_cache, (__half*)V_scale, d_pos_ptr, pos0_imm, max_ctx, n_q_heads, n_kv_heads, eps, neg_log2_theta_over_32);
        hipLaunchKernelGGL((squid_moe::k_moe_flash_decode_quant_stage1_dpos<2>), dim3(n_kv_heads, n_splits, B), dim3(32, gqa), 0, st,
                           Q_out, (const uint8_t*)K_cache, (const __half*)K_scale, (const uint8_t*)V_cache, (const __half*)V_scale,
                           partial_O, partial_ml, d_pos_ptr, pos0_imm, max_ctx, n_q_heads, n_kv_heads, n_splits, 1.0f / sqrtf(256.0f));
    }
    hipLaunchKernelGGL(squid_moe::k_moe_flash_merge_gated_q8_1, dim3(n_kv_heads, B), dim3(32, gqa), 0, st,
                       partial_O, partial_ml, Gate_out, (uint4*)out_qs, (float2*)out_ds, (__half*)out_f16,
                       n_q_heads, n_kv_heads, n_splits);
}

void launch_moe_advance_state(
    int32_t* d_pos, int32_t* d_tok_cur, const int32_t* d_out_tok,
    int32_t* d_seq_dev, int32_t* h_ring_dev, int copy_tok, hipStream_t st
) {
    hipLaunchKernelGGL(squid_moe::k_moe_advance_state, dim3(1), dim3(1), 0, st, d_pos, d_tok_cur, d_out_tok, d_seq_dev, h_ring_dev, copy_tok);
}

} // extern "C"
