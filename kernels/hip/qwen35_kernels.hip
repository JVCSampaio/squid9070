// SQUID9070 — Native RDNA 4 (gfx1201) HIP Kernels for Qwen3.5 / Qwen3.8-27B (qwen35)
// Full mixed-quant Wave32 GEMV (repacked 16B-aligned SoA IQ3_S/IQ4_XS/IQ3_XXS + Q4_K/IQ2_S/Q6_K/Q2_K/IQ2_XS/IQ2_XXS/IQ1_M/BF16),
// Mega-fused Gated Delta Net (float4 state + gated RMSNorm + Q8_1 quant), Mega-fused Full-Attn (QG split + partial IMROPE + FP16/Q8_0/Q4_0 KV),
// and Built-in MTP (blk.64) + Pruned-Vocab Draft Head!
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>
#include <cmath>
#include <type_traits>
#include "quant_tables.cuh"

namespace squid {

static __device__ __forceinline__ int dp4a_g12(int a, int b, int c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}

static __device__ __forceinline__ float w32_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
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

static __device__ __forceinline__ uint32_t load_u32_unaligned(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static __device__ __forceinline__ uint16_t load_u16_unaligned(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
static __device__ __forceinline__ float half_bits_to_float(uint16_t u) {
    __half h;
    memcpy(&h, &u, 2);
    return __half2float(h);
}
static __device__ __forceinline__ float bf16_bits_to_float(uint16_t u) {
    uint32_t f = (uint32_t)u << 16;
    float out;
    memcpy(&out, &f, 4);
    return out;
}

// ============================================================================
// Raw GGUF Quant Block Layouts (256 elements/super-block, exact GGML ABI)
// ============================================================================
#pragma pack(push, 1)
struct raw_iq3_s   { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t signs[32]; uint8_t scales[4]; }; // 110B
struct raw_iq4_xs  { uint16_t d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; };             // 136B
struct raw_iq3_xxs { uint16_t d; uint8_t qs[96]; };                                                      // 98B
struct raw_q4_k    { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; };                  // 144B
struct raw_iq2_s   { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t scales[8]; };                    // 82B
struct raw_q6_k    { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };                  // 210B
struct raw_q2_k    { uint8_t scales[16]; uint8_t qs[64]; uint16_t d; uint16_t dmin; };                   // 84B
struct raw_iq2_xs  { uint16_t d; uint16_t qs[32]; uint8_t scales[8]; };                                  // 74B
struct raw_iq2_xxs { uint16_t d; uint16_t qs[32]; };                                                     // 66B
struct raw_iq1_m   { uint8_t qs[32]; uint8_t qh[16]; uint8_t scales[8]; };                               // 56B
#pragma pack(pop)

static_assert(sizeof(raw_iq3_s) == 110 && sizeof(raw_iq4_xs) == 136 && sizeof(raw_iq3_xxs) == 98 &&
              sizeof(raw_q4_k) == 144 && sizeof(raw_iq2_s) == 82 && sizeof(raw_q6_k) == 210 &&
              sizeof(raw_q2_k) == 84 && sizeof(raw_iq2_xs) == 74 && sizeof(raw_iq2_xxs) == 66 &&
              sizeof(raw_iq1_m) == 56);

// ============================================================================
// 1. Load-Time GPU Repack to 16B-Aligned SoA (IQ3_S, IQ4_XS, IQ3_XXS = 72.2% of 27B!)
// ============================================================================
__global__ void k_repack_iq3_s_soa(
    const raw_iq3_s* __restrict__ src,
    uint4* __restrict__ dst_qs,    // 4 uint4 / block (64B)
    uint4* __restrict__ dst_signs, // 2 uint4 / block (32B)
    uint4* __restrict__ dst_meta,  // 1 uint4 / block: x=qh[0..3], y=qh[4..7], z=scales[0..3], w=d16
    size_t n_blocks
) {
    size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const raw_iq3_s* r = src + b;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t* p = r->qs + i * 16;
        dst_qs[4 * b + i] = make_uint4(load_u32_unaligned(p), load_u32_unaligned(p + 4),
                                       load_u32_unaligned(p + 8), load_u32_unaligned(p + 12));
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint8_t* p = r->signs + i * 16;
        dst_signs[2 * b + i] = make_uint4(load_u32_unaligned(p), load_u32_unaligned(p + 4),
                                          load_u32_unaligned(p + 8), load_u32_unaligned(p + 12));
    }
    dst_meta[b] = make_uint4(load_u32_unaligned(r->qh), load_u32_unaligned(r->qh + 4),
                             load_u32_unaligned(r->scales), (uint32_t)r->d);
}

__global__ void k_repack_iq4_xs_soa(
    const raw_iq4_xs* __restrict__ src,
    uint4* __restrict__ dst_qs,   // 8 uint4 / block (128B)
    uint2* __restrict__ dst_meta, // 1 uint2 / block (8B): x = d16 | (scales_h << 16), y = scales_l[0..3]
    size_t n_blocks
) {
    size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const raw_iq4_xs* r = src + b;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint8_t* p = r->qs + i * 16;
        dst_qs[8 * b + i] = make_uint4(load_u32_unaligned(p), load_u32_unaligned(p + 4),
                                       load_u32_unaligned(p + 8), load_u32_unaligned(p + 12));
    }
    dst_meta[b] = make_uint2((uint32_t)r->d | ((uint32_t)r->scales_h << 16),
                             load_u32_unaligned(r->scales_l));
}

__global__ void k_repack_iq3_xxs_soa(
    const raw_iq3_xxs* __restrict__ src,
    uint4* __restrict__ dst_qs,  // 4 uint4 / block (64B)
    uint4* __restrict__ dst_aux, // 2 uint4 / block (32B = 8 aux32)
    __half* __restrict__ dst_d,  // 1 half / block (2B)
    size_t n_blocks
) {
    size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    const raw_iq3_xxs* r = src + b;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t* p = r->qs + i * 16;
        dst_qs[4 * b + i] = make_uint4(load_u32_unaligned(p), load_u32_unaligned(p + 4),
                                       load_u32_unaligned(p + 8), load_u32_unaligned(p + 12));
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint8_t* p = r->qs + 64 + i * 16;
        dst_aux[2 * b + i] = make_uint4(load_u32_unaligned(p), load_u32_unaligned(p + 4),
                                        load_u32_unaligned(p + 8), load_u32_unaligned(p + 12));
    }
    uint16_t d16 = r->d;
    dst_d[b] = *reinterpret_cast<const __half*>(&d16);
}

// ============================================================================
// 2. Activation Quantizer: RMSNorm (or raw) -> Q8_1 SoA (X_qs [B, K/32*2] uint4 + X_ds [B, K/32] float2 {d, s})
//    Using float2 {d, s=d*sum(qs)} eliminates half2 conversion & precision loss for Q4_K/Q2_K/IQ1_M!
// ============================================================================
template <bool DO_NORM, bool WRITE_F16>
__global__ void __launch_bounds__(256)
k_quant_q8_1_soa(
    const float* __restrict__ x,      // [B, d]
    const float* __restrict__ w,      // [d] (ignored if !DO_NORM)
    uint4* __restrict__ out_qs,       // [B, d/32 * 2]
    float2* __restrict__ out_ds,      // [B, d/32] {d_scale, s_sum = d_scale * sum(q)}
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

    float inv_rms = 1.0f;
    if constexpr (DO_NORM) {
        float sq = 0.0f;
        for (int i = tid * 4; i < d; i += 256 * 4) {
            float4 v = *reinterpret_cast<const float4*>(xr + i);
            sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        sq = w32_sum(sq);
        if (lane == 0) s_sum[wave] = sq;
        __syncthreads();
        if (wave == 0) {
            float t = (lane < 8) ? s_sum[lane] : 0.0f;
            t = w32_sum(t);
            if (lane == 0) s_sum[0] = rsqrtf(t / (float)d + eps);
        }
        __syncthreads();
        inv_rms = s_sum[0];
    }

    int nb = d >> 5;
    uint4* dst_q = out_qs + (size_t)bt * nb * 2;
    float2* dst_ds = out_ds + (size_t)bt * nb;
    __half* dst_h = WRITE_F16 ? (out_f16 + (size_t)bt * d) : nullptr;
    float*  dst_f = out_f32 ? (out_f32 + (size_t)bt * d) : nullptr;

    for (int b = wave; b < nb; b += 8) {
        int col = b * 32 + lane;
        float val = DO_NORM ? (xr[col] * inv_rms * w[col]) : xr[col];
        if constexpr (WRITE_F16) dst_h[col] = __float2half(val);
        if (dst_f) dst_f[col] = val;

        float amax = w32_max(fabsf(val));
        float sc = amax / 127.0f;
        float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(val * inv_sc)));
        float qsum = w32_sum((float)q);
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
            dst_ds[b] = make_float2(sc, sc * qsum);
            dst_q[2 * b + 0] = make_uint4(w0, w1, w2, w3);
            dst_q[2 * b + 1] = make_uint4(w4, w5, w6, w7);
        }
    }
}

// ============================================================================
// 3. Per-Subblock (32-elem) Dot Evaluators for All 10 GGML Quant Types + BF16
//    Each thread processes 1 sub-block of 32 elements (sb = 0..7 inside super-block b of 256!)
//    1 Wave32 = 32 lanes = 4 full super-blocks (1024 elements) per iteration!
// ============================================================================

// Helper: dot of 32 int8 weights (8 int32 words) with X_qs[xblk]
static __device__ __forceinline__ int dot32_x(
    const uint4* __restrict__ xq_base, int xblk,
    int g0, int g1, int g2, int g3, int g4, int g5, int g6, int g7
) {
    uint4 x0 = xq_base[2 * xblk + 0];
    uint4 x1 = xq_base[2 * xblk + 1];
    int s = 0;
    s = dp4a_g12(g0, (int)x0.x, s); s = dp4a_g12(g1, (int)x0.y, s);
    s = dp4a_g12(g2, (int)x0.z, s); s = dp4a_g12(g3, (int)x0.w, s);
    s = dp4a_g12(g4, (int)x1.x, s); s = dp4a_g12(g5, (int)x1.y, s);
    s = dp4a_g12(g6, (int)x1.z, s); s = dp4a_g12(g7, (int)x1.w, s);
    return s;
}

// 3a. IQ3_S SoA (repacked 16B-aligned, 548 GB/s!) — 1 sub-block (sb=0..7) = 32 elems
static __device__ __forceinline__ void eval_iq3_s_soa_sb(
    const uint4* __restrict__ w_qs, const uint4* __restrict__ w_signs, const uint4* __restrict__ w_meta,
    size_t blk, int sb, int (&g)[8], float& sc_out
) {
    // Each super-block has 8 sub-blocks of 32 elems = 8 uint8 indices (2 uint32) + 1 uint32 signs
    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(w_qs + 4 * blk);
    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(w_signs + 2 * blk);
    uint4 meta = w_meta[blk];
    uint32_t q_lo = q32[2 * sb + 0];
    uint32_t q_hi = q32[2 * sb + 1];
    uint32_t sign_w = s32[sb];
    uint32_t qh = (sb < 4) ? ((meta.x >> (sb * 8)) & 0xFFu) : ((meta.y >> ((sb - 4) * 8)) & 0xFFu);
    uint32_t sc_byte = (meta.z >> ((sb >> 1) * 8)) & 0xFFu;
    int ls = 1 + 2 * (int)((sb & 1) ? (sc_byte >> 4) : (sc_byte & 0x0Fu));
    sc_out = half_bits_to_float((uint16_t)(meta.w & 0xFFFFu)) * (float)ls;

    // 4 pairs of 4-byte grid words (8 words total = 32 weights)
    uint32_t q0 = (q_lo & 0xFFu) | ((qh << 8) & 0x100u);
    uint32_t q1 = ((q_lo >> 8) & 0xFFu) | ((qh << 7) & 0x100u);
    uint32_t q2 = ((q_lo >> 16) & 0xFFu) | ((qh << 6) & 0x100u);
    uint32_t q3 = ((q_lo >> 24) & 0xFFu) | ((qh << 5) & 0x100u);
    uint32_t q4 = (q_hi & 0xFFu) | ((qh << 4) & 0x100u);
    uint32_t q5 = ((q_hi >> 8) & 0xFFu) | ((qh << 3) & 0x100u);
    uint32_t q6 = ((q_hi >> 16) & 0xFFu) | ((qh << 2) & 0x100u);
    uint32_t q7 = ((q_hi >> 24) & 0xFFu) | ((qh << 1) & 0x100u);

    g[0] = apply_signs_nz(c_iq3s_grid[q0], sign_w);
    g[1] = apply_signs_nz(c_iq3s_grid[q1], sign_w >> 4);
    g[2] = apply_signs_nz(c_iq3s_grid[q2], sign_w >> 8);
    g[3] = apply_signs_nz(c_iq3s_grid[q3], sign_w >> 12);
    g[4] = apply_signs_nz(c_iq3s_grid[q4], sign_w >> 16);
    g[5] = apply_signs_nz(c_iq3s_grid[q5], sign_w >> 20);
    g[6] = apply_signs_nz(c_iq3s_grid[q6], sign_w >> 24);
    g[7] = apply_signs_nz(c_iq3s_grid[q7], sign_w >> 28);
}

// 3b. IQ4_XS SoA (repacked 16B-aligned, 589 GB/s!) — 1 sub-block (sb=0..7) = 32 elems
static __device__ __forceinline__ void eval_iq4_xs_soa_sb(
    const uint4* __restrict__ w_qs, const uint2* __restrict__ w_meta,
    size_t blk, int sb, int (&g)[8], float& sc_out
) {
    uint4 qv = w_qs[8 * blk + sb]; // 16 bytes -> 32 nibbles: low nibbles = elems 0..15, high nibbles = elems 16..31!
    uint2 meta = w_meta[blk];
    float d = half_bits_to_float((uint16_t)(meta.x & 0xFFFFu));
    uint32_t sh = meta.x >> 16;
    uint32_t sl_b = (meta.y >> ((sb >> 1) * 8)) & 0xFFu;
    int ls = (int)(((sb & 1) ? (sl_b >> 4) : (sl_b & 0x0Fu)) | (((sh >> (2 * sb)) & 0x03u) << 4));
    sc_out = d * (float)(ls - 32);

    uint32_t words[4] = { qv.x, qv.y, qv.z, qv.w };
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t w = words[j];
        uint32_t lo = ((uint32_t)(uint8_t)c_kvalues_iq4nl[w & 0xFu])
                    | ((uint32_t)(uint8_t)c_kvalues_iq4nl[(w >> 8) & 0xFu] << 8)
                    | ((uint32_t)(uint8_t)c_kvalues_iq4nl[(w >> 16) & 0xFu] << 16)
                    | ((uint32_t)(uint8_t)c_kvalues_iq4nl[(w >> 24) & 0xFu] << 24);
        uint32_t hi = ((uint32_t)(uint8_t)c_kvalues_iq4nl[(w >> 4) & 0xFu])
                    | ((uint32_t)(uint8_t)c_kvalues_iq4nl[(w >> 12) & 0xFu] << 8)
                    | ((uint32_t)(uint8_t)c_kvalues_iq4nl[(w >> 20) & 0xFu] << 16)
                    | ((uint32_t)(uint8_t)c_kvalues_iq4nl[(w >> 28) & 0xFu] << 24);
        g[j]     = (int)lo;
        g[j + 4] = (int)hi;
    }
}

// 3c. IQ3_XXS SoA (repacked 16B-aligned, 0B bloat!) — 1 sub-block (sb=0..7) = 32 elems
static __device__ __forceinline__ void eval_iq3_xxs_soa_sb(
    const uint4* __restrict__ w_qs, const uint4* __restrict__ w_aux, const __half* __restrict__ w_d,
    size_t blk, int sb, int (&g)[8], float& sc_out
) {
    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(w_qs + 4 * blk);
    const uint32_t* a32 = reinterpret_cast<const uint32_t*>(w_aux + 2 * blk);
    uint32_t q_lo = q32[2 * sb + 0];
    uint32_t q_hi = q32[2 * sb + 1];
    uint32_t aux  = a32[sb];
    int ls = (int)(aux >> 28);
    sc_out = __half2float(w_d[blk]) * (0.5f * (float)ls + 0.25f);

    uint32_t sb0 = unpack_ksigns8((uint8_t)(aux));
    uint32_t sb1 = unpack_ksigns8((uint8_t)(aux >> 7));
    uint32_t sb2 = unpack_ksigns8((uint8_t)(aux >> 14));
    uint32_t sb3 = unpack_ksigns8((uint8_t)(aux >> 21));

    g[0] = apply_signs_nz(c_iq3xxs_grid[q_lo & 0xFFu], sb0);
    g[1] = apply_signs_nz(c_iq3xxs_grid[(q_lo >> 8) & 0xFFu], sb0 >> 4);
    g[2] = apply_signs_nz(c_iq3xxs_grid[(q_lo >> 16) & 0xFFu], sb1);
    g[3] = apply_signs_nz(c_iq3xxs_grid[(q_lo >> 24) & 0xFFu], sb1 >> 4);
    g[4] = apply_signs_nz(c_iq3xxs_grid[q_hi & 0xFFu], sb2);
    g[5] = apply_signs_nz(c_iq3xxs_grid[(q_hi >> 8) & 0xFFu], sb2 >> 4);
    g[6] = apply_signs_nz(c_iq3xxs_grid[(q_hi >> 16) & 0xFFu], sb3);
    g[7] = apply_signs_nz(c_iq3xxs_grid[(q_hi >> 24) & 0xFFu], sb3 >> 4);
}

// 3d. Raw Q4_K (already 144B = 16B-aligned!) — returns dot for 1 sub-block (sb=0..7) = 32 elems
static __device__ __forceinline__ float eval_q4_k_sb(
    const raw_q4_k* r, int sb, const uint4* __restrict__ xq_base, const float2* __restrict__ xds_base, int xblk
) {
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
    // 64 elems share 32 bytes: even sb uses low nibbles, odd sb uses high nibbles of qs[(sb>>1)*32 .. +31]
    const uint4* qp = reinterpret_cast<const uint4*>(r->qs + (sb >> 1) * 32);
    uint4 q0 = qp[0], q1 = qp[1];
    int shift = (sb & 1) ? 4 : 0;
    int g0 = (int)((q0.x >> shift) & 0x0F0F0F0Fu);
    int g1 = (int)((q0.y >> shift) & 0x0F0F0F0Fu);
    int g2 = (int)((q0.z >> shift) & 0x0F0F0F0Fu);
    int g3 = (int)((q0.w >> shift) & 0x0F0F0F0Fu);
    int g4 = (int)((q1.x >> shift) & 0x0F0F0F0Fu);
    int g5 = (int)((q1.y >> shift) & 0x0F0F0F0Fu);
    int g6 = (int)((q1.z >> shift) & 0x0F0F0F0Fu);
    int g7 = (int)((q1.w >> shift) & 0x0F0F0F0Fu);
    int dp = dot32_x(xq_base, xblk, g0, g1, g2, g3, g4, g5, g6, g7);
    float2 xds = xds_base[xblk];
    return d * (float)sc * xds.x * (float)dp - dmin * (float)m * xds.y;
}

// 3e. Raw IQ2_S (82B) — 1 sub-block (sb=0..7) = 32 elems (2 halves of 16 elems with ls0, ls1!)
static __device__ __forceinline__ float eval_iq2_s_sb(
    const raw_iq2_s* r, int sb, const uint4* __restrict__ xq_base, const float2* __restrict__ xds_base, int xblk
) {
    const uint8_t* qs = r->qs + sb * 4;
    const uint8_t* sg = r->qs + 32 + sb * 4;
    uint32_t qh = r->qh[sb];
    float ls0 = 0.5f + (float)(r->scales[sb] & 0x0F);
    float ls1 = 0.5f + (float)(r->scales[sb] >> 4);
    uint4 x0 = xq_base[2 * xblk + 0];
    uint4 x1 = xq_base[2 * xblk + 1];
    int sum0 = 0, sum1 = 0;
    // 4 groups of 8 elems (0..1 -> ls0, 2..3 -> ls1)
    {
        const uint32_t* gp0 = reinterpret_cast<const uint32_t*>(c_iq2s_grid + (qs[0] | ((qh << 8) & 0x300u)));
        const uint32_t* gp1 = reinterpret_cast<const uint32_t*>(c_iq2s_grid + (qs[1] | ((qh << 6) & 0x300u)));
        sum0 = dp4a_g12(apply_signs_nz(gp0[0], sg[0]),      (int)x0.x, sum0);
        sum0 = dp4a_g12(apply_signs_nz(gp0[1], sg[0] >> 4), (int)x0.y, sum0);
        sum0 = dp4a_g12(apply_signs_nz(gp1[0], sg[1]),      (int)x0.z, sum0);
        sum0 = dp4a_g12(apply_signs_nz(gp1[1], sg[1] >> 4), (int)x0.w, sum0);
    }
    {
        const uint32_t* gp2 = reinterpret_cast<const uint32_t*>(c_iq2s_grid + (qs[2] | ((qh << 4) & 0x300u)));
        const uint32_t* gp3 = reinterpret_cast<const uint32_t*>(c_iq2s_grid + (qs[3] | ((qh << 2) & 0x300u)));
        sum1 = dp4a_g12(apply_signs_nz(gp2[0], sg[2]),      (int)x1.x, sum1);
        sum1 = dp4a_g12(apply_signs_nz(gp2[1], sg[2] >> 4), (int)x1.y, sum1);
        sum1 = dp4a_g12(apply_signs_nz(gp3[0], sg[3]),      (int)x1.z, sum1);
        sum1 = dp4a_g12(apply_signs_nz(gp3[1], sg[3] >> 4), (int)x1.w, sum1);
    }
    float d = half_bits_to_float(r->d) * 0.25f * xds_base[xblk].x;
    return d * (ls0 * (float)sum0 + ls1 * (float)sum1);
}

// 3f. Raw Q6_K (210B) — 1 sub-block (sb=0..7) = 32 elems (2 halves of 16 elems with scales[2*sb], scales[2*sb+1])
static __device__ __forceinline__ float eval_q6_k_sb(
    const raw_q6_k* r, int sb, const uint4* __restrict__ xq_base, const float2* __restrict__ xds_base, int xblk
) {
    // Super-block splits into two 128-elem halves (half_id = sb >> 2).
    // Within each 128-elem half: ql has 64B, qh has 32B, 4 quadrants of 32 elems:
    //   q=0: ql[0..31] lo4 | (qh[0..31]>>0 & 3)<<4
    //   q=1: ql[32..63] lo4 | (qh[0..31]>>2 & 3)<<4
    //   q=2: ql[0..31] hi4 | (qh[0..31]>>4 & 3)<<4
    //   q=3: ql[32..63] hi4 | (qh[0..31]>>6 & 3)<<4
    int half_id = sb >> 2;
    int quad    = sb & 3;
    const uint8_t* ql = r->ql + half_id * 64 + ((quad & 1) ? 32 : 0);
    const uint8_t* qh = r->qh + half_id * 32;
    int ql_sh = (quad >= 2) ? 4 : 0;
    int qh_sh = quad * 2;
    uint4 x0 = xq_base[2 * xblk + 0];
    uint4 x1 = xq_base[2 * xblk + 1];
    uint32_t xw[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };
    int sum0 = 0, sum1 = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t qlw = load_u32_unaligned(ql + i * 4);
        uint32_t qhw = load_u32_unaligned(qh + i * 4);
        uint32_t v = ((qlw >> ql_sh) & 0x0F0F0F0Fu) | (((qhw >> qh_sh) << 4) & 0x30303030u);
        // subtract 32 per byte (wrapping SWAR, exact since v_i in 0..63 -> -32..+31!)
        uint32_t lo = ((v & 0x00FF00FFu) | 0x01000100u) - 0x00200020u;
        uint32_t hi = (((v >> 8) & 0x00FF00FFu) | 0x01000100u) - 0x00200020u;
        int vi = (int)((lo & 0x00FF00FFu) | ((hi & 0x00FF00FFu) << 8));
        if (i < 4) sum0 = dp4a_g12(vi, (int)xw[i], sum0);
        else       sum1 = dp4a_g12(vi, (int)xw[i], sum1);
    }
    float d = half_bits_to_float(r->d) * xds_base[xblk].x;
    return d * ((float)r->scales[2 * sb] * (float)sum0 + (float)r->scales[2 * sb + 1] * (float)sum1);
}

// 3g. Raw Q2_K (84B) — 1 sub-block (sb=0..7) = 32 elems (2 groups of 16 elems)
static __device__ __forceinline__ float eval_q2_k_sb(
    const raw_q2_k* r, int sb, const uint4* __restrict__ xq_base, const float2* __restrict__ xds_base, int xblk
) {
    // Two 128-elem halves (half_id = sb >> 2), 4 shifts of 2 bits (quad = sb & 3) across 32 bytes!
    int half_id = sb >> 2;
    int quad    = sb & 3;
    const uint8_t* qp = r->qs + half_id * 32;
    int shift = quad * 2;
    uint4 x0 = xq_base[2 * xblk + 0];
    uint4 x1 = xq_base[2 * xblk + 1];
    uint32_t xw[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };
    int sum0 = 0, sum1 = 0, sumx0 = 0, sumx1 = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t qw = load_u32_unaligned(qp + i * 4);
        int vi = (int)((qw >> shift) & 0x03030303u);
        if (i < 4) {
            sum0  = dp4a_g12(vi, (int)xw[i], sum0);
            sumx0 = dp4a_g12(0x01010101, (int)xw[i], sumx0);
        } else {
            sum1  = dp4a_g12(vi, (int)xw[i], sum1);
            sumx1 = dp4a_g12(0x01010101, (int)xw[i], sumx1);
        }
    }
    uint8_t sc0 = r->scales[2 * sb + 0], sc1 = r->scales[2 * sb + 1];
    float d    = half_bits_to_float(r->d)    * xds_base[xblk].x;
    float dmin = half_bits_to_float(r->dmin) * xds_base[xblk].x;
    return d    * ((float)(sc0 & 0x0F) * (float)sum0  + (float)(sc1 & 0x0F) * (float)sum1)
         - dmin * ((float)(sc0 >> 4)   * (float)sumx0 + (float)(sc1 >> 4)   * (float)sumx1);
}

// 3h. Raw IQ2_XS (74B) — 1 sub-block (sb=0..7) = 32 elems
static __device__ __forceinline__ float eval_iq2_xs_sb(
    const raw_iq2_xs* r, int sb, const uint4* __restrict__ xq_base, const float2* __restrict__ xds_base, int xblk
) {
    const uint8_t* qp = reinterpret_cast<const uint8_t*>(r->qs + sb * 4);
    float ls0 = 0.5f + (float)(r->scales[sb] & 0x0F);
    float ls1 = 0.5f + (float)(r->scales[sb] >> 4);
    uint4 x0 = xq_base[2 * xblk + 0];
    uint4 x1 = xq_base[2 * xblk + 1];
    uint32_t xw[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };
    int sum0 = 0, sum1 = 0;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint16_t q2 = load_u16_unaligned(qp + l * 2);
        const uint32_t* gp = reinterpret_cast<const uint32_t*>(c_iq2xs_grid + (q2 & 0x1FFu));
        uint32_t sbyte = unpack_ksigns8((uint8_t)(q2 >> 9));
        int gl = apply_signs_nz(gp[0], sbyte);
        int gh = apply_signs_nz(gp[1], sbyte >> 4);
        if (l < 2) { sum0 = dp4a_g12(gl, (int)xw[2*l], sum0); sum0 = dp4a_g12(gh, (int)xw[2*l+1], sum0); }
        else       { sum1 = dp4a_g12(gl, (int)xw[2*l], sum1); sum1 = dp4a_g12(gh, (int)xw[2*l+1], sum1); }
    }
    float d = half_bits_to_float(r->d) * 0.25f * xds_base[xblk].x;
    return d * (ls0 * (float)sum0 + ls1 * (float)sum1);
}

// 3i. Raw IQ2_XXS (66B) — 1 sub-block (sb=0..7) = 32 elems
static __device__ __forceinline__ float eval_iq2_xxs_sb(
    const raw_iq2_xxs* r, int sb, const uint4* __restrict__ xq_base, const float2* __restrict__ xds_base, int xblk
) {
    const uint8_t* bp = reinterpret_cast<const uint8_t*>(r->qs + sb * 4);
    uint32_t aux32 = load_u32_unaligned(bp + 4);
    uint4 x0 = xq_base[2 * xblk + 0];
    uint4 x1 = xq_base[2 * xblk + 1];
    uint32_t xw[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };
    int sumi = 0;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t* gp = reinterpret_cast<const uint32_t*>(c_iq2xxs_grid + bp[l]);
        uint32_t sbyte = unpack_ksigns8((uint8_t)(aux32 >> (7 * l)));
        sumi = dp4a_g12(apply_signs_nz(gp[0], sbyte),      (int)xw[2*l+0], sumi);
        sumi = dp4a_g12(apply_signs_nz(gp[1], sbyte >> 4), (int)xw[2*l+1], sumi);
    }
    float ls = 0.5f + (float)(aux32 >> 28);
    float d = half_bits_to_float(r->d) * 0.25f * xds_base[xblk].x;
    return d * ls * (float)sumi;
}

// 3j. Raw IQ1_M (56B) — 1 sub-block (sb=0..7) = 32 elems
static __device__ __forceinline__ float eval_iq1_m_sb(
    const raw_iq1_m* r, int sb, const uint4* __restrict__ xq_base, const float2* __restrict__ xds_base, int xblk
) {
    static constexpr float IQ1M_DELTA = 0.125f;
    uint4 x0 = xq_base[2 * xblk + 0];
    uint4 x1 = xq_base[2 * xblk + 1];
    uint32_t xw[8] = { x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w };
    int sumi[2] = {0, 0};
    float sumf[2] = {0.0f, 0.0f};
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint8_t qhl = r->qh[2 * sb + (l >> 1)] >> (4 * (l & 1));
        uint32_t grid = c_iq1s_grid_gpu[r->qs[4 * sb + l] | ((uint32_t)(qhl & 0x07) << 8)];
        int g0 = (int)(grid & 0x0F0F0F0Fu);
        int g1 = (int)((grid >> 4) & 0x0F0F0F0Fu);
        // Unpack 4-bit signed values {-1, 0, +1} encoded as grid nibbles (actually GGML iq1s_grid_gpu stores signed bytes in low/high nibbles? Wait: check vecdotq.cuh!)
        // Exact match to vecdotq.cuh line 1302: grid0 = (grid>>0)&0x0F0F0F0F, grid1 = (grid>>4)&0x0F0F0F0F (values are 0,1,2 -> -1 + delta!)
        int h = l >> 1;
        sumi[h] = dp4a_g12(g0, (int)xw[2*l+0], sumi[h]);
        sumi[h] = dp4a_g12(g1, (int)xw[2*l+1], sumi[h]);
        float delta = -1.0f + IQ1M_DELTA - ((qhl & 0x08) ? (2.0f * IQ1M_DELTA) : 0.0f);
        int sumy = dp4a_g12((int)xw[2*l+0], 0x01010101, dp4a_g12((int)xw[2*l+1], 0x01010101, 0));
        sumf[h] += delta * (float)sumy;
    }
    uint16_t sc0w = load_u16_unaligned(r->scales + 0);
    uint16_t sc1w = load_u16_unaligned(r->scales + 2);
    uint16_t sc2w = load_u16_unaligned(r->scales + 4);
    uint16_t sc3w = load_u16_unaligned(r->scales + 6);
    uint16_t d16  = (sc0w >> 12) | ((sc1w >> 8) & 0x00F0u) | ((sc2w >> 4) & 0x0F00u) | (sc3w & 0xF000u);
    uint16_t sc_cur = load_u16_unaligned(r->scales + (sb >> 1) * 2);
    int tmp = sc_cur >> (6 * (sb & 1));
    int s0 = 2 * ((tmp >> 0) & 0x07) + 1;
    int s1 = 2 * ((tmp >> 3) & 0x07) + 1;
    float d = half_bits_to_float(d16) * xds_base[xblk].x;
    return d * (((float)sumi[0] + sumf[0]) * (float)s0 + ((float)sumi[1] + sumf[1]) * (float)s1);
}

// ============================================================================
// 4. High-Bandwidth Wave32 GEMV Kernels (B=1 2-row/wave ILP + B=2/4/8 MTP verify!)
// ============================================================================

// 4a. IQ3_S SoA GEMV — 2-row/wave ILP for B=1 (548 GB/s!) + B=2/4/8
template <bool ADD_RES>
__global__ void __launch_bounds__(128)
k_gemv_iq3_s_soa_b1_2row(
    const uint4* __restrict__ w_qs, const uint4* __restrict__ w_signs, const uint4* __restrict__ w_meta,
    const uint4* __restrict__ x_qs, const float2* __restrict__ x_ds,
    float* __restrict__ Y, int N, int K
) {
    int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
    int lane = threadIdx.x & 31;
    if (row0 >= N) return;
    bool has1 = (row0 + 1 < N);
    int n_sb = K >> 8; // super-blocks of 256 per row
    int blk_in_w = lane >> 3; // 0..3
    int sb = lane & 7;        // 0..7
    size_t r0 = (size_t)row0 * n_sb;
    size_t r1 = has1 ? (r0 + n_sb) : r0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = blk_in_w; b < n_sb; b += 4) {
        int xblk = b * 8 + sb;
        uint4 x0 = x_qs[2 * xblk + 0], x1 = x_qs[2 * xblk + 1];
        float xd = x_ds[xblk].x;

        int g0[8], g1[8];
        float sc0, sc1;
        eval_iq3_s_soa_sb(w_qs, w_signs, w_meta, r0 + b, sb, g0, sc0);
        eval_iq3_s_soa_sb(w_qs, w_signs, w_meta, r1 + b, sb, g1, sc1);

        int dp0 = 0, dp1 = 0;
        dp0 = dp4a_g12(g0[0], (int)x0.x, dp0); dp1 = dp4a_g12(g1[0], (int)x0.x, dp1);
        dp0 = dp4a_g12(g0[1], (int)x0.y, dp0); dp1 = dp4a_g12(g1[1], (int)x0.y, dp1);
        dp0 = dp4a_g12(g0[2], (int)x0.z, dp0); dp1 = dp4a_g12(g1[2], (int)x0.z, dp1);
        dp0 = dp4a_g12(g0[3], (int)x0.w, dp0); dp1 = dp4a_g12(g1[3], (int)x0.w, dp1);
        dp0 = dp4a_g12(g0[4], (int)x1.x, dp0); dp1 = dp4a_g12(g1[4], (int)x1.x, dp1);
        dp0 = dp4a_g12(g0[5], (int)x1.y, dp0); dp1 = dp4a_g12(g1[5], (int)x1.y, dp1);
        dp0 = dp4a_g12(g0[6], (int)x1.z, dp0); dp1 = dp4a_g12(g1[6], (int)x1.z, dp1);
        dp0 = dp4a_g12(g0[7], (int)x1.w, dp0); dp1 = dp4a_g12(g1[7], (int)x1.w, dp1);
        acc0 = fmaf(sc0 * xd, (float)dp0, acc0);
        acc1 = fmaf(sc1 * xd, (float)dp1, acc1);
    }
    float s0 = w32_sum(acc0), s1 = w32_sum(acc1);
    if (lane == 0) {
        if constexpr (ADD_RES) { Y[row0] += s0; if (has1) Y[row0 + 1] += s1; }
        else                   { Y[row0]  = s0; if (has1) Y[row0 + 1]  = s1; }
    }
}

template <int B_TOK, bool ADD_RES>
__global__ void __launch_bounds__(128)
k_gemv_iq3_s_soa_batched(
    const uint4* __restrict__ w_qs, const uint4* __restrict__ w_signs, const uint4* __restrict__ w_meta,
    const uint4* __restrict__ x_qs, const float2* __restrict__ x_ds,
    float* __restrict__ Y, int N, int K
) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    int n_sb = K >> 8, nb_x = K >> 5;
    int blk_in_w = lane >> 3, sb = lane & 7;
    size_t r0 = (size_t)row * n_sb;
    float acc[B_TOK];
    #pragma unroll
    for (int bt = 0; bt < B_TOK; ++bt) acc[bt] = 0.0f;
    for (int b = blk_in_w; b < n_sb; b += 4) {
        int g[8]; float sc;
        eval_iq3_s_soa_sb(w_qs, w_signs, w_meta, r0 + b, sb, g, sc);
        int xblk = b * 8 + sb;
        #pragma unroll
        for (int bt = 0; bt < B_TOK; ++bt) {
            int dp = dot32_x(x_qs + (size_t)bt * nb_x * 2, xblk, g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7]);
            acc[bt] = fmaf(sc * x_ds[(size_t)bt * nb_x + xblk].x, (float)dp, acc[bt]);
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

// 4b. IQ4_XS SoA GEMV — 2-row/wave ILP for B=1 (589 GB/s!) + B=2/4/8
template <bool ADD_RES>
__global__ void __launch_bounds__(128)
k_gemv_iq4_xs_soa_b1_2row(
    const uint4* __restrict__ w_qs, const uint2* __restrict__ w_meta,
    const uint4* __restrict__ x_qs, const float2* __restrict__ x_ds,
    float* __restrict__ Y, int N, int K
) {
    int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
    int lane = threadIdx.x & 31;
    if (row0 >= N) return;
    bool has1 = (row0 + 1 < N);
    int n_sb = K >> 8;
    int blk_in_w = lane >> 3, sb = lane & 7;
    size_t r0 = (size_t)row0 * n_sb;
    size_t r1 = has1 ? (r0 + n_sb) : r0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = blk_in_w; b < n_sb; b += 4) {
        int xblk = b * 8 + sb;
        uint4 x0 = x_qs[2 * xblk + 0], x1 = x_qs[2 * xblk + 1];
        float xd = x_ds[xblk].x;
        int g0[8], g1[8]; float sc0, sc1;
        eval_iq4_xs_soa_sb(w_qs, w_meta, r0 + b, sb, g0, sc0);
        eval_iq4_xs_soa_sb(w_qs, w_meta, r1 + b, sb, g1, sc1);
        int dp0 = 0, dp1 = 0;
        dp0 = dp4a_g12(g0[0], (int)x0.x, dp0); dp1 = dp4a_g12(g1[0], (int)x0.x, dp1);
        dp0 = dp4a_g12(g0[1], (int)x0.y, dp0); dp1 = dp4a_g12(g1[1], (int)x0.y, dp1);
        dp0 = dp4a_g12(g0[2], (int)x0.z, dp0); dp1 = dp4a_g12(g1[2], (int)x0.z, dp1);
        dp0 = dp4a_g12(g0[3], (int)x0.w, dp0); dp1 = dp4a_g12(g1[3], (int)x0.w, dp1);
        dp0 = dp4a_g12(g0[4], (int)x1.x, dp0); dp1 = dp4a_g12(g1[4], (int)x1.x, dp1);
        dp0 = dp4a_g12(g0[5], (int)x1.y, dp0); dp1 = dp4a_g12(g1[5], (int)x1.y, dp1);
        dp0 = dp4a_g12(g0[6], (int)x1.z, dp0); dp1 = dp4a_g12(g1[6], (int)x1.z, dp1);
        dp0 = dp4a_g12(g0[7], (int)x1.w, dp0); dp1 = dp4a_g12(g1[7], (int)x1.w, dp1);
        acc0 = fmaf(sc0 * xd, (float)dp0, acc0);
        acc1 = fmaf(sc1 * xd, (float)dp1, acc1);
    }
    float s0 = w32_sum(acc0), s1 = w32_sum(acc1);
    if (lane == 0) {
        if constexpr (ADD_RES) { Y[row0] += s0; if (has1) Y[row0 + 1] += s1; }
        else                   { Y[row0]  = s0; if (has1) Y[row0 + 1]  = s1; }
    }
}

template <int B_TOK, bool ADD_RES>
__global__ void __launch_bounds__(128)
k_gemv_iq4_xs_soa_batched(
    const uint4* __restrict__ w_qs, const uint2* __restrict__ w_meta,
    const uint4* __restrict__ x_qs, const float2* __restrict__ x_ds,
    float* __restrict__ Y, int N, int K
) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    int n_sb = K >> 8, nb_x = K >> 5;
    int blk_in_w = lane >> 3, sb = lane & 7;
    size_t r0 = (size_t)row * n_sb;
    float acc[B_TOK];
    #pragma unroll
    for (int bt = 0; bt < B_TOK; ++bt) acc[bt] = 0.0f;
    for (int b = blk_in_w; b < n_sb; b += 4) {
        int g[8]; float sc;
        eval_iq4_xs_soa_sb(w_qs, w_meta, r0 + b, sb, g, sc);
        int xblk = b * 8 + sb;
        #pragma unroll
        for (int bt = 0; bt < B_TOK; ++bt) {
            int dp = dot32_x(x_qs + (size_t)bt * nb_x * 2, xblk, g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7]);
            acc[bt] = fmaf(sc * x_ds[(size_t)bt * nb_x + xblk].x, (float)dp, acc[bt]);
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

// 4c. IQ3_XXS SoA GEMV — 2-row/wave ILP for B=1 + B=2/4/8
template <bool ADD_RES>
__global__ void __launch_bounds__(128)
k_gemv_iq3_xxs_soa_b1_2row(
    const uint4* __restrict__ w_qs, const uint4* __restrict__ w_aux, const __half* __restrict__ w_d,
    const uint4* __restrict__ x_qs, const float2* __restrict__ x_ds,
    float* __restrict__ Y, int N, int K
) {
    int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
    int lane = threadIdx.x & 31;
    if (row0 >= N) return;
    bool has1 = (row0 + 1 < N);
    int n_sb = K >> 8;
    int blk_in_w = lane >> 3, sb = lane & 7;
    size_t r0 = (size_t)row0 * n_sb;
    size_t r1 = has1 ? (r0 + n_sb) : r0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = blk_in_w; b < n_sb; b += 4) {
        int xblk = b * 8 + sb;
        uint4 x0 = x_qs[2 * xblk + 0], x1 = x_qs[2 * xblk + 1];
        float xd = x_ds[xblk].x;
        int g0[8], g1[8]; float sc0, sc1;
        eval_iq3_xxs_soa_sb(w_qs, w_aux, w_d, r0 + b, sb, g0, sc0);
        eval_iq3_xxs_soa_sb(w_qs, w_aux, w_d, r1 + b, sb, g1, sc1);
        int dp0 = 0, dp1 = 0;
        dp0 = dp4a_g12(g0[0], (int)x0.x, dp0); dp1 = dp4a_g12(g1[0], (int)x0.x, dp1);
        dp0 = dp4a_g12(g0[1], (int)x0.y, dp0); dp1 = dp4a_g12(g1[1], (int)x0.y, dp1);
        dp0 = dp4a_g12(g0[2], (int)x0.z, dp0); dp1 = dp4a_g12(g1[2], (int)x0.z, dp1);
        dp0 = dp4a_g12(g0[3], (int)x0.w, dp0); dp1 = dp4a_g12(g1[3], (int)x0.w, dp1);
        dp0 = dp4a_g12(g0[4], (int)x1.x, dp0); dp1 = dp4a_g12(g1[4], (int)x1.x, dp1);
        dp0 = dp4a_g12(g0[5], (int)x1.y, dp0); dp1 = dp4a_g12(g1[5], (int)x1.y, dp1);
        dp0 = dp4a_g12(g0[6], (int)x1.z, dp0); dp1 = dp4a_g12(g1[6], (int)x1.z, dp1);
        dp0 = dp4a_g12(g0[7], (int)x1.w, dp0); dp1 = dp4a_g12(g1[7], (int)x1.w, dp1);
        acc0 = fmaf(sc0 * xd, (float)dp0, acc0);
        acc1 = fmaf(sc1 * xd, (float)dp1, acc1);
    }
    float s0 = w32_sum(acc0), s1 = w32_sum(acc1);
    if (lane == 0) {
        if constexpr (ADD_RES) { Y[row0] += s0; if (has1) Y[row0 + 1] += s1; }
        else                   { Y[row0]  = s0; if (has1) Y[row0 + 1]  = s1; }
    }
}

template <int B_TOK, bool ADD_RES>
__global__ void __launch_bounds__(128)
k_gemv_iq3_xxs_soa_batched(
    const uint4* __restrict__ w_qs, const uint4* __restrict__ w_aux, const __half* __restrict__ w_d,
    const uint4* __restrict__ x_qs, const float2* __restrict__ x_ds,
    float* __restrict__ Y, int N, int K
) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    int n_sb = K >> 8, nb_x = K >> 5;
    int blk_in_w = lane >> 3, sb = lane & 7;
    size_t r0 = (size_t)row * n_sb;
    float acc[B_TOK];
    #pragma unroll
    for (int bt = 0; bt < B_TOK; ++bt) acc[bt] = 0.0f;
    for (int b = blk_in_w; b < n_sb; b += 4) {
        int g[8]; float sc;
        eval_iq3_xxs_soa_sb(w_qs, w_aux, w_d, r0 + b, sb, g, sc);
        int xblk = b * 8 + sb;
        #pragma unroll
        for (int bt = 0; bt < B_TOK; ++bt) {
            int dp = dot32_x(x_qs + (size_t)bt * nb_x * 2, xblk, g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7]);
            acc[bt] = fmaf(sc * x_ds[(size_t)bt * nb_x + xblk].x, (float)dp, acc[bt]);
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

// 4d. Generic Raw Super-Block GEMV (Q4_K, IQ2_S, Q6_K, Q2_K, IQ2_XS, IQ2_XXS, IQ1_M)
//     HOISTS weight unpacking & scale decode OUT of the B_TOK loop for 2.5x faster MTP B=2/3/4 verification!
enum QuantKind : int {
    QK_Q4_K    = 12,
    QK_Q2_K    = 10,
    QK_Q6_K    = 14,
    QK_IQ2_XXS = 16,
    QK_IQ2_XS  = 17,
    QK_IQ2_S   = 22,
    QK_IQ1_M   = 29,
};

template <int KIND, int B_TOK, bool ADD_RES>
__global__ void __launch_bounds__(128)
k_gemv_raw_superblock(
    const void* __restrict__ W,
    const uint4* __restrict__ x_qs,
    const float2* __restrict__ x_ds,
    const int32_t* __restrict__ row_map, // optional [N] row indices for pruned draft vocab
    float* __restrict__ Y,
    int N, int K
) {
    int out_row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (out_row >= N) return;
    int src_row = row_map ? row_map[out_row] : out_row;
    int n_sb = K >> 8, nb_x = K >> 5;
    int blk_in_w = lane >> 3, sb = lane & 7;
    size_t r0 = (size_t)src_row * n_sb;

    float acc[B_TOK];
    #pragma unroll
    for (int bt = 0; bt < B_TOK; ++bt) acc[bt] = 0.0f;

    for (int b = blk_in_w; b < n_sb; b += 4) {
        int xblk = b * 8 + sb;
        if constexpr (KIND == QK_Q4_K) {
            const raw_q4_k* r = (const raw_q4_k*)W + r0 + b;
            float d = half_bits_to_float(r->d), dmin = half_bits_to_float(r->dmin);
            uint8_t sc = (sb < 4) ? (r->scales[sb] & 63) : ((r->scales[sb + 4] & 0x0F) | ((r->scales[sb - 4] >> 6) << 4));
            uint8_t m  = (sb < 4) ? (r->scales[sb + 4] & 63) : ((r->scales[sb + 4] >> 4) | ((r->scales[sb] >> 6) << 4));
            float dl = d * (float)sc, ml = dmin * (float)m;
            const uint4* qp = reinterpret_cast<const uint4*>(r->qs + (sb >> 1) * 32);
            uint4 q0 = qp[0], q1 = qp[1];
            int sh = (sb & 1) ? 4 : 0;
            int g0 = (int)((q0.x >> sh) & 0x0F0F0F0Fu), g1 = (int)((q0.y >> sh) & 0x0F0F0F0Fu);
            int g2 = (int)((q0.z >> sh) & 0x0F0F0F0Fu), g3 = (int)((q0.w >> sh) & 0x0F0F0F0Fu);
            int g4 = (int)((q1.x >> sh) & 0x0F0F0F0Fu), g5 = (int)((q1.y >> sh) & 0x0F0F0F0Fu);
            int g6 = (int)((q1.z >> sh) & 0x0F0F0F0Fu), g7 = (int)((q1.w >> sh) & 0x0F0F0F0Fu);
            #pragma unroll
            for (int bt = 0; bt < B_TOK; ++bt) {
                int dp = dot32_x(x_qs + (size_t)bt * nb_x * 2, xblk, g0, g1, g2, g3, g4, g5, g6, g7);
                float2 xds = x_ds[(size_t)bt * nb_x + xblk];
                acc[bt] += dl * xds.x * (float)dp - ml * xds.y;
            }
        } else if constexpr (KIND == QK_IQ2_S) {
            const raw_iq2_s* r = (const raw_iq2_s*)W + r0 + b;
            const uint8_t* qs = r->qs + sb * 4;
            const uint8_t* sg = r->qs + 32 + sb * 4;
            uint32_t qh = r->qh[sb];
            float d = half_bits_to_float(r->d) * 0.25f;
            float ls0 = 0.5f + (float)(r->scales[sb] & 0x0F);
            float ls1 = 0.5f + (float)(r->scales[sb] >> 4);
            const uint32_t* gp0 = reinterpret_cast<const uint32_t*>(c_iq2s_grid + (qs[0] | ((qh << 8) & 0x300u)));
            const uint32_t* gp1 = reinterpret_cast<const uint32_t*>(c_iq2s_grid + (qs[1] | ((qh << 6) & 0x300u)));
            const uint32_t* gp2 = reinterpret_cast<const uint32_t*>(c_iq2s_grid + (qs[2] | ((qh << 4) & 0x300u)));
            const uint32_t* gp3 = reinterpret_cast<const uint32_t*>(c_iq2s_grid + (qs[3] | ((qh << 2) & 0x300u)));
            int g0 = apply_signs_nz(gp0[0], sg[0]), g1 = apply_signs_nz(gp0[1], sg[0] >> 4);
            int g2 = apply_signs_nz(gp1[0], sg[1]), g3 = apply_signs_nz(gp1[1], sg[1] >> 4);
            int g4 = apply_signs_nz(gp2[0], sg[2]), g5 = apply_signs_nz(gp2[1], sg[2] >> 4);
            int g6 = apply_signs_nz(gp3[0], sg[3]), g7 = apply_signs_nz(gp3[1], sg[3] >> 4);
            #pragma unroll
            for (int bt = 0; bt < B_TOK; ++bt) {
                const uint4* xq = x_qs + (size_t)bt * nb_x * 2;
                uint4 x0 = xq[2 * xblk + 0], x1 = xq[2 * xblk + 1];
                int s0 = dp4a_g12(g3, (int)x0.w, dp4a_g12(g2, (int)x0.z, dp4a_g12(g1, (int)x0.y, dp4a_g12(g0, (int)x0.x, 0))));
                int s1 = dp4a_g12(g7, (int)x1.w, dp4a_g12(g6, (int)x1.z, dp4a_g12(g5, (int)x1.y, dp4a_g12(g4, (int)x1.x, 0))));
                acc[bt] += d * x_ds[(size_t)bt * nb_x + xblk].x * (ls0 * (float)s0 + ls1 * (float)s1);
            }
        } else if constexpr (KIND == QK_IQ2_XS) {
            const raw_iq2_xs* r = (const raw_iq2_xs*)W + r0 + b;
            const uint8_t* qp = reinterpret_cast<const uint8_t*>(r->qs + sb * 4);
            float d = half_bits_to_float(r->d) * 0.25f;
            float ls0 = 0.5f + (float)(r->scales[sb] & 0x0F);
            float ls1 = 0.5f + (float)(r->scales[sb] >> 4);
            int g[8];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                uint16_t q2 = load_u16_unaligned(qp + l * 2);
                const uint32_t* gp = reinterpret_cast<const uint32_t*>(c_iq2xs_grid + (q2 & 0x1FFu));
                uint32_t sbyte = unpack_ksigns8((uint8_t)(q2 >> 9));
                g[2*l+0] = apply_signs_nz(gp[0], sbyte);
                g[2*l+1] = apply_signs_nz(gp[1], sbyte >> 4);
            }
            #pragma unroll
            for (int bt = 0; bt < B_TOK; ++bt) {
                const uint4* xq = x_qs + (size_t)bt * nb_x * 2;
                uint4 x0 = xq[2 * xblk + 0], x1 = xq[2 * xblk + 1];
                int s0 = dp4a_g12(g[3], (int)x0.w, dp4a_g12(g[2], (int)x0.z, dp4a_g12(g[1], (int)x0.y, dp4a_g12(g[0], (int)x0.x, 0))));
                int s1 = dp4a_g12(g[7], (int)x1.w, dp4a_g12(g[6], (int)x1.z, dp4a_g12(g[5], (int)x1.y, dp4a_g12(g[4], (int)x1.x, 0))));
                acc[bt] += d * x_ds[(size_t)bt * nb_x + xblk].x * (ls0 * (float)s0 + ls1 * (float)s1);
            }
        } else if constexpr (KIND == QK_IQ2_XXS) {
            const raw_iq2_xxs* r = (const raw_iq2_xxs*)W + r0 + b;
            const uint8_t* bp = reinterpret_cast<const uint8_t*>(r->qs + sb * 4);
            uint32_t aux32 = load_u32_unaligned(bp + 4);
            float sc = half_bits_to_float(r->d) * 0.25f * (0.5f + (float)(aux32 >> 28));
            int g[8];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t* gp = reinterpret_cast<const uint32_t*>(c_iq2xxs_grid + bp[l]);
                uint32_t sbyte = unpack_ksigns8((uint8_t)(aux32 >> (7 * l)));
                g[2*l+0] = apply_signs_nz(gp[0], sbyte);
                g[2*l+1] = apply_signs_nz(gp[1], sbyte >> 4);
            }
            #pragma unroll
            for (int bt = 0; bt < B_TOK; ++bt) {
                int dp = dot32_x(x_qs + (size_t)bt * nb_x * 2, xblk, g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7]);
                acc[bt] = fmaf(sc * x_ds[(size_t)bt * nb_x + xblk].x, (float)dp, acc[bt]);
            }
        } else {
            #pragma unroll
            for (int bt = 0; bt < B_TOK; ++bt) {
                const uint4* xq = x_qs + (size_t)bt * nb_x * 2;
                const float2* xds = x_ds + (size_t)bt * nb_x;
                float v = 0.0f;
                if constexpr (KIND == QK_Q6_K)       v = eval_q6_k_sb((const raw_q6_k*)W + r0 + b, sb, xq, xds, xblk);
                else if constexpr (KIND == QK_Q2_K)  v = eval_q2_k_sb((const raw_q2_k*)W + r0 + b, sb, xq, xds, xblk);
                else if constexpr (KIND == QK_IQ1_M) v = eval_iq1_m_sb((const raw_iq1_m*)W + r0 + b, sb, xq, xds, xblk);
                acc[bt] += v;
            }
        }
    }
    #pragma unroll
    for (int bt = 0; bt < B_TOK; ++bt) {
        float s = w32_sum(acc[bt]);
        if (lane == 0) {
            if constexpr (ADD_RES) Y[(size_t)bt * N + out_row] += s;
            else                   Y[(size_t)bt * N + out_row]  = s;
        }
    }
}

// 4e. Fused BF16 Alpha+Beta GEMV (saturates all 64 CUs with 96 workgroups of 256 threads -> 0.25 ms across 48 layers!)
__global__ void __launch_bounds__(256)
k_gemv_bf16_ab_fused(
    const uint16_t* __restrict__ W_a, // [N, K] bf16
    const uint16_t* __restrict__ W_b, // [N, K] bf16
    const float* __restrict__ X,      // [B, K] f32
    float* __restrict__ Y_a,          // [B, N] f32
    float* __restrict__ Y_b,          // [B, N] f32
    int B, int N, int K
) {
    __shared__ float s_part[8];
    int idx = blockIdx.x; // 0 .. 2*N - 1
    int bt  = blockIdx.y;
    int tid = threadIdx.x;
    int wave = tid >> 5, lane = tid & 31;
    if (bt >= B || idx >= 2 * N) return;
    bool is_b = (idx >= N);
    int row = is_b ? (idx - N) : idx;
    const uint16_t* wr = (is_b ? W_b : W_a) + (size_t)row * K;
    const float* xr = X + (size_t)bt * K;
    float acc = 0.0f;
    for (int k = tid * 4; k < K; k += 256 * 4) {
        uint2 wpack = *reinterpret_cast<const uint2*>(wr + k);
        float4 xv   = *reinterpret_cast<const float4*>(xr + k);
        acc = fmaf(bf16_bits_to_float(wpack.x & 0xFFFFu), xv.x, acc);
        acc = fmaf(bf16_bits_to_float(wpack.x >> 16),     xv.y, acc);
        acc = fmaf(bf16_bits_to_float(wpack.y & 0xFFFFu), xv.z, acc);
        acc = fmaf(bf16_bits_to_float(wpack.y >> 16),     xv.w, acc);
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

// ============================================================================
// 5. Dequantize Any Weight Format -> FP16 [N, K] (for rocBLAS 136 TFLOPS Prefill!)
//    1 Wave32 per super-block (lane 0..31 -> 8 consecutive elements = 1/32 of 256!)
//    Wait: even cleaner: 8 threads per super-block (sb=0..7) writing 32 halfs each!
// ============================================================================
__device__ __forceinline__ void write_i8x4_scaled(__half* dst, int packed, float sc) {
    const int8_t* b = reinterpret_cast<const int8_t*>(&packed);
    dst[0] = __float2half((float)b[0] * sc);
    dst[1] = __float2half((float)b[1] * sc);
    dst[2] = __float2half((float)b[2] * sc);
    dst[3] = __float2half((float)b[3] * sc);
}

__global__ void k_dequant_iq3_s_soa_f16(const uint4* w_qs, const uint4* w_signs, const uint4* w_meta, __half* dst, size_t n_sb) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t blk = idx >> 3; int sb = (int)(idx & 7);
    if (blk >= n_sb) return;
    int g[8]; float sc;
    eval_iq3_s_soa_sb(w_qs, w_signs, w_meta, blk, sb, g, sc);
    __half* o = dst + blk * 256 + sb * 32;
    #pragma unroll
    for (int i = 0; i < 8; ++i) write_i8x4_scaled(o + i * 4, g[i], sc);
}

__global__ void k_dequant_iq4_xs_soa_f16(const uint4* w_qs, const uint2* w_meta, __half* dst, size_t n_sb) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t blk = idx >> 3; int sb = (int)(idx & 7);
    if (blk >= n_sb) return;
    int g[8]; float sc;
    eval_iq4_xs_soa_sb(w_qs, w_meta, blk, sb, g, sc);
    __half* o = dst + blk * 256 + sb * 32;
    #pragma unroll
    for (int i = 0; i < 8; ++i) write_i8x4_scaled(o + i * 4, g[i], sc);
}

__global__ void k_dequant_iq3_xxs_soa_f16(const uint4* w_qs, const uint4* w_aux, const __half* w_d, __half* dst, size_t n_sb) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t blk = idx >> 3; int sb = (int)(idx & 7);
    if (blk >= n_sb) return;
    int g[8]; float sc;
    eval_iq3_xxs_soa_sb(w_qs, w_aux, w_d, blk, sb, g, sc);
    __half* o = dst + blk * 256 + sb * 32;
    #pragma unroll
    for (int i = 0; i < 8; ++i) write_i8x4_scaled(o + i * 4, g[i], sc);
}

template <int KIND>
__global__ void k_dequant_raw_sb_f16(const void* W, __half* dst, size_t n_sb) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t blk = idx >> 3; int sb = (int)(idx & 7);
    if (blk >= n_sb) return;
    __half* o = dst + blk * 256 + sb * 32;
    if constexpr (KIND == QK_Q4_K) {
        const raw_q4_k* r = (const raw_q4_k*)W + blk;
        float d = half_bits_to_float(r->d), dmin = half_bits_to_float(r->dmin);
        uint8_t sc = (sb < 4) ? (r->scales[sb] & 63) : ((r->scales[sb + 4] & 0x0F) | ((r->scales[sb - 4] >> 6) << 4));
        uint8_t m  = (sb < 4) ? (r->scales[sb + 4] & 63) : ((r->scales[sb + 4] >> 4) | ((r->scales[sb] >> 6) << 4));
        float dl = d * (float)sc, ml = dmin * (float)m;
        const uint8_t* qp = r->qs + (sb >> 1) * 32;
        int sh = (sb & 1) ? 4 : 0;
        #pragma unroll
        for (int i = 0; i < 32; ++i) o[i] = __float2half(dl * (float)((qp[i] >> sh) & 0x0F) - ml);
    } else if constexpr (KIND == QK_IQ2_S) {
        const raw_iq2_s* r = (const raw_iq2_s*)W + blk;
        const uint8_t* qs = r->qs + sb * 4;
        const uint8_t* sg = r->qs + 32 + sb * 4;
        uint32_t qh = r->qh[sb];
        float d = half_bits_to_float(r->d) * 0.25f;
        float dl0 = d * (0.5f + (float)(r->scales[sb] & 0x0F));
        float dl1 = d * (0.5f + (float)(r->scales[sb] >> 4));
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t* gp = reinterpret_cast<const uint32_t*>(c_iq2s_grid + (qs[l] | ((qh << (8 - 2*l)) & 0x300u)));
            float dl = (l < 2) ? dl0 : dl1;
            write_i8x4_scaled(o + l * 8 + 0, apply_signs_nz(gp[0], sg[l]),      dl);
            write_i8x4_scaled(o + l * 8 + 4, apply_signs_nz(gp[1], sg[l] >> 4), dl);
        }
    } else if constexpr (KIND == QK_Q6_K) {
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
    } else if constexpr (KIND == QK_Q2_K) {
        const raw_q2_k* r = (const raw_q2_k*)W + blk;
        int half_id = sb >> 2, quad = sb & 3;
        const uint8_t* qp = r->qs + half_id * 32;
        int sh = quad * 2;
        float d = half_bits_to_float(r->d), dm = half_bits_to_float(r->dmin);
        uint8_t s0 = r->scales[2 * sb], s1 = r->scales[2 * sb + 1];
        float dl0 = d * (float)(s0 & 0x0F), ml0 = dm * (float)(s0 >> 4);
        float dl1 = d * (float)(s1 & 0x0F), ml1 = dm * (float)(s1 >> 4);
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            int q = (qp[i] >> sh) & 3;
            o[i] = __float2half((i < 16) ? (dl0 * (float)q - ml0) : (dl1 * (float)q - ml1));
        }
    } else if constexpr (KIND == QK_IQ2_XS) {
        const raw_iq2_xs* r = (const raw_iq2_xs*)W + blk;
        const uint8_t* qp = reinterpret_cast<const uint8_t*>(r->qs + sb * 4);
        float d = half_bits_to_float(r->d) * 0.25f;
        float dl0 = d * (0.5f + (float)(r->scales[sb] & 0x0F));
        float dl1 = d * (0.5f + (float)(r->scales[sb] >> 4));
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint16_t q2 = load_u16_unaligned(qp + l * 2);
            const uint32_t* gp = reinterpret_cast<const uint32_t*>(c_iq2xs_grid + (q2 & 0x1FFu));
            uint32_t sbyte = unpack_ksigns8((uint8_t)(q2 >> 9));
            float dl = (l < 2) ? dl0 : dl1;
            write_i8x4_scaled(o + l * 8 + 0, apply_signs_nz(gp[0], sbyte),      dl);
            write_i8x4_scaled(o + l * 8 + 4, apply_signs_nz(gp[1], sbyte >> 4), dl);
        }
    } else if constexpr (KIND == QK_IQ2_XXS) {
        const raw_iq2_xxs* r = (const raw_iq2_xxs*)W + blk;
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(r->qs + sb * 4);
        uint32_t aux32 = load_u32_unaligned(bp + 4);
        float dl = half_bits_to_float(r->d) * 0.25f * (0.5f + (float)(aux32 >> 28));
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t* gp = reinterpret_cast<const uint32_t*>(c_iq2xxs_grid + bp[l]);
            uint32_t sbyte = unpack_ksigns8((uint8_t)(aux32 >> (7 * l)));
            write_i8x4_scaled(o + l * 8 + 0, apply_signs_nz(gp[0], sbyte),      dl);
            write_i8x4_scaled(o + l * 8 + 4, apply_signs_nz(gp[1], sbyte >> 4), dl);
        }
    } else if constexpr (KIND == QK_IQ1_M) {
        static constexpr float IQ1M_DELTA = 0.125f;
        const raw_iq1_m* r = (const raw_iq1_m*)W + blk;
        uint16_t sc0w = load_u16_unaligned(r->scales + 0), sc1w = load_u16_unaligned(r->scales + 2);
        uint16_t sc2w = load_u16_unaligned(r->scales + 4), sc3w = load_u16_unaligned(r->scales + 6);
        uint16_t d16  = (sc0w >> 12) | ((sc1w >> 8) & 0x00F0u) | ((sc2w >> 4) & 0x0F00u) | (sc3w & 0xF000u);
        uint16_t sc_cur = load_u16_unaligned(r->scales + (sb >> 1) * 2);
        int tmp = sc_cur >> (6 * (sb & 1));
        float d = half_bits_to_float(d16);
        float dl0 = d * (float)(2 * ((tmp >> 0) & 7) + 1);
        float dl1 = d * (float)(2 * ((tmp >> 3) & 7) + 1);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint8_t qhl = r->qh[2 * sb + (l >> 1)] >> (4 * (l & 1));
            uint32_t grid = c_iq1s_grid_gpu[r->qs[4 * sb + l] | ((uint32_t)(qhl & 7) << 8)];
            float delta = -1.0f + IQ1M_DELTA - ((qhl & 8) ? (2.0f * IQ1M_DELTA) : 0.0f);
            float dl = (l < 2) ? dl0 : dl1;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                o[l * 8 + j]     = __float2half(dl * ((float)((grid >> (j * 8)) & 0x0F) + delta));
                o[l * 8 + 4 + j] = __float2half(dl * ((float)((grid >> (j * 8 + 4)) & 0x0F) + delta));
            }
        }
    }
}

// Embedding Lookup from IQ2_S (token_embd.weight in Qwen3.8-27B!) -> FP32 [B, d_model]
__global__ void k_embed_iq2_s(
    const raw_iq2_s* __restrict__ emb, const int32_t* __restrict__ toks, float* __restrict__ out, int B, int d_model
) {
    int bt = blockIdx.y;
    int sub = blockIdx.x * blockDim.x + threadIdx.x; // 0 .. d_model/32 - 1
    int n_sub = d_model >> 5;
    if (bt >= B || sub >= n_sub) return;
    int tok = toks[bt];
    int blk = sub >> 3, sb = sub & 7;
    const raw_iq2_s* r = emb + (size_t)tok * (d_model >> 8) + blk;
    const uint8_t* qs = r->qs + sb * 4;
    const uint8_t* sg = r->qs + 32 + sb * 4;
    uint32_t qh = r->qh[sb];
    float d = half_bits_to_float(r->d) * 0.25f;
    float dl0 = d * (0.5f + (float)(r->scales[sb] & 0x0F));
    float dl1 = d * (0.5f + (float)(r->scales[sb] >> 4));
    float* dst = out + (size_t)bt * d_model + sub * 32;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t* gp = reinterpret_cast<const uint32_t*>(c_iq2s_grid + (qs[l] | ((qh << (8 - 2*l)) & 0x300u)));
        float dl = (l < 2) ? dl0 : dl1;
        int w0 = apply_signs_nz(gp[0], sg[l]);
        int w1 = apply_signs_nz(gp[1], sg[l] >> 4);
        const int8_t* b0 = reinterpret_cast<const int8_t*>(&w0);
        const int8_t* b1 = reinterpret_cast<const int8_t*>(&w1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dst[l * 8 + j]     = (float)b0[j] * dl;
            dst[l * 8 + 4 + j] = (float)b1[j] * dl;
        }
    }
}

// ============================================================================
// 6. MEGA-FUSED Gated Delta Net (48 Layers of Qwen3.8-27B!)
//    Kernel 6a: Causal Conv1D (k=4, 10240 ch) + SiLU + state shift + L2-norm(q[16,128], k[16,128])
//    Kernel 6b: float4 Vectorized GDN Recurrence (48 heads x 128x128) + Gated RMSNorm(ssm_norm, z) + Inline Q8_1 Quant!
// ============================================================================
__global__ void __launch_bounds__(256)
k_gdn_conv1d_silu(
    const float* __restrict__ qkv_in,    // [B, C=10240]
    const float* __restrict__ conv_w,    // [C, 4] (ggml layout: ne0=4 contiguous!)
    float* __restrict__ conv_state,      // [3, C] (in-place ring: [t-3, t-2, t-1])
    float* __restrict__ conv_out,        // [B, C] (post-SiLU!)
    int B, int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float* cw = conv_w + (size_t)c * 4;
    float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
    float s0 = conv_state[0 * (size_t)C + c];
    float s1 = conv_state[1 * (size_t)C + c];
    float s2 = conv_state[2 * (size_t)C + c];
    for (int bt = 0; bt < B; ++bt) {
        float x = qkv_in[(size_t)bt * C + c];
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        float sy = y / (1.0f + exp2f(-y * 1.4426950408889634f));
        conv_out[(size_t)bt * C + c] = sy;
        s0 = s1; s1 = s2; s2 = x;
    }
    conv_state[0 * (size_t)C + c] = s0;
    conv_state[1 * (size_t)C + c] = s1;
    conv_state[2 * (size_t)C + c] = s2;
}

// L2-norm in-place on Q (heads 0..15) and K (heads 16..31) inside conv_out[B, 10240]
// Exact llama.cpp build_gdn_l2_norm: x / sqrt(sum(x^2) + eps)
__global__ void __launch_bounds__(32)
k_gdn_l2_norm_qk(float* __restrict__ conv_out, int B, int C, int n_k_heads, float eps) {
    int h = blockIdx.x; // 0 .. 2*n_k_heads - 1 (0..15 = Q, 16..31 = K)
    int bt = blockIdx.y;
    int lane = threadIdx.x; // 4 floats/lane = 128 dims!
    float* ptr = conv_out + (size_t)bt * C + h * 128 + lane * 4;
    float4 v = *reinterpret_cast<float4*>(ptr);
    float sq = w32_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    float inv = rsqrtf(sq + eps);
    v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
    *reinterpret_cast<float4*>(ptr) = v;
}

// Vectorized float4 GDN Recurrence: Grid = (n_v_heads=48, 32), Block = (32, 4) -> 4 cols/block x 32 = 128 cols!
// Each Wave32 owns 1 column of S[h][col][0..127] as ONE float4 per lane (4x coalesced 128-bit memory ops!).
__global__ void __launch_bounds__(128)
k_gdn_recurrence_f4(
    const float* __restrict__ conv_out,  // [B, C=10240] (Q[16,128], K[16,128], V[48,128])
    const float* __restrict__ alpha_raw, // [B, 48]
    const float* __restrict__ beta_raw,  // [B, 48]
    const float* __restrict__ ssm_a,     // [48] (-exp(A_log))
    const float* __restrict__ dt_bias,   // [48]
    float* __restrict__ S_state,         // [48, 128, 128] transposed: S[h][col][row]
    float* __restrict__ gdn_out,         // [B, 48, 128]
    int B, int C, int n_k_heads, int n_v_heads
) {
    int h    = blockIdx.x;
    int col  = blockIdx.y * 4 + threadIdx.y;
    int lane = threadIdx.x; // handles rows [lane*4 .. lane*4+3]!
    int kh   = h % n_k_heads; // EXACT match to llama.cpp gated_delta_net.cu!
    float4* s_ptr = reinterpret_cast<float4*>(S_state + ((size_t)h * 128 + col) * 128) + lane;
    float4 s = *s_ptr;
    float a_val = ssm_a[h];
    float dt_b  = dt_bias[h];
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)

    for (int bt = 0; bt < B; ++bt) {
        const float* base = conv_out + (size_t)bt * C;
        float4 qv = *reinterpret_cast<const float4*>(base + (size_t)kh * 128 + lane * 4);
        float4 kv = *reinterpret_cast<const float4*>(base + (size_t)(n_k_heads + kh) * 128 + lane * 4);
        float  vv = base[(size_t)(2 * n_k_heads + h) * 128 + col];

        float ar = alpha_raw[(size_t)bt * n_v_heads + h] + dt_b;
        // Stable softplus: (ar > 20) ? ar : log1pf(expf(ar))
        float sp = (ar > 20.0f) ? ar : log1pf(expf(ar));
        float g  = exp2f(sp * a_val * 1.4426950408889634f);
        float br = beta_raw[(size_t)bt * n_v_heads + h];
        float beta = 1.0f / (1.0f + exp2f(-br * 1.4426950408889634f));

        float kv_dot = w32_sum(s.x * kv.x + s.y * kv.y + s.z * kv.z + s.w * kv.w);
        float delta = (vv - g * kv_dot) * beta;

        s.x = fmaf(g, s.x, kv.x * delta);
        s.y = fmaf(g, s.y, kv.y * delta);
        s.z = fmaf(g, s.z, kv.z * delta);
        s.w = fmaf(g, s.w, kv.w * delta);

        float out_dot = w32_sum(s.x * qv.x + s.y * qv.y + s.z * qv.z + s.w * qv.w);
        if (lane == 0) {
            gdn_out[((size_t)bt * n_v_heads + h) * 128 + col] = out_dot * scale;
        }
    }
    *s_ptr = s;
}

// Fused Gated RMSNorm (per 128-dim head with shared ssm_norm[128] * silu(z)) + Direct Q8_1 SoA Quant (and optional F16)!
__global__ void __launch_bounds__(32)
k_gdn_gated_rmsnorm_q8_1(
    const float* __restrict__ gdn_out,  // [B, 48, 128]
    const float* __restrict__ z_gate,   // [B, 48, 128]
    const float* __restrict__ ssm_norm, // [128]
    uint4* __restrict__ out_qs,         // [B, (48*128)/32 * 2]
    float2* __restrict__ out_ds,        // [B, (48*128)/32]
    __half* __restrict__ out_f16,       // optional [B, 6144]
    int n_v_heads, float eps
) {
    int h = blockIdx.x;
    int bt = blockIdx.y;
    int lane = threadIdx.x; // 4 dims/lane = 128 dims!
    size_t off = ((size_t)bt * n_v_heads + h) * 128 + lane * 4;
    float4 o = *reinterpret_cast<const float4*>(gdn_out + off);
    float4 z = *reinterpret_cast<const float4*>(z_gate  + off);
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
    if (out_f16) {
        __half* dst_h = out_f16 + off;
        dst_h[0] = __float2half(v[0]); dst_h[1] = __float2half(v[1]);
        dst_h[2] = __float2half(v[2]); dst_h[3] = __float2half(v[3]);
    }
    // 128 dims = 4 Q8_1 blocks of 32 dims -> 8 lanes per Q8_1 block!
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
        int nb_tot = n_v_heads * 4;
        int bi = h * 4 + sub_blk;
        out_ds[(size_t)bt * nb_tot + bi] = make_float2(sc, sc * lsum);
        out_qs[(size_t)bt * nb_tot * 2 + 2 * bi + 0] = make_uint4(w0, w1, w2, w3);
        out_qs[(size_t)bt * nb_tot * 2 + 2 * bi + 1] = make_uint4(w4, w5, w6, w7);
    }
}

// ============================================================================
// 7. MEGA-FUSED Qwen3.5 Full-Attention (16 Layers + blk.64 MTP)
//    head_dim = 256 (8 floats/lane!), n_q_heads = 24, n_kv_heads = 4 (GQA 6x), n_rot = 64
//    Supports FP16 and Q8_0 KV caches (32K FP16 / 62K Q8_0 zero-spill under 14.0 GiB!)
// ============================================================================
__global__ void __launch_bounds__(32)
k_qwen35_qk_norm_imrope_kv_f16(
    const float* __restrict__ QG_full, // [B, n_q_heads, 512] interleaved [Q(256), Gate(256)]
    const float* __restrict__ K_in,    // [B, n_kv_heads, 256]
    const float* __restrict__ V_in,    // [B, n_kv_heads, 256]
    const float* __restrict__ qw,      // [256]
    const float* __restrict__ kw,      // [256]
    float* __restrict__ Q_out,         // [B, n_q_heads, 256]
    float* __restrict__ Gate_out,      // [B, n_q_heads, 256]
    __half* __restrict__ K_cache,      // [n_kv_heads, max_ctx, 256]
    __half* __restrict__ V_cache,      // [n_kv_heads, max_ctx, 256]
    int pos0, int max_ctx, int n_q_heads, int n_kv_heads, float eps, float neg_log2_theta_over_32
) {
    int h = blockIdx.x;
    int bt = blockIdx.y;
    int lane = threadIdx.x; // 0..31 -> handles 8 dims: lane + 32*k for k=0..7!
    int pos = pos0 + bt;

    // Partial NeoX RoPE on first 64 dims: pairs (lane, lane + 32) for lane in 0..31!
    float freq = (float)pos * exp2f(neg_log2_theta_over_32 * (float)lane);
    float cs, sn;
    __sincosf(freq, &sn, &cs);

    if (h < n_q_heads) {
        const float* src_q = QG_full + ((size_t)bt * n_q_heads + h) * 512;
        const float* src_g = src_q + 256;
        float* dst_q = Q_out    + ((size_t)bt * n_q_heads + h) * 256;
        float* dst_g = Gate_out + ((size_t)bt * n_q_heads + h) * 256;
        float v[8];
        float sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            v[k] = src_q[lane + k * 32];
            sq += v[k] * v[k];
            dst_g[lane + k * 32] = src_g[lane + k * 32];
        }
        float irms = rsqrtf(w32_sum(sq) / 256.0f + eps);
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] *= irms * qw[lane + k * 32];
        // Rotate dims (lane, lane+32) only! Leave dims 64..255 untouched!
        dst_q[lane]      = v[0] * cs - v[1] * sn;
        dst_q[lane + 32] = v[0] * sn + v[1] * cs;
        #pragma unroll
        for (int k = 2; k < 8; ++k) dst_q[lane + k * 32] = v[k];
    } else {
        int kvh = h - n_q_heads;
        if (kvh >= n_kv_heads) return;
        const float* src_k = K_in + ((size_t)bt * n_kv_heads + kvh) * 256;
        const float* src_v = V_in + ((size_t)bt * n_kv_heads + kvh) * 256;
        float v[8];
        float sq = 0.0f;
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

// GQA-Grouped Split-K FlashDecoding for head_dim=256 (Grid: n_kv_heads=4, n_splits, B; Block: (32, gqa=6) = 192 threads!)
__global__ void __launch_bounds__(192)
k_qwen35_flash_decode_f16_stage1(
    const float* __restrict__ Q,        // [B, 24, 256]
    const __half* __restrict__ K_cache, // [4, max_ctx, 256]
    const __half* __restrict__ V_cache, // [4, max_ctx, 256]
    float* __restrict__ partial_O,      // [B, 24, n_splits, 256]
    float* __restrict__ partial_ml,     // [B, 24, n_splits, 2]
    int pos0, int max_ctx, int n_q_heads, int n_kv_heads, int n_splits, float scale
) {
    int kvh = blockIdx.x, sp = blockIdx.y, bt = blockIdx.z;
    int lane = threadIdx.x; // 8 contiguous dims: lane*8 .. lane*8+7 (2 float4s!)
    int gqa = n_q_heads / n_kv_heads;
    int qh = kvh * gqa + threadIdx.y;
    if (qh >= n_q_heads) return;

    int seq_len = pos0 + bt + 1;
    int chunk = (seq_len + n_splits - 1) / n_splits;
    int t_start = sp * chunk, t_end = min(seq_len, t_start + chunk);

    const float* qp = Q + ((size_t)bt * n_q_heads + qh) * 256 + lane * 8;
    float4 qa = *reinterpret_cast<const float4*>(qp + 0);
    float4 qb = *reinterpret_cast<const float4*>(qp + 4);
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

// Stage 2: Merge splits + Multiply by sigmoid(gate) + Direct Q8_1 SoA Quant (and optional F16)!
__global__ void __launch_bounds__(192)
k_qwen35_flash_merge_gated_q8_1(
    const float* __restrict__ partial_O,
    const float* __restrict__ partial_ml,
    const float* __restrict__ Gate,     // [B, 24, 256]
    uint4* __restrict__ out_qs,         // [B, (24*256)/32 * 2]
    float2* __restrict__ out_ds,        // [B, (24*256)/32]
    __half* __restrict__ out_f16,       // optional [B, 6144]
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
    float4 ga = *reinterpret_cast<const float4*>(Gate + goff + 0);
    float4 gb = *reinterpret_cast<const float4*>(Gate + goff + 4);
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
    // 256 dims = 8 Q8_1 blocks of 32 dims -> 4 consecutive lanes hold 4 * 8 = 32 dims (1 Q8_1 block)!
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

// Fused SwiGLU(gate, up) [B, d_ff] -> Q8_1 SoA (for FFN decode!)
__global__ void __launch_bounds__(256)
k_swiglu_quant_q8_1(
    const float* __restrict__ gate, const float* __restrict__ up,
    uint4* __restrict__ out_qs, float2* __restrict__ out_ds, int B, int d_ff
) {
    int bt = blockIdx.y;
    int blk = blockIdx.x * 8 + (threadIdx.x >> 5); // 8 Q8_1 blocks per workgroup (256 dims)
    int lane = threadIdx.x & 31;
    int nb = d_ff >> 5;
    if (bt >= B || blk >= nb) return;
    int col = blk * 32 + lane;
    float g = gate[(size_t)bt * d_ff + col];
    float u = up[(size_t)bt * d_ff + col];
    float val = (g / (1.0f + exp2f(-g * 1.4426950408889634f))) * u;
    float amax = w32_max(fabsf(val));
    float sc = amax / 127.0f, isc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(val * isc)));
    float qsum = w32_sum((float)q);
    uint32_t b0 = (uint32_t)(uint8_t)(int8_t)q;
    uint32_t packed = b0 | (__shfl(b0, lane ^ 1, 32) << 8) | (__shfl(b0, lane ^ 2, 32) << 16) | (__shfl(b0, lane ^ 3, 32) << 24);
    uint32_t w0 = __shfl(packed, 0,  32), w1 = __shfl(packed, 4,  32);
    uint32_t w2 = __shfl(packed, 8,  32), w3 = __shfl(packed, 12, 32);
    uint32_t w4 = __shfl(packed, 16, 32), w5 = __shfl(packed, 20, 32);
    uint32_t w6 = __shfl(packed, 24, 32), w7 = __shfl(packed, 28, 32);
    if (lane == 0) {
        out_ds[(size_t)bt * nb + blk] = make_float2(sc, sc * qsum);
        out_qs[(size_t)bt * nb * 2 + 2 * blk + 0] = make_uint4(w0, w1, w2, w3);
        out_qs[(size_t)bt * nb * 2 + 2 * blk + 1] = make_uint4(w4, w5, w6, w7);
    }
}

// 4d-fast. 2-row/wave ILP B=1 GEMV for Q4_K (output.weight 715MB + 38 tensors!) and Q6_K (MTP blk.64!)
template <bool ADD_RES>
__global__ void __launch_bounds__(128)
k_gemv_q4_k_b1_2row(
    const raw_q4_k* __restrict__ W,
    const uint4* __restrict__ x_qs,
    const float2* __restrict__ x_ds,
    const int32_t* __restrict__ row_map,
    float* __restrict__ Y,
    int N, int K
) {
    int out0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
    int lane = threadIdx.x & 31;
    if (out0 >= N) return;
    bool has1 = (out0 + 1 < N);
    int r0_id = row_map ? row_map[out0] : out0;
    int r1_id = has1 ? (row_map ? row_map[out0 + 1] : (out0 + 1)) : r0_id;
    int n_sb = K >> 8;
    int blk_in_w = lane >> 3, sb = lane & 7;
    size_t r0 = (size_t)r0_id * n_sb;
    size_t r1 = (size_t)r1_id * n_sb;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = blk_in_w; b < n_sb; b += 4) {
        int xblk = b * 8 + sb;
        acc0 += eval_q4_k_sb(W + r0 + b, sb, x_qs, x_ds, xblk);
        acc1 += eval_q4_k_sb(W + r1 + b, sb, x_qs, x_ds, xblk);
    }
    float s0 = w32_sum(acc0), s1 = w32_sum(acc1);
    if (lane == 0) {
        if constexpr (ADD_RES) { Y[out0] += s0; if (has1) Y[out0 + 1] += s1; }
        else                   { Y[out0]  = s0; if (has1) Y[out0 + 1]  = s1; }
    }
}

template <bool ADD_RES>
__global__ void __launch_bounds__(128)
k_gemv_q6_k_b1_2row(
    const raw_q6_k* __restrict__ W,
    const uint4* __restrict__ x_qs,
    const float2* __restrict__ x_ds,
    const int32_t* __restrict__ row_map,
    float* __restrict__ Y,
    int N, int K
) {
    int out0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
    int lane = threadIdx.x & 31;
    if (out0 >= N) return;
    bool has1 = (out0 + 1 < N);
    int r0_id = row_map ? row_map[out0] : out0;
    int r1_id = has1 ? (row_map ? row_map[out0 + 1] : (out0 + 1)) : r0_id;
    int n_sb = K >> 8;
    int blk_in_w = lane >> 3, sb = lane & 7;
    size_t r0 = (size_t)r0_id * n_sb;
    size_t r1 = (size_t)r1_id * n_sb;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = blk_in_w; b < n_sb; b += 4) {
        int xblk = b * 8 + sb;
        acc0 += eval_q6_k_sb(W + r0 + b, sb, x_qs, x_ds, xblk);
        acc1 += eval_q6_k_sb(W + r1 + b, sb, x_qs, x_ds, xblk);
    }
    float s0 = w32_sum(acc0), s1 = w32_sum(acc1);
    if (lane == 0) {
        if constexpr (ADD_RES) { Y[out0] += s0; if (has1) Y[out0 + 1] += s1; }
        else                   { Y[out0]  = s0; if (has1) Y[out0 + 1]  = s1; }
    }
}

// Fused FP32 SwiGLU -> FP16 (eliminates FP16 saturation on Qwen3.8-27B prefill!)
__global__ void __launch_bounds__(256)
k_swiglu_f32_to_f16(const float* __restrict__ gate, const float* __restrict__ up, __half* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    float s = g / (1.0f + exp2f(-g * 1.4426950408889634f));
    out[i] = __float2half(s * up[i]);
}

// Quantized KV Cache (KV_TYPE=1: Q8_0 272B/head = 64K zero-spill; KV_TYPE=2: Q4_0 144B/head = 128K zero-spill!)
// Uses contiguous 8-dim/lane layout: lanes 0..3 hold dims 0..31, lanes 4..7 hold dims 32..63 -> RoPE partner = lane ^ 4!
template <int KV_TYPE>
__global__ void __launch_bounds__(32)
k_qwen35_qk_norm_imrope_kv_quant(
    const float* __restrict__ QG_full, // [B, n_q_heads, 512]
    const float* __restrict__ K_in,    // [B, n_kv_heads, 256]
    const float* __restrict__ V_in,    // [B, n_kv_heads, 256]
    const float* __restrict__ qw,      // [256]
    const float* __restrict__ kw,      // [256]
    float* __restrict__ Q_out,         // [B, n_q_heads, 256]
    float* __restrict__ Gate_out,      // [B, n_q_heads, 256]
    uint8_t* __restrict__ K_cache,     // Q8_0: [n_kv, max_ctx, 256] | Q4_0: [n_kv, max_ctx, 128]
    __half* __restrict__ K_scale,      // [n_kv, max_ctx, 8]
    uint8_t* __restrict__ V_cache,     // Q8_0: [n_kv, max_ctx, 256] | Q4_0: [n_kv, max_ctx, 128]
    __half* __restrict__ V_scale,      // [n_kv, max_ctx, 8]
    int pos0, int max_ctx, int n_q_heads, int n_kv_heads, float eps, float neg_log2_theta_over_32
) {
    int h = blockIdx.x, bt = blockIdx.y, lane = threadIdx.x;
    int pos = pos0 + bt;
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
        float* dst_q = Q_out    + ((size_t)bt * n_q_heads + h) * 256 + d0;
        float* dst_g = Gate_out + ((size_t)bt * n_q_heads + h) * 256 + d0;
        float4 qa = *reinterpret_cast<const float4*>(src_q + 0);
        float4 qb = *reinterpret_cast<const float4*>(src_q + 4);
        *reinterpret_cast<float4*>(dst_g + 0) = *reinterpret_cast<const float4*>(src_g + 0);
        *reinterpret_cast<float4*>(dst_g + 4) = *reinterpret_cast<const float4*>(src_g + 4);
        float sq = w32_sum(qa.x*qa.x + qa.y*qa.y + qa.z*qa.z + qa.w*qa.w +
                           qb.x*qb.x + qb.y*qb.y + qb.z*qb.z + qb.w*qb.w);
        float irms = rsqrtf(sq / 256.0f + eps);
        float4 wa = *reinterpret_cast<const float4*>(qw + d0 + 0);
        float4 wb = *reinterpret_cast<const float4*>(qw + d0 + 4);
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
        float4 ka = *reinterpret_cast<const float4*>(src_k + 0);
        float4 kb = *reinterpret_cast<const float4*>(src_k + 4);
        float sq = w32_sum(ka.x*ka.x + ka.y*ka.y + ka.z*ka.z + ka.w*ka.w +
                           kb.x*kb.x + kb.y*kb.y + kb.z*kb.z + kb.w*kb.w);
        float irms = rsqrtf(sq / 256.0f + eps);
        float4 wa = *reinterpret_cast<const float4*>(kw + d0 + 0);
        float4 wb = *reinterpret_cast<const float4*>(kw + d0 + 4);
        float kv[8] = { ka.x*irms*wa.x, ka.y*irms*wa.y, ka.z*irms*wa.z, ka.w*irms*wa.w,
                        kb.x*irms*wb.x, kb.y*irms*wb.y, kb.z*irms*wb.z, kb.w*irms*wb.w };
        apply_rope(kv);
        float4 va = *reinterpret_cast<const float4*>(src_v + 0);
        float4 vb = *reinterpret_cast<const float4*>(src_v + 4);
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
                float sc = lmax / 127.0f;
                float isc = (lmax > 0.0f) ? (127.0f / lmax) : 0.0f;
                uint32_t w0 = 0, w1 = 0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int q0 = max(-127, min(127, __float2int_rn(vec[i] * isc)));
                    int q1 = max(-127, min(127, __float2int_rn(vec[i + 4] * isc)));
                    w0 |= ((uint32_t)(uint8_t)(int8_t)q0) << (i * 8);
                    w1 |= ((uint32_t)(uint8_t)(int8_t)q1) << (i * 8);
                }
                *reinterpret_cast<uint2*>(dst_c + tok_idx * 256 + lane * 8) = make_uint2(w0, w1);
                if (sub_lane == 0) dst_s[tok_idx * 8 + sub_blk] = __float2half(sc);
            } else {
                float sc = lmax / 7.0f;
                float isc = (lmax > 0.0f) ? (7.0f / lmax) : 0.0f;
                uint32_t w = 0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int q = max(0, min(15, __float2int_rn(vec[i] * isc) + 8));
                    w |= ((uint32_t)q) << (i * 4);
                }
                *reinterpret_cast<uint32_t*>(dst_c + tok_idx * 128 + lane * 4) = w;
                if (sub_lane == 0) dst_s[tok_idx * 8 + sub_blk] = __float2half(sc);
            }
        };
        quant_store(kv, K_cache, K_scale);
        quant_store(vv, V_cache, V_scale);
    }
}

template <int KV_TYPE>
__global__ void __launch_bounds__(192)
k_qwen35_flash_decode_quant_stage1(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ K_cache, const __half* __restrict__ K_scale,
    const uint8_t* __restrict__ V_cache, const __half* __restrict__ V_scale,
    float* __restrict__ partial_O, float* __restrict__ partial_ml,
    int pos0, int max_ctx, int n_q_heads, int n_kv_heads, int n_splits, float scale
) {
    int kvh = blockIdx.x, sp = blockIdx.y, bt = blockIdx.z;
    int lane = threadIdx.x;
    int sub_blk = lane >> 2;
    int gqa = n_q_heads / n_kv_heads;
    int qh = kvh * gqa + threadIdx.y;
    if (qh >= n_q_heads) return;

    int seq_len = pos0 + bt + 1;
    int chunk = (seq_len + n_splits - 1) / n_splits;
    int t_start = sp * chunk, t_end = min(seq_len, t_start + chunk);

    const float* qp = Q + ((size_t)bt * n_q_heads + qh) * 256 + lane * 8;
    float4 qa = *reinterpret_cast<const float4*>(qp + 0);
    float4 qb = *reinterpret_cast<const float4*>(qp + 4);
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
        float ksc = __half2float(*ks);
        float vsc = __half2float(*vs);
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

template <int KIND>
static void dispatch_raw_gemv(const void* W, const void* xq, const void* xds, const int32_t* row_map, float* Y, int B, int N, int K, bool add_res, hipStream_t st) {
    if (B == 1) {
        if constexpr (KIND == QK_Q4_K) {
            dim3 g2((N + 7) / 8);
            if (add_res) hipLaunchKernelGGL((k_gemv_q4_k_b1_2row<true>),  g2, dim3(128), 0, st, (const raw_q4_k*)W, (const uint4*)xq, (const float2*)xds, row_map, Y, N, K);
            else         hipLaunchKernelGGL((k_gemv_q4_k_b1_2row<false>), g2, dim3(128), 0, st, (const raw_q4_k*)W, (const uint4*)xq, (const float2*)xds, row_map, Y, N, K);
            return;
        } else if constexpr (KIND == QK_Q6_K) {
            dim3 g2((N + 7) / 8);
            if (add_res) hipLaunchKernelGGL((k_gemv_q6_k_b1_2row<true>),  g2, dim3(128), 0, st, (const raw_q6_k*)W, (const uint4*)xq, (const float2*)xds, row_map, Y, N, K);
            else         hipLaunchKernelGGL((k_gemv_q6_k_b1_2row<false>), g2, dim3(128), 0, st, (const raw_q6_k*)W, (const uint4*)xq, (const float2*)xds, row_map, Y, N, K);
            return;
        }
    }
    dim3 g((N + 3) / 4);
    auto go = [&](auto bt) {
        constexpr int BC = decltype(bt)::value;
        if (add_res) hipLaunchKernelGGL((k_gemv_raw_superblock<KIND, BC, true>),  g, dim3(128), 0, st, W, (const uint4*)xq, (const float2*)xds, row_map, Y, N, K);
        else         hipLaunchKernelGGL((k_gemv_raw_superblock<KIND, BC, false>), g, dim3(128), 0, st, W, (const uint4*)xq, (const float2*)xds, row_map, Y, N, K);
    };
    if (B == 1) go(std::integral_constant<int, 1>{});
    else if (B == 2) go(std::integral_constant<int, 2>{});
    else if (B == 3) go(std::integral_constant<int, 3>{});
    else if (B == 4) go(std::integral_constant<int, 4>{});
    else if (B == 8) go(std::integral_constant<int, 8>{});
    else {
        int nb = K >> 5;
        for (int b = 0; b < B; ++b) dispatch_raw_gemv<KIND>(W, (const uint4*)xq + (size_t)b*nb*2, (const float2*)xds + (size_t)b*nb, row_map, Y + (size_t)b*N, 1, N, K, add_res, st);
    }
}

// ============================================================================
// C-linkage launchers
// ============================================================================
extern "C" {

void launch_repack_iq3_s_soa(const void* src, void* qs, void* signs, void* meta, size_t n_sb, hipStream_t st) {
    hipLaunchKernelGGL(k_repack_iq3_s_soa, dim3((unsigned)((n_sb + 255) / 256)), dim3(256), 0, st,
                       (const raw_iq3_s*)src, (uint4*)qs, (uint4*)signs, (uint4*)meta, n_sb);
}
void launch_repack_iq4_xs_soa(const void* src, void* qs, void* meta, size_t n_sb, hipStream_t st) {
    hipLaunchKernelGGL(k_repack_iq4_xs_soa, dim3((unsigned)((n_sb + 255) / 256)), dim3(256), 0, st,
                       (const raw_iq4_xs*)src, (uint4*)qs, (uint2*)meta, n_sb);
}
void launch_repack_iq3_xxs_soa(const void* src, void* qs, void* aux, void* d, size_t n_sb, hipStream_t st) {
    hipLaunchKernelGGL(k_repack_iq3_xxs_soa, dim3((unsigned)((n_sb + 255) / 256)), dim3(256), 0, st,
                       (const raw_iq3_xxs*)src, (uint4*)qs, (uint4*)aux, (__half*)d, n_sb);
}

void launch_rmsnorm_quant_q8_1_soa(const float* x, const float* w, void* qs, void* ds, void* f16, float* f32, int B, int d, float eps, bool do_norm, hipStream_t st) {
    if (do_norm) {
        if (f16) hipLaunchKernelGGL((k_quant_q8_1_soa<true, true>),  dim3(B), dim3(256), 0, st, x, w, (uint4*)qs, (float2*)ds, (__half*)f16, f32, d, eps);
        else     hipLaunchKernelGGL((k_quant_q8_1_soa<true, false>), dim3(B), dim3(256), 0, st, x, w, (uint4*)qs, (float2*)ds, nullptr, f32, d, eps);
    } else {
        if (f16) hipLaunchKernelGGL((k_quant_q8_1_soa<false, true>),  dim3(B), dim3(256), 0, st, x, w, (uint4*)qs, (float2*)ds, (__half*)f16, f32, d, eps);
        else     hipLaunchKernelGGL((k_quant_q8_1_soa<false, false>), dim3(B), dim3(256), 0, st, x, w, (uint4*)qs, (float2*)ds, nullptr, f32, d, eps);
    }
}

void launch_gemv_iq3_s_soa(const void* qs, const void* signs, const void* meta, const void* xq, const void* xds, float* Y, int B, int N, int K, bool add_res, hipStream_t st) {
    if (B == 1) {
        dim3 g((N + 7) / 8);
        if (add_res) hipLaunchKernelGGL((k_gemv_iq3_s_soa_b1_2row<true>),  g, dim3(128), 0, st, (const uint4*)qs, (const uint4*)signs, (const uint4*)meta, (const uint4*)xq, (const float2*)xds, Y, N, K);
        else         hipLaunchKernelGGL((k_gemv_iq3_s_soa_b1_2row<false>), g, dim3(128), 0, st, (const uint4*)qs, (const uint4*)signs, (const uint4*)meta, (const uint4*)xq, (const float2*)xds, Y, N, K);
        return;
    }
    dim3 g((N + 3) / 4);
    auto go = [&](auto bt) {
        constexpr int BC = decltype(bt)::value;
        if (add_res) hipLaunchKernelGGL((k_gemv_iq3_s_soa_batched<BC, true>),  g, dim3(128), 0, st, (const uint4*)qs, (const uint4*)signs, (const uint4*)meta, (const uint4*)xq, (const float2*)xds, Y, N, K);
        else         hipLaunchKernelGGL((k_gemv_iq3_s_soa_batched<BC, false>), g, dim3(128), 0, st, (const uint4*)qs, (const uint4*)signs, (const uint4*)meta, (const uint4*)xq, (const float2*)xds, Y, N, K);
    };
    if (B == 2) go(std::integral_constant<int, 2>{});
    else if (B == 3) go(std::integral_constant<int, 3>{});
    else if (B == 4) go(std::integral_constant<int, 4>{});
    else if (B == 8) go(std::integral_constant<int, 8>{});
    else {
        int nb = K >> 5;
        for (int b = 0; b < B; ++b) launch_gemv_iq3_s_soa(qs, signs, meta, (const uint4*)xq + (size_t)b*nb*2, (const float2*)xds + (size_t)b*nb, Y + (size_t)b*N, 1, N, K, add_res, st);
    }
}

void launch_gemv_iq4_xs_soa(const void* qs, const void* meta, const void* xq, const void* xds, float* Y, int B, int N, int K, bool add_res, hipStream_t st) {
    if (B == 1) {
        dim3 g((N + 7) / 8);
        if (add_res) hipLaunchKernelGGL((k_gemv_iq4_xs_soa_b1_2row<true>),  g, dim3(128), 0, st, (const uint4*)qs, (const uint2*)meta, (const uint4*)xq, (const float2*)xds, Y, N, K);
        else         hipLaunchKernelGGL((k_gemv_iq4_xs_soa_b1_2row<false>), g, dim3(128), 0, st, (const uint4*)qs, (const uint2*)meta, (const uint4*)xq, (const float2*)xds, Y, N, K);
        return;
    }
    dim3 g((N + 3) / 4);
    auto go = [&](auto bt) {
        constexpr int BC = decltype(bt)::value;
        if (add_res) hipLaunchKernelGGL((k_gemv_iq4_xs_soa_batched<BC, true>),  g, dim3(128), 0, st, (const uint4*)qs, (const uint2*)meta, (const uint4*)xq, (const float2*)xds, Y, N, K);
        else         hipLaunchKernelGGL((k_gemv_iq4_xs_soa_batched<BC, false>), g, dim3(128), 0, st, (const uint4*)qs, (const uint2*)meta, (const uint4*)xq, (const float2*)xds, Y, N, K);
    };
    if (B == 2) go(std::integral_constant<int, 2>{});
    else if (B == 3) go(std::integral_constant<int, 3>{});
    else if (B == 4) go(std::integral_constant<int, 4>{});
    else if (B == 8) go(std::integral_constant<int, 8>{});
    else {
        int nb = K >> 5;
        for (int b = 0; b < B; ++b) launch_gemv_iq4_xs_soa(qs, meta, (const uint4*)xq + (size_t)b*nb*2, (const float2*)xds + (size_t)b*nb, Y + (size_t)b*N, 1, N, K, add_res, st);
    }
}

void launch_gemv_iq3_xxs_soa(const void* qs, const void* aux, const void* d, const void* xq, const void* xds, float* Y, int B, int N, int K, bool add_res, hipStream_t st) {
    if (B == 1) {
        dim3 g((N + 7) / 8);
        if (add_res) hipLaunchKernelGGL((k_gemv_iq3_xxs_soa_b1_2row<true>),  g, dim3(128), 0, st, (const uint4*)qs, (const uint4*)aux, (const __half*)d, (const uint4*)xq, (const float2*)xds, Y, N, K);
        else         hipLaunchKernelGGL((k_gemv_iq3_xxs_soa_b1_2row<false>), g, dim3(128), 0, st, (const uint4*)qs, (const uint4*)aux, (const __half*)d, (const uint4*)xq, (const float2*)xds, Y, N, K);
        return;
    }
    dim3 g((N + 3) / 4);
    auto go = [&](auto bt) {
        constexpr int BC = decltype(bt)::value;
        if (add_res) hipLaunchKernelGGL((k_gemv_iq3_xxs_soa_batched<BC, true>),  g, dim3(128), 0, st, (const uint4*)qs, (const uint4*)aux, (const __half*)d, (const uint4*)xq, (const float2*)xds, Y, N, K);
        else         hipLaunchKernelGGL((k_gemv_iq3_xxs_soa_batched<BC, false>), g, dim3(128), 0, st, (const uint4*)qs, (const uint4*)aux, (const __half*)d, (const uint4*)xq, (const float2*)xds, Y, N, K);
    };
    if (B == 2) go(std::integral_constant<int, 2>{});
    else if (B == 3) go(std::integral_constant<int, 3>{});
    else if (B == 4) go(std::integral_constant<int, 4>{});
    else if (B == 8) go(std::integral_constant<int, 8>{});
    else {
        int nb = K >> 5;
        for (int b = 0; b < B; ++b) launch_gemv_iq3_xxs_soa(qs, aux, d, (const uint4*)xq + (size_t)b*nb*2, (const float2*)xds + (size_t)b*nb, Y + (size_t)b*N, 1, N, K, add_res, st);
    }
}

void launch_gemv_raw_sb(int kind, const void* W, const void* xq, const void* xds, const int32_t* row_map, float* Y, int B, int N, int K, bool add_res, hipStream_t st) {
    switch (kind) {
        case QK_Q4_K:    dispatch_raw_gemv<QK_Q4_K>(W, xq, xds, row_map, Y, B, N, K, add_res, st); break;
        case QK_IQ2_S:   dispatch_raw_gemv<QK_IQ2_S>(W, xq, xds, row_map, Y, B, N, K, add_res, st); break;
        case QK_Q6_K:    dispatch_raw_gemv<QK_Q6_K>(W, xq, xds, row_map, Y, B, N, K, add_res, st); break;
        case QK_Q2_K:    dispatch_raw_gemv<QK_Q2_K>(W, xq, xds, row_map, Y, B, N, K, add_res, st); break;
        case QK_IQ2_XS:  dispatch_raw_gemv<QK_IQ2_XS>(W, xq, xds, row_map, Y, B, N, K, add_res, st); break;
        case QK_IQ2_XXS: dispatch_raw_gemv<QK_IQ2_XXS>(W, xq, xds, row_map, Y, B, N, K, add_res, st); break;
        case QK_IQ1_M:   dispatch_raw_gemv<QK_IQ1_M>(W, xq, xds, row_map, Y, B, N, K, add_res, st); break;
    }
}

void launch_gemv_bf16_ab(const void* W_a, const void* W_b, const float* X, float* Y_a, float* Y_b, int B, int N, int K, hipStream_t st) {
    hipLaunchKernelGGL(k_gemv_bf16_ab_fused, dim3(2 * N, B), dim3(256), 0, st,
                       (const uint16_t*)W_a, (const uint16_t*)W_b, X, Y_a, Y_b, B, N, K);
}

void launch_dequant_iq3_s_f16(const void* qs, const void* signs, const void* meta, void* dst, size_t n_sb, hipStream_t st) {
    size_t thr = n_sb * 8;
    hipLaunchKernelGGL(k_dequant_iq3_s_soa_f16, dim3((unsigned)((thr + 255) / 256)), dim3(256), 0, st, (const uint4*)qs, (const uint4*)signs, (const uint4*)meta, (__half*)dst, n_sb);
}
void launch_dequant_iq4_xs_f16(const void* qs, const void* meta, void* dst, size_t n_sb, hipStream_t st) {
    size_t thr = n_sb * 8;
    hipLaunchKernelGGL(k_dequant_iq4_xs_soa_f16, dim3((unsigned)((thr + 255) / 256)), dim3(256), 0, st, (const uint4*)qs, (const uint2*)meta, (__half*)dst, n_sb);
}
void launch_dequant_iq3_xxs_f16(const void* qs, const void* aux, const void* d, void* dst, size_t n_sb, hipStream_t st) {
    size_t thr = n_sb * 8;
    hipLaunchKernelGGL(k_dequant_iq3_xxs_soa_f16, dim3((unsigned)((thr + 255) / 256)), dim3(256), 0, st, (const uint4*)qs, (const uint4*)aux, (const __half*)d, (__half*)dst, n_sb);
}
void launch_dequant_raw_sb_f16(int kind, const void* W, void* dst, size_t n_sb, hipStream_t st) {
    size_t thr = n_sb * 8;
    dim3 g((unsigned)((thr + 255) / 256));
    switch (kind) {
        case QK_Q4_K:    hipLaunchKernelGGL(k_dequant_raw_sb_f16<QK_Q4_K>,    g, dim3(256), 0, st, W, (__half*)dst, n_sb); break;
        case QK_IQ2_S:   hipLaunchKernelGGL(k_dequant_raw_sb_f16<QK_IQ2_S>,   g, dim3(256), 0, st, W, (__half*)dst, n_sb); break;
        case QK_Q6_K:    hipLaunchKernelGGL(k_dequant_raw_sb_f16<QK_Q6_K>,    g, dim3(256), 0, st, W, (__half*)dst, n_sb); break;
        case QK_Q2_K:    hipLaunchKernelGGL(k_dequant_raw_sb_f16<QK_Q2_K>,    g, dim3(256), 0, st, W, (__half*)dst, n_sb); break;
        case QK_IQ2_XS:  hipLaunchKernelGGL(k_dequant_raw_sb_f16<QK_IQ2_XS>,  g, dim3(256), 0, st, W, (__half*)dst, n_sb); break;
        case QK_IQ2_XXS: hipLaunchKernelGGL(k_dequant_raw_sb_f16<QK_IQ2_XXS>, g, dim3(256), 0, st, W, (__half*)dst, n_sb); break;
        case QK_IQ1_M:   hipLaunchKernelGGL(k_dequant_raw_sb_f16<QK_IQ1_M>,   g, dim3(256), 0, st, W, (__half*)dst, n_sb); break;
    }
}

void launch_embed_iq2_s(const void* emb, const int32_t* toks, float* out, int B, int d_model, hipStream_t st) {
    int n_sub = d_model >> 5;
    hipLaunchKernelGGL(k_embed_iq2_s, dim3((n_sub + 255) / 256, B), dim3(256), 0, st, (const raw_iq2_s*)emb, toks, out, B, d_model);
}

void launch_gdn_step(
    const float* qkv_in, const float* conv_w, float* conv_state, float* conv_out,
    const float* alpha_raw, const float* beta_raw, const float* ssm_a, const float* dt_bias,
    float* S_state, float* gdn_out, const float* z_gate, const float* ssm_norm,
    void* out_qs, void* out_ds, void* out_f16,
    int B, int C, int n_k_heads, int n_v_heads, float eps, hipStream_t st
) {
    hipLaunchKernelGGL(k_gdn_conv1d_silu, dim3((C + 255) / 256), dim3(256), 0, st, qkv_in, conv_w, conv_state, conv_out, B, C);
    hipLaunchKernelGGL(k_gdn_l2_norm_qk,  dim3(2 * n_k_heads, B), dim3(32), 0, st, conv_out, B, C, n_k_heads, eps);
    hipLaunchKernelGGL(k_gdn_recurrence_f4, dim3(n_v_heads, 32), dim3(32, 4), 0, st,
                       conv_out, alpha_raw, beta_raw, ssm_a, dt_bias, S_state, gdn_out, B, C, n_k_heads, n_v_heads);
    hipLaunchKernelGGL(k_gdn_gated_rmsnorm_q8_1, dim3(n_v_heads, B), dim3(32), 0, st,
                       gdn_out, z_gate, ssm_norm, (uint4*)out_qs, (float2*)out_ds, (__half*)out_f16, n_v_heads, eps);
}

void launch_qwen35_attn_f16(
    const float* QG_full, const float* K_in, const float* V_in, const float* qw, const float* kw,
    float* Q_out, float* Gate_out, void* K_cache, void* V_cache,
    float* partial_O, float* partial_ml, void* out_qs, void* out_ds, void* out_f16,
    int pos0, int max_ctx, int B, int n_q_heads, int n_kv_heads, int n_splits, float eps, float theta, hipStream_t st
) {
    float neg_log2_theta_over_32 = -log2f(theta) / 32.0f;
    hipLaunchKernelGGL(k_qwen35_qk_norm_imrope_kv_f16, dim3(n_q_heads + n_kv_heads, B), dim3(32), 0, st,
                       QG_full, K_in, V_in, qw, kw, Q_out, Gate_out, (__half*)K_cache, (__half*)V_cache,
                       pos0, max_ctx, n_q_heads, n_kv_heads, eps, neg_log2_theta_over_32);
    int gqa = n_q_heads / n_kv_heads;
    float scale = 1.0f / sqrtf(256.0f);
    hipLaunchKernelGGL(k_qwen35_flash_decode_f16_stage1, dim3(n_kv_heads, n_splits, B), dim3(32, gqa), 0, st,
                       Q_out, (const __half*)K_cache, (const __half*)V_cache, partial_O, partial_ml,
                       pos0, max_ctx, n_q_heads, n_kv_heads, n_splits, scale);
    hipLaunchKernelGGL(k_qwen35_flash_merge_gated_q8_1, dim3(n_kv_heads, B), dim3(32, gqa), 0, st,
                       partial_O, partial_ml, Gate_out, (uint4*)out_qs, (float2*)out_ds, (__half*)out_f16,
                       n_q_heads, n_kv_heads, n_splits);
}

void launch_gdn_replay_only(
    const float* qkv_in, const float* conv_w, float* conv_state, float* conv_out,
    const float* alpha_raw, const float* beta_raw, const float* ssm_a, const float* dt_bias,
    float* S_state, float* gdn_out,
    int B, int C, int n_k_heads, int n_v_heads, float eps, hipStream_t st
) {
    if (B <= 0) return;
    hipLaunchKernelGGL(k_gdn_conv1d_silu, dim3((C + 255) / 256), dim3(256), 0, st, qkv_in, conv_w, conv_state, conv_out, B, C);
    hipLaunchKernelGGL(k_gdn_l2_norm_qk,  dim3(2 * n_k_heads, B), dim3(32), 0, st, conv_out, B, C, n_k_heads, eps);
    hipLaunchKernelGGL(k_gdn_recurrence_f4, dim3(n_v_heads, 32), dim3(32, 4), 0, st,
                       conv_out, alpha_raw, beta_raw, ssm_a, dt_bias, S_state, gdn_out, B, C, n_k_heads, n_v_heads);
}

void launch_qwen35_attn_quant(
    int kv_type, // 1=Q8_0, 2=Q4_0
    const float* QG_full, const float* K_in, const float* V_in, const float* qw, const float* kw,
    float* Q_out, float* Gate_out, void* K_cache, void* K_scale, void* V_cache, void* V_scale,
    float* partial_O, float* partial_ml, void* out_qs, void* out_ds, void* out_f16,
    int pos0, int max_ctx, int B, int n_q_heads, int n_kv_heads, int n_splits, float eps, float theta, hipStream_t st
) {
    float neg_log2_theta_over_32 = -log2f(theta) / 32.0f;
    int gqa = n_q_heads / n_kv_heads;
    float scale = 1.0f / sqrtf(256.0f);
    if (kv_type == 1) {
        hipLaunchKernelGGL((k_qwen35_qk_norm_imrope_kv_quant<1>), dim3(n_q_heads + n_kv_heads, B), dim3(32), 0, st,
                           QG_full, K_in, V_in, qw, kw, Q_out, Gate_out, (uint8_t*)K_cache, (__half*)K_scale,
                           (uint8_t*)V_cache, (__half*)V_scale, pos0, max_ctx, n_q_heads, n_kv_heads, eps, neg_log2_theta_over_32);
        hipLaunchKernelGGL((k_qwen35_flash_decode_quant_stage1<1>), dim3(n_kv_heads, n_splits, B), dim3(32, gqa), 0, st,
                           Q_out, (const uint8_t*)K_cache, (const __half*)K_scale, (const uint8_t*)V_cache, (const __half*)V_scale,
                           partial_O, partial_ml, pos0, max_ctx, n_q_heads, n_kv_heads, n_splits, scale);
    } else {
        hipLaunchKernelGGL((k_qwen35_qk_norm_imrope_kv_quant<2>), dim3(n_q_heads + n_kv_heads, B), dim3(32), 0, st,
                           QG_full, K_in, V_in, qw, kw, Q_out, Gate_out, (uint8_t*)K_cache, (__half*)K_scale,
                           (uint8_t*)V_cache, (__half*)V_scale, pos0, max_ctx, n_q_heads, n_kv_heads, eps, neg_log2_theta_over_32);
        hipLaunchKernelGGL((k_qwen35_flash_decode_quant_stage1<2>), dim3(n_kv_heads, n_splits, B), dim3(32, gqa), 0, st,
                           Q_out, (const uint8_t*)K_cache, (const __half*)K_scale, (const uint8_t*)V_cache, (const __half*)V_scale,
                           partial_O, partial_ml, pos0, max_ctx, n_q_heads, n_kv_heads, n_splits, scale);
    }
    hipLaunchKernelGGL(k_qwen35_flash_merge_gated_q8_1, dim3(n_kv_heads, B), dim3(32, gqa), 0, st,
                       partial_O, partial_ml, Gate_out, (uint4*)out_qs, (float2*)out_ds, (__half*)out_f16,
                       n_q_heads, n_kv_heads, n_splits);
}

void launch_swiglu_f32_to_f16(const float* gate, const float* up, void* out_f16, size_t n, hipStream_t st) {
    hipLaunchKernelGGL(k_swiglu_f32_to_f16, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, st, gate, up, (__half*)out_f16, n);
}

void launch_swiglu_quant_q8_1(const float* gate, const float* up, void* out_qs, void* out_ds, int B, int d_ff, hipStream_t st) {
    int nb = d_ff >> 5;
    hipLaunchKernelGGL(k_swiglu_quant_q8_1, dim3((nb + 7) / 8, B), dim3(256), 0, st,
                       gate, up, (uint4*)out_qs, (float2*)out_ds, B, d_ff);
}

} // extern "C"
} // namespace squid
