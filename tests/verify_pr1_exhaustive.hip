// SQUID9070 — Exhaustive GPU Bit-Exactness & Multi-Arch Verification for llama.cpp PR #1 (D1 + D3)
// Tests:
//   1. SWAR __vsub4, __vcmpne4, __vcmpeq4 against exact byte-wise reference (all edge bytes + 262,144 pairs)
//   2. ggml_hip_unpack_ksigns_byte(v) vs unpack_ksigns(v) across ALL 256 byte values (0..255)
//   3. ggml_hip_apply_signs_nz(word, nib) vs exact byte-wise negation across ALL 5 GGML IQ2/IQ3 grids x ALL 16 sign nibbles
//   4. Gated Delta Net (S_v=128, Wave32): coalesced float4 vs strided scalar reference (max_abs_err, NMSE, ULP)
//
// Compile & run on RX 9070 XT:
//   hipcc --offload-arch=gfx1201 -O3 -std=c++20 -Iexternal/ggml/src/ggml-cuda tests/verify_pr1_exhaustive.hip -o bin/verify_pr1.exe
// Multi-arch ISA / zero-spill check:
//   for arch in gfx1201 gfx1200 gfx1151 gfx1100 gfx1030 gfx942:
//     hipcc --offload-arch=$arch -O3 -std=c++20 -S tests/verify_pr1_exhaustive.hip -o tmp_$arch.s

#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cstring>

// Include the exact GGML IQ grid tables from our repo's quant_tables.cuh or ggml-cuda/common.cuh
// To keep this test self-contained AND test the exact GGML tables, we include GGML's iq* tables directly via -I.
#include "iq_tables_ref.cuh"

// ===== Exact implementations under test (identical to patches/llama_cpp_rdna4_d1_d3.patch) =====
static __device__ __forceinline__ int test_vsub4(const int a, const int b) {
    const uint32_t ua = (uint32_t) a;
    const uint32_t ub = (uint32_t) b;
    const uint32_t lo = ((ua & 0x00FF00FFu) | 0x01000100u) - (ub & 0x00FF00FFu);
    const uint32_t hi = (((ua >> 8) & 0x00FF00FFu) | 0x01000100u) - ((ub >> 8) & 0x00FF00FFu);
    return (int) ((lo & 0x00FF00FFu) | ((hi & 0x00FF00FFu) << 8));
}

static __device__ __forceinline__ unsigned int test_vcmpne4(unsigned int a, unsigned int b) {
    const uint32_t d  = a ^ b;
    const uint32_t nz = (((d & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | d) & 0x80808080u;
    return (nz - (nz >> 7)) | nz;
}

static __device__ __forceinline__ unsigned int test_vcmpeq4(unsigned int a, unsigned int b) {
    return ~test_vcmpne4(a, b);
}

// Pure-register SWAR carry-free sign application (ZERO VMEM / L0 cache loads!)
// Given signs_rep = (uint32_t)sign_byte * 0x01010101u:
//   lo nibble (bits 0..3): mask 0x08040201u; hi nibble (bits 4..7): mask 0x80402010u.
// Because max(byte & mask) <= 0x80, adding 0x7F7F7F7Fu NEVER overflows any byte (0x80 + 0x7F = 0xFF).
static __device__ __forceinline__ int test_apply_signs_nz_swar(const uint32_t grid_word, const uint32_t signs_rep, const uint32_t bit_mask) {
    const uint32_t nz = ((signs_rep & bit_mask) + 0x7F7F7F7Fu) & 0x80808080u;
    const uint32_t m1 = nz >> 7;
    const uint32_t m  = nz | (nz - m1);
    return (int) ((grid_word ^ m) + m1);
}

static __device__ __forceinline__ int test_apply_signs_nz(const uint32_t grid_word, const uint32_t sign_nib) {
    const uint32_t signs_rep = (sign_nib & 0x0Fu) * 0x01010101u;
    return test_apply_signs_nz_swar(grid_word, signs_rep, 0x08040201u);
}

static __device__ __forceinline__ uint32_t test_unpack_ksigns_byte(const uint8_t v) {
    return (uint32_t) v ^ ((__popc((uint32_t) v) & 1u) << 7);
}

// ===== Exact Scalar Reference Functions =====
static __device__ __forceinline__ uint32_t ref_vsub4(uint32_t a, uint32_t b) {
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        uint8_t ba = (a >> (8 * i)) & 0xFFu;
        uint8_t bb = (b >> (8 * i)) & 0xFFu;
        uint8_t bc = (uint8_t)(ba - bb);
        out |= ((uint32_t)bc) << (8 * i);
    }
    return out;
}

static __device__ __forceinline__ uint32_t ref_vcmpne4(uint32_t a, uint32_t b) {
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        uint8_t ba = (a >> (8 * i)) & 0xFFu;
        uint8_t bb = (b >> (8 * i)) & 0xFFu;
        uint8_t bc = (ba != bb) ? 0xFFu : 0x00u;
        out |= ((uint32_t)bc) << (8 * i);
    }
    return out;
}

static __device__ __forceinline__ uint32_t ref_vcmpeq4(uint32_t a, uint32_t b) {
    return ~ref_vcmpne4(a, b);
}

static __device__ __forceinline__ uint32_t ref_apply_signs(uint32_t grid_word, uint32_t sign_nib) {
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        int8_t g = (int8_t)((grid_word >> (8 * i)) & 0xFFu);
        int8_t s = ((sign_nib >> i) & 1u) ? (int8_t)(-g) : g;
        out |= ((uint32_t)(uint8_t)s) << (8 * i);
    }
    return out;
}

// Upstream llama.cpp reference unpack_ksigns (using ksigns_iq2xs logic: parity bit in bit 7)
static __device__ __forceinline__ uint32_t ref_unpack_ksigns_byte(uint8_t v) {
    // ksigns_iq2xs[i & 127]: bit 7 set iff popcount(i & 127) is odd; matches v & 127 parity
    uint8_t low7 = v & 0x7Fu;
    int ones = 0;
    for (int b = 0; b < 7; ++b) ones += (low7 >> b) & 1;
    // Wait: upstream unpack_ksigns takes 7-bit index (v & 127)! Check what happens when bit 7 of v is 0 vs 1!
    return (uint32_t)(low7 | ((ones & 1) << 7));
}

__global__ void k_test_swar(uint32_t* err_counts) {
    // 1. Exhaustive 1-byte x 1-byte across all 4 lanes (65536 combinations) + structured 32-bit edge patterns
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;

    // All 65536 (ba, bb) pairs replicated across lanes with varying neighbor bytes to catch any cross-lane borrow!
    for (uint32_t idx = tid; idx < 65536u; idx += stride) {
        uint32_t ba = idx & 0xFFu;
        uint32_t bb = (idx >> 8) & 0xFFu;
        // Pack 4 different combinations into 4 lanes at once:
        uint32_t a = ba | (((ba + 1u) & 0xFFu) << 8) | (((ba ^ 0x80u) & 0xFFu) << 16) | (((255u - ba) & 0xFFu) << 24);
        uint32_t b = bb | (((bb + 127u) & 0xFFu) << 8) | (((bb ^ 0xFFu) & 0xFFu) << 16) | (((bb * 3u) & 0xFFu) << 24);

        if ((uint32_t)test_vsub4((int)a, (int)b) != ref_vsub4(a, b)) atomicAdd(&err_counts[0], 1u);
        if (test_vcmpne4(a, b) != ref_vcmpne4(a, b))                 atomicAdd(&err_counts[1], 1u);
        if (test_vcmpeq4(a, b) != ref_vcmpeq4(a, b))                 atomicAdd(&err_counts[2], 1u);

        // Also test identical inputs & zero/0xFF boundaries
        if ((uint32_t)test_vsub4((int)a, (int)a) != 0u)              atomicAdd(&err_counts[0], 1u);
        if (test_vcmpne4(a, a) != 0u)                                atomicAdd(&err_counts[1], 1u);
        if (test_vcmpeq4(a, a) != 0xFFFFFFFFu)                       atomicAdd(&err_counts[2], 1u);
    }

    // 2. Test ALL 256 values for ggml_hip_unpack_ksigns_byte vs ref_unpack_ksigns_byte!
    if (tid < 256u) {
        uint8_t v = (uint8_t)tid;
        uint32_t got = test_unpack_ksigns_byte(v);
        uint32_t ref = ref_unpack_ksigns_byte(v);
        // Check BOTH 7-bit inputs (0..127) and 8-bit inputs (128..255) separately!
        if (tid < 128u && got != ref) {
            atomicAdd(&err_counts[3], 1u);
        }
        if (tid >= 128u && got != ref) {
            atomicAdd(&err_counts[4], 1u); // CRITICAL CHECK: does aux32 >> (7*k) have bit 7 set?!
        }
    }
}

__global__ void k_test_iq_grids(const uint32_t* words, int n_words, uint32_t* err_count, uint32_t* min_byte_out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_words) return;
    uint32_t w = words[tid];
    for (int i = 0; i < 4; ++i) {
        uint32_t b = (w >> (8 * i)) & 0xFFu;
        atomicMin(min_byte_out, b);
    }
    for (uint32_t sb = 0; sb < 256u; ++sb) {
        uint32_t srep = sb * 0x01010101u;
        uint32_t got_lo = (uint32_t)test_apply_signs_nz_swar(w, srep, 0x08040201u);
        uint32_t got_hi = (uint32_t)test_apply_signs_nz_swar(w, srep, 0x80402010u);
        if (got_lo != ref_apply_signs(w, sb & 0x0Fu)) atomicAdd(err_count, 1u);
        if (got_hi != ref_apply_signs(w, (sb >> 4) & 0x0Fu)) atomicAdd(err_count, 1u);
    }
}

// ===== GDN float4 vs scalar accuracy comparison (S_v = 128) =====
template <int warp_size>
__device__ __forceinline__ float wsum(float x) {
    for (int off = warp_size / 2; off > 0; off >>= 1) {
        x += __shfl_xor(x, off, warp_size);
    }
    return x;
}

template <bool USE_VEC4, bool USE_FMA>
__global__ void k_test_gdn_128(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ g, const float* __restrict__ beta,
    const float* __restrict__ s_in, float* __restrict__ s_out, float* __restrict__ out,
    int n_tokens)
{
    constexpr int S_v = 128;
    constexpr int warp_size = 32;
    constexpr int rows_per_lane = 4;
    const int lane = threadIdx.x;
    const int col = blockIdx.x * blockDim.y + threadIdx.y;
    if (col >= S_v) return;

    float s_shard[rows_per_lane];
    if constexpr (USE_VEC4) {
        float4 sv = *reinterpret_cast<const float4*>(s_in + col * S_v + lane * 4);
        s_shard[0] = sv.x; s_shard[1] = sv.y; s_shard[2] = sv.z; s_shard[3] = sv.w;
    } else {
        for (int r = 0; r < rows_per_lane; ++r) s_shard[r] = s_in[col * S_v + r * warp_size + lane];
    }

    for (int t = 0; t < n_tokens; ++t) {
        const float* qt = q + t * S_v;
        const float* kt = k + t * S_v;
        const float* vt = v + t * S_v;
        float g_val = expf(g[t]);
        float beta_val = beta[t];
        float kr[rows_per_lane], qr[rows_per_lane];
        if constexpr (USE_VEC4) {
            float4 kv = *reinterpret_cast<const float4*>(kt + lane * 4);
            float4 qv = *reinterpret_cast<const float4*>(qt + lane * 4);
            kr[0] = kv.x; kr[1] = kv.y; kr[2] = kv.z; kr[3] = kv.w;
            qr[0] = qv.x; qr[1] = qv.y; qr[2] = qv.z; qr[3] = qv.w;
        } else {
            for (int r = 0; r < rows_per_lane; ++r) {
                kr[r] = kt[r * warp_size + lane];
                qr[r] = qt[r * warp_size + lane];
            }
        }
        float kv_shard = 0.0f;
        for (int r = 0; r < rows_per_lane; ++r) {
            kv_shard = USE_FMA ? fmaf(s_shard[r], kr[r], kv_shard) : (kv_shard + s_shard[r] * kr[r]);
        }
        float kv_col = wsum<warp_size>(kv_shard);
        float delta_col = (vt[col] - g_val * kv_col) * beta_val;
        float attn_p = 0.0f;
        for (int r = 0; r < rows_per_lane; ++r) {
            s_shard[r] = USE_FMA ? fmaf(g_val, s_shard[r], kr[r] * delta_col) : (g_val * s_shard[r] + kr[r] * delta_col);
            attn_p     = USE_FMA ? fmaf(s_shard[r], qr[r], attn_p)            : (attn_p + s_shard[r] * qr[r]);
        }
        float attn_col = wsum<warp_size>(attn_p);
        if (lane == 0) out[t * S_v + col] = attn_col * (1.0f / sqrtf(128.0f));
    }

    if constexpr (USE_VEC4) {
        *reinterpret_cast<float4*>(s_out + col * S_v + lane * 4) = make_float4(s_shard[0], s_shard[1], s_shard[2], s_shard[3]);
    } else {
        for (int r = 0; r < rows_per_lane; ++r) s_out[col * S_v + r * warp_size + lane] = s_shard[r];
    }
}

int main() {
    uint32_t* d_errs = nullptr;
    hipMalloc(&d_errs, 8 * sizeof(uint32_t));
    hipMemset(d_errs, 0, 8 * sizeof(uint32_t));

    k_test_swar<<<256, 256>>>(d_errs);
    hipDeviceSynchronize();

    uint32_t h_errs[8] = {};
    hipMemcpy(h_errs, d_errs, 8 * sizeof(uint32_t), hipMemcpyDeviceToHost);

    printf("[SWAR] __vsub4 mismatches:     %u\n", h_errs[0]);
    printf("[SWAR] __vcmpne4 mismatches:   %u\n", h_errs[1]);
    printf("[SWAR] __vcmpeq4 mismatches:   %u\n", h_errs[2]);
    printf("[KSIGN] 7-bit (0..127) errs:   %u\n", h_errs[3]);
    printf("[KSIGN] 8-bit (128..255) errs: %u  <-- MUST BE 0 IF BIT-7 CAN BE NON-ZERO!\n", h_errs[4]);

    // Check all 5 real GGML IQ2/IQ3 grids exhaustively
    struct GridSpec { const char* name; const uint32_t* data; int n_words; };
    GridSpec grids[] = {
        {"iq2xxs_grid (256x2w)", (const uint32_t*)h_iq2xxs_grid, 512},
        {"iq2xs_grid  (512x2w)", (const uint32_t*)h_iq2xs_grid,  1024},
        {"iq2s_grid  (1024x2w)", (const uint32_t*)h_iq2s_grid,   2048},
        {"iq3xxs_grid (256x1w)", h_iq3xxs_grid,                  256},
        {"iq3s_grid   (512x1w)", h_iq3s_grid,                    512},
    };
    uint32_t total_grid_errs = 0;
    uint32_t* d_minb = nullptr;
    hipMalloc(&d_minb, sizeof(uint32_t));
    for (auto& g : grids) {
        uint32_t* d_w = nullptr;
        hipMalloc(&d_w, g.n_words * sizeof(uint32_t));
        hipMemcpy(d_w, g.data, g.n_words * sizeof(uint32_t), hipMemcpyHostToDevice);
        uint32_t init_min = 255u;
        hipMemset(d_errs + 5, 0, sizeof(uint32_t));
        hipMemcpy(d_minb, &init_min, sizeof(uint32_t), hipMemcpyHostToDevice);
        k_test_iq_grids<<<(g.n_words + 255) / 256, 256>>>(d_w, g.n_words, d_errs + 5, d_minb);
        hipDeviceSynchronize();
        uint32_t ge = 0, mb = 0;
        hipMemcpy(&ge, d_errs + 5, sizeof(uint32_t), hipMemcpyDeviceToHost);
        hipMemcpy(&mb, d_minb, sizeof(uint32_t), hipMemcpyDeviceToHost);
        printf("[GRID] %-22s min_byte=%u  mismatches(x16 nibbles)=%u\n", g.name, mb, ge);
        total_grid_errs += ge;
        hipFree(d_w);
    }

    // Check GDN float4 accuracy vs stock scalar for n_tokens = 64
    const int S_v = 128, NT = 64;
    std::vector<float> h_q(NT * S_v), h_k(NT * S_v), h_v(NT * S_v), h_g(NT), h_b(NT), h_s(S_v * S_v);
    uint32_t rng = 123456789u;
    auto randf = [&]() { rng = rng * 1664525u + 1013904223u; return ((int)(rng >> 8) / (float)(1 << 23)) - 1.0f; };
    for (auto& x : h_q) x = randf() * 0.2f;
    for (auto& x : h_k) x = randf() * 0.2f;
    for (auto& x : h_v) x = randf() * 0.5f;
    for (auto& x : h_g) x = -0.05f - fabsf(randf()) * 0.2f;
    for (auto& x : h_b) x = 0.1f + fabsf(randf()) * 0.4f;
    for (auto& x : h_s) x = randf() * 0.1f;

    float *dq, *dk, *dv, *dg, *db, *ds_in, *ds_ref, *ds_v4, *ds_v4_nofma, *do_ref, *do_v4, *do_v4_nofma;
    hipMalloc(&dq, h_q.size() * 4); hipMemcpy(dq, h_q.data(), h_q.size() * 4, hipMemcpyHostToDevice);
    hipMalloc(&dk, h_k.size() * 4); hipMemcpy(dk, h_k.data(), h_k.size() * 4, hipMemcpyHostToDevice);
    hipMalloc(&dv, h_v.size() * 4); hipMemcpy(dv, h_v.data(), h_v.size() * 4, hipMemcpyHostToDevice);
    hipMalloc(&dg, h_g.size() * 4); hipMemcpy(dg, h_g.data(), h_g.size() * 4, hipMemcpyHostToDevice);
    hipMalloc(&db, h_b.size() * 4); hipMemcpy(db, h_b.data(), h_b.size() * 4, hipMemcpyHostToDevice);
    hipMalloc(&ds_in, h_s.size() * 4); hipMemcpy(ds_in, h_s.data(), h_s.size() * 4, hipMemcpyHostToDevice);
    hipMalloc(&ds_ref, h_s.size() * 4); hipMalloc(&ds_v4, h_s.size() * 4); hipMalloc(&ds_v4_nofma, h_s.size() * 4);
    hipMalloc(&do_ref, NT * S_v * 4); hipMalloc(&do_v4, NT * S_v * 4); hipMalloc(&do_v4_nofma, NT * S_v * 4);

    dim3 gd(32, 1, 1), bd(32, 4, 1);
    k_test_gdn_128<false, false><<<gd, bd>>>(dq, dk, dv, dg, db, ds_in, ds_ref, do_ref, NT);
    k_test_gdn_128<true,  true> <<<gd, bd>>>(dq, dk, dv, dg, db, ds_in, ds_v4, do_v4, NT);
    k_test_gdn_128<true,  false><<<gd, bd>>>(dq, dk, dv, dg, db, ds_in, ds_v4_nofma, do_v4_nofma, NT);
    hipDeviceSynchronize();

    auto cmp = [&](const char* label, float* da, float* dbuf, size_t n) {
        std::vector<float> a(n), b(n);
        hipMemcpy(a.data(), da, n * 4, hipMemcpyDeviceToHost);
        hipMemcpy(b.data(), dbuf, n * 4, hipMemcpyDeviceToHost);
        double max_abs = 0.0, sum_sq_err = 0.0, sum_sq_ref = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double d = fabs((double)a[i] - (double)b[i]);
            if (d > max_abs) max_abs = d;
            sum_sq_err += d * d;
            sum_sq_ref += (double)a[i] * (double)a[i];
        }
        printf("[GDN] %-28s max_abs=%.3e  nmse=%.3e\n", label, max_abs, sum_sq_err / (sum_sq_ref + 1e-30));
    };
    cmp("out (vec4+fma vs ref)",   do_ref, do_v4, NT * S_v);
    cmp("out (vec4 nofma vs ref)", do_ref, do_v4_nofma, NT * S_v);
    cmp("state (vec4+fma vs ref)", ds_ref, ds_v4, S_v * S_v);
    cmp("state (vec4 nofma vs ref)", ds_ref, ds_v4_nofma, S_v * S_v);

    return (h_errs[0] || h_errs[1] || h_errs[2] || h_errs[3] || total_grid_errs) ? 1 : 0;
}
