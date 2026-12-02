// SQUID9070 — Phase A Part 2: True PCIe BW, Sustained rocBLAS/hipBLASLt GEMM,
// Occupancy/VGPR Sweep, Realistic HIP Graph vs Eager, and IQ3_S GEMV Kernel Shootout on gfx1201
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <rocblas/rocblas.h>
#define NOMINMAX
#include <windows.h>
#include <dxgi1_4.h>

#include <algorithm>
#include <chrono>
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

#define ROCBLAS_CHECK(call) do { \
    rocblas_status st = (call); \
    if (st != rocblas_status_success) { \
        fprintf(stderr, "rocBLAS error %d at %s:%d\n", (int)st, __FILE__, __LINE__); \
        exit(1); \
    } \
} while(0)

// 1. Occupancy / VGPR register pressure sweep on GDDR6 read bandwidth
template <int REG_ARR>
__global__ void k_vgpr_bw(const float4* __restrict__ src, float* __restrict__ sink, size_t n_vec) {
    float live[REG_ARR];
    #pragma unroll
    for (int r = 0; r < REG_ARR; ++r) live[r] = (float)(threadIdx.x + r) * 0.001f;
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float4 acc = make_float4(0, 0, 0, 0);
    for (size_t i = tid; i < n_vec; i += stride) {
        float4 v = src[i];
        int k = (int)(i & (REG_ARR - 1));
        live[k] = live[k] * 0.9999f + v.x + v.y + v.z + v.w;
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    float s = acc.x + acc.y + acc.z + acc.w;
    #pragma unroll
    for (int r = 0; r < REG_ARR; ++r) s += live[r];
    if (tid == 0) sink[0] = s;
    else if (s == -999999.0f) sink[tid & 1023] = s;
}

// 2. Realistic small-kernel chain (RMSNorm-like 5120-element kernel) for HIP Graph vs Eager
__global__ void k_rmsnorm_5120(const float* __restrict__ in, const float* __restrict__ w, float* __restrict__ out) {
    __shared__ float ssum[8];
    int tid = threadIdx.x; // 256 threads
    float sq = 0.0f;
    for (int i = tid; i < 5120; i += 256) {
        float v = in[i];
        sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor(sq, off, 32);
    if ((tid & 31) == 0) ssum[tid >> 5] = sq;
    __syncthreads();
    if (tid < 32) {
        float t = (tid < 8) ? ssum[tid] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) t += __shfl_xor(t, off, 32);
        if (tid == 0) ssum[0] = rsqrtf(t / 5120.0f + 1e-6f);
    }
    __syncthreads();
    float scale = ssum[0];
    for (int i = tid; i < 5120; i += 256) {
        out[i] = in[i] * scale * w[i];
    }
}

// 3. IQ3_S GEMV shootout (N=17408, K=5120 -> 38.3 MB; also test N=65536, K=5120 -> 144.2 MB GDDR6)
// Exact GGML block_iq3_s layout (110 bytes per 256 weights):
//   half d (2B), uint8_t qs[64], uint8_t qh[8], uint8_t signs[32], uint8_t scales[4]
#pragma pack(push, 1)
struct block_iq3_s_t {
    uint16_t d;
    uint8_t  qs[64];
    uint8_t  qh[8];
    uint8_t  signs[32];
    uint8_t  scales[4];
};
#pragma pack(pop)
static_assert(sizeof(block_iq3_s_t) == 110, "block_iq3_s must be 110 bytes");

struct block_q8_1_t {
    __half2 ds;
    int8_t  qs[32];
};

__constant__ uint32_t c_iq3s_grid[512];

static __device__ __forceinline__ int get_int_b2(const void* x, int i32) {
    const uint16_t* x16 = (const uint16_t*)x;
    return (int)x16[2 * i32] | ((int)x16[2 * i32 + 1] << 16);
}

static __device__ __forceinline__ uint32_t apply_4signs_branchless(uint32_t grid_u32, uint32_t sign4) {
    // sign4 has 4 bits (bits 0..3): if bit b is 1, negate byte b (unsigned grid entries are small positive odd ints 1,3,5,7,9,11,13,15)
    // Expand 4 sign bits into 4 byte masks 0x00 or 0xFF:
    uint32_t b0 = (sign4 & 1u) ? 0x000000FFu : 0u;
    uint32_t b1 = (sign4 & 2u) ? 0x0000FF00u : 0u;
    uint32_t b2 = (sign4 & 4u) ? 0x00FF0000u : 0u;
    uint32_t b3 = (sign4 & 8u) ? 0xFF000000u : 0u;
    uint32_t mask = b0 | b1 | b2 | b3;
    // Two's complement per byte: (val ^ mask) - mask (safe because grid bytes are 1..15, no borrow across byte boundaries when subtracting 0xFF = +1!)
    // Actually: for unsigned byte v in 1..15:
    //   if mask_byte == 0x00: (v ^ 0) + 0 = v
    //   if mask_byte == 0xFF: (v ^ 0xFF) + 1 = -v (two's complement, no carry since v >= 1 -> ~v <= 0xFE -> ~v + 1 <= 0xFF!)
    uint32_t add1 = (mask & 0x01010101u);
    return (grid_u32 ^ mask) + add1;
}

// Variant A: llama.cpp-style IQ3_S (110B packed, __constant__ grid, 1 wave32 per row, 4 waves/block)
__global__ void k_iq3s_gemv_packed_const(
    const block_iq3_s_t* __restrict__ W,
    const block_q8_1_t* __restrict__ X,
    float* __restrict__ Y,
    int N, int K
) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    int nb = K >> 8; // K / 256
    const block_iq3_s_t* wrow = W + (size_t)row * nb;

    // 4 lanes per 256-weight superblock -> each lane handles 2 sub-blocks of 32 weights (64 weights = 16 bytes qs, 2 bytes qh, 8 bytes signs, 1 byte scale)
    // Wait: 8 sub-blocks of 32 per superblock -> map lane%8 -> sub-block s (0..7), lane/8 -> superblock stride 4!
    int sb = lane & 7;      // 0..7 (each is 32 weights = 1 block_q8_1)
    int b0 = lane >> 3;     // 0..3
    float acc = 0.0f;
    for (int b = b0; b < nb; b += 4) {
        const block_iq3_s_t* bq = wrow + b;
        // 8 bytes of qs for sub-block sb: qs[sb*8 .. sb*8+7]
        int q0 = get_int_b2(bq->qs, sb * 2 + 0);
        int q1 = get_int_b2(bq->qs, sb * 2 + 1);
        uint32_t qh = bq->qh[sb];
        int signs32 = get_int_b2(bq->signs, sb);
        const int32_t* xqs = (const int32_t*)X[b * 8 + sb].qs;

        int sumi = 0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint32_t idx0 = ((q0 >> (l * 8)) & 0xFFu) | (((qh >> l) & 1u) << 8);
            uint32_t idx1 = ((q1 >> (l * 8)) & 0xFFu) | (((qh >> (l + 4)) & 1u) << 8);
            uint32_t g0 = apply_4signs_branchless(c_iq3s_grid[idx0], (signs32 >> (l * 4)) & 0xFu);
            uint32_t g1 = apply_4signs_branchless(c_iq3s_grid[idx1], (signs32 >> ((l + 4) * 4)) & 0xFu);
            sumi = __builtin_amdgcn_sudot4(true, (int)g0, true, xqs[l], sumi, false);
            sumi = __builtin_amdgcn_sudot4(true, (int)g1, true, xqs[l + 4], sumi, false);
        }
        int sc = 1 + 2 * ((bq->scales[sb >> 1] >> ((sb & 1) * 4)) & 0xF);
        float d = __half2float(*reinterpret_cast<const __half*>(&bq->d)) * __low2float(X[b * 8 + sb].ds);
        acc += d * (float)(sumi * sc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) Y[row] = acc;
}

// Variant B: Packed 110B + LDS-cached iq3s_grid[512] (2 KiB LDS!)
__global__ void k_iq3s_gemv_packed_lds(
    const block_iq3_s_t* __restrict__ W,
    const block_q8_1_t* __restrict__ X,
    float* __restrict__ Y,
    int N, int K
) {
    __shared__ uint32_t s_grid[512];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        s_grid[i] = c_iq3s_grid[i];
    }
    __syncthreads();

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
        uint32_t qh = bq->qh[sb];
        int signs32 = get_int_b2(bq->signs, sb);
        const int32_t* xqs = (const int32_t*)X[b * 8 + sb].qs;

        int sumi = 0;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint32_t idx0 = ((q0 >> (l * 8)) & 0xFFu) | (((qh >> l) & 1u) << 8);
            uint32_t idx1 = ((q1 >> (l * 8)) & 0xFFu) | (((qh >> (l + 4)) & 1u) << 8);
            uint32_t g0 = apply_4signs_branchless(s_grid[idx0], (signs32 >> (l * 4)) & 0xFu);
            uint32_t g1 = apply_4signs_branchless(s_grid[idx1], (signs32 >> ((l + 4) * 4)) & 0xFu);
            sumi = __builtin_amdgcn_sudot4(true, (int)g0, true, xqs[l], sumi, false);
            sumi = __builtin_amdgcn_sudot4(true, (int)g1, true, xqs[l + 4], sumi, false);
        }
        int sc = 1 + 2 * ((bq->scales[sb >> 1] >> ((sb & 1) * 4)) & 0xF);
        float d = __half2float(*reinterpret_cast<const __half*>(&bq->d)) * __low2float(X[b * 8 + sb].ds);
        acc += d * (float)(sumi * sc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) Y[row] = acc;
}

// Variant C: Aligned Repacked SoA IQ3_S (zero unaligned loads! 64-bit/128-bit coalesced!) + LDS grid + fast sign expand
// Layout per row (nb superblocks):
//   qs_u64:   [N, nb * 8]  uint64_t (8 bytes per sub-block -> coalesced 8x8=64B per 8 lanes!)
//   sign_u32: [N, nb * 8]  uint32_t (4 bytes per sub-block -> coalesced 32B per 8 lanes!)
//   meta_u32: [N, nb * 4]  uint32_t: packed {qh[0..7], scales[0..3], d(fp16), pad(16b)} = 16 bytes/superblock (uint4!)
// Total size per superblock: 64 + 32 + 16 = 112 bytes (+1.8% vs 110B, 100% 16-byte aligned!)
__global__ void k_iq3s_gemv_repacked_lds(
    const uint64_t* __restrict__ W_qs,
    const uint32_t* __restrict__ W_signs,
    const uint4*    __restrict__ W_meta,
    const block_q8_1_t* __restrict__ X,
    float* __restrict__ Y,
    int N, int K
) {
    __shared__ uint32_t s_grid[512];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) {
        s_grid[i] = c_iq3s_grid[i];
    }
    __syncthreads();

    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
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
        // meta.x = qh[0..3], meta.y = qh[4..7], meta.z = scales[0..3], meta.w low16 = d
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
            uint32_t g0 = apply_4signs_branchless(s_grid[idx0], (signs32 >> (l * 4)) & 0xFu);
            uint32_t g1 = apply_4signs_branchless(s_grid[idx1], (signs32 >> ((l + 4) * 4)) & 0xFu);
            sumi = __builtin_amdgcn_sudot4(true, (int)g0, true, xqs[l], sumi, false);
            sumi = __builtin_amdgcn_sudot4(true, (int)g1, true, xqs[l + 4], sumi, false);
        }
        float d = __half2float(*reinterpret_cast<const __half*>(&d16)) * __low2float(X[b * 8 + sb].ds);
        acc += d * (float)(sumi * sc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) Y[row] = acc;
}

static float time_hip(std::function<void()> fn, int warmup = 5, int reps = 20) {
    for (int i = 0; i < warmup; ++i) fn();
    HIP_CHECK(hipDeviceSynchronize());
    hipEvent_t s, e;
    HIP_CHECK(hipEventCreate(&s));
    HIP_CHECK(hipEventCreate(&e));
    std::vector<float> times;
    times.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        HIP_CHECK(hipEventRecord(s));
        fn();
        HIP_CHECK(hipEventRecord(e));
        HIP_CHECK(hipEventSynchronize(e));
        float ms = 0;
        HIP_CHECK(hipEventElapsedTime(&ms, s, e));
        times.push_back(ms);
    }
    HIP_CHECK(hipEventDestroy(s));
    HIP_CHECK(hipEventDestroy(e));
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

static double time_host_ms(std::function<void()> fn, int warmup = 3, int reps = 10) {
    for (int i = 0; i < warmup; ++i) { fn(); HIP_CHECK(hipDeviceSynchronize()); }
    std::vector<double> times;
    for (int i = 0; i < reps; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        fn();
        HIP_CHECK(hipDeviceSynchronize());
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

static void print_dxgi_vram(std::ostringstream& js) {
    IDXGIFactory4* fac = nullptr;
    if (SUCCEEDED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), (void**)&fac))) {
        IDXGIAdapter1* adp = nullptr;
        for (UINT i = 0; fac->EnumAdapters1(i, &adp) != DXGI_ERROR_NOT_FOUND; ++i) {
            DXGI_ADAPTER_DESC1 desc{};
            adp->GetDesc1(&desc);
            if (desc.VendorId == 0x1002) { // AMD
                IDXGIAdapter3* adp3 = nullptr;
                if (SUCCEEDED(adp->QueryInterface(__uuidof(IDXGIAdapter3), (void**)&adp3))) {
                    DXGI_QUERY_VIDEO_MEMORY_INFO local{}, nonlocal{};
                    adp3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local);
                    adp3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &nonlocal);
                    printf("DXGI AMD Adapter: %ls\n", desc.Description);
                    printf("  Dedicated VRAM: Budget=%.3f GiB  CurrentUsage=%.3f GiB  Total=%.3f GiB\n",
                           local.Budget / (double)(1ULL<<30), local.CurrentUsage / (double)(1ULL<<30),
                           desc.DedicatedVideoMemory / (double)(1ULL<<30));
                    printf("  Shared SysRAM:  Budget=%.3f GiB  CurrentUsage=%.3f GiB  Total=%.3f GiB\n\n",
                           nonlocal.Budget / (double)(1ULL<<30), nonlocal.CurrentUsage / (double)(1ULL<<30),
                           desc.SharedSystemMemory / (double)(1ULL<<30));
                    js << "  \"dxgi_dedicated_total_gib\": " << (desc.DedicatedVideoMemory / (double)(1ULL<<30)) << ",\n";
                    js << "  \"dxgi_dedicated_budget_gib\": " << (local.Budget / (double)(1ULL<<30)) << ",\n";
                    js << "  \"dxgi_dedicated_usage_gib\": " << (local.CurrentUsage / (double)(1ULL<<30)) << ",\n";
                    js << "  \"dxgi_shared_usage_gib\": " << (nonlocal.CurrentUsage / (double)(1ULL<<30)) << ",\n";
                    adp3->Release();
                }
            }
            adp->Release();
        }
        fac->Release();
    }
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    HIP_CHECK(hipSetDevice(0));
    std::ostringstream js;
    js << "{\n" << std::fixed << std::setprecision(3);

    printf("=== SQUID9070 Phase A Part 2: Supplemental gfx1201 Characterization ===\n\n");
    print_dxgi_vram(js);

    const size_t BIG = 1ULL << 30;
    float4* d_a = nullptr;
    float4* d_b = nullptr;
    float* d_sink = nullptr;
    HIP_CHECK(hipMalloc(&d_a, BIG));
    HIP_CHECK(hipMalloc(&d_b, BIG));
    HIP_CHECK(hipMalloc(&d_sink, 65536 * sizeof(float)));
    HIP_CHECK(hipMemset(d_a, 1, BIG));
    HIP_CHECK(hipMemset(d_b, 2, BIG));

    // 1. True Host-Timed PCIe H2D / D2H BW (256 MiB)
    printf("--- 1. True PCIe H2D / D2H Bandwidth (Host Wall Clock + Sync, 256 MiB) ---\n");
    const size_t PCIE_SZ = 256ULL << 20;
    void* h_pin = nullptr;
    HIP_CHECK(hipHostMalloc(&h_pin, PCIE_SZ));
    memset(h_pin, 0x5A, PCIE_SZ);
    std::vector<uint8_t> h_pag(PCIE_SZ, 0xA5);

    double ms_h2d_pin = time_host_ms([&]() { HIP_CHECK(hipMemcpyAsync(d_a, h_pin, PCIE_SZ, hipMemcpyHostToDevice, 0)); });
    double ms_d2h_pin = time_host_ms([&]() { HIP_CHECK(hipMemcpyAsync(h_pin, d_a, PCIE_SZ, hipMemcpyDeviceToHost, 0)); });
    double ms_h2d_pag = time_host_ms([&]() { HIP_CHECK(hipMemcpy(d_a, h_pag.data(), PCIE_SZ, hipMemcpyHostToDevice)); });
    double ms_d2h_pag = time_host_ms([&]() { HIP_CHECK(hipMemcpy(h_pag.data(), d_a, PCIE_SZ, hipMemcpyDeviceToHost)); });
    double h2d_pin = (PCIE_SZ / 1e9) / (ms_h2d_pin / 1e3);
    double d2h_pin = (PCIE_SZ / 1e9) / (ms_d2h_pin / 1e3);
    double h2d_pag = (PCIE_SZ / 1e9) / (ms_h2d_pag / 1e3);
    double d2h_pag = (PCIE_SZ / 1e9) / (ms_d2h_pag / 1e3);
    printf("  H2D Pinned:   %6.2f GB/s (%.2f ms)   D2H Pinned:   %6.2f GB/s (%.2f ms)\n", h2d_pin, ms_h2d_pin, d2h_pin, ms_d2h_pin);
    printf("  H2D Pageable: %6.2f GB/s (%.2f ms)   D2H Pageable: %6.2f GB/s (%.2f ms)\n\n", h2d_pag, ms_h2d_pag, d2h_pag, ms_d2h_pag);
    HIP_CHECK(hipHostFree(h_pin));
    js << "  \"pcie_h2d_pinned_gbs\": " << h2d_pin << ", \"pcie_d2h_pinned_gbs\": " << d2h_pin << ",\n";
    js << "  \"pcie_h2d_pageable_gbs\": " << h2d_pag << ", \"pcie_d2h_pageable_gbs\": " << d2h_pag << ",\n";

    // 2. Sustained rocBLAS GEMM with Tensile library properly loaded
    printf("--- 2. Sustained rocBLAS/Tensile GEMM (gfx1201, 4096^3 & 8192^3) ---\n");
    rocblas_handle rb;
    ROCBLAS_CHECK(rocblas_create_handle(&rb));
    auto bench_gemm = [&](int M, int N, int K, rocblas_datatype dtype, const char* label) {
        size_t bytes = (size_t)M * K * 2;
        void* A = (void*)d_a;
        void* B = (void*)((uint8_t*)d_a + bytes);
        void* C = (void*)d_b;
        float alpha = 1.0f, beta = 0.0f;
        float ms = time_hip([&]() {
            ROCBLAS_CHECK(rocblas_gemm_ex(
                rb, rocblas_operation_transpose, rocblas_operation_none,
                M, N, K, &alpha,
                A, dtype, K,
                B, dtype, K,
                &beta,
                C, dtype, M,
                C, dtype, M,
                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
        }, 5, 15);
        double tflops = (2.0 * M * N * K / 1e12) / (ms / 1e3);
        printf("  rocBLAS %-14s (%4dx%4dx%4d): %7.2f TFLOPS (%.3f ms)\n", label, M, N, K, tflops, ms);
        return tflops;
    };
    double fp16_4k = bench_gemm(4096, 4096, 4096, rocblas_datatype_f16_r,  "FP16->FP32");
    double fp16_8k = bench_gemm(8192, 8192, 8192, rocblas_datatype_f16_r,  "FP16->FP32");
    double bf16_4k = bench_gemm(4096, 4096, 4096, rocblas_datatype_bf16_r, "BF16->FP32");
    double bf16_8k = bench_gemm(8192, 8192, 8192, rocblas_datatype_bf16_r, "BF16->FP32");
    // Also test prefill-shaped GEMM: M=5120, N=512, K=17408 (Qwen3.8-27B FFN down at pp512!)
    double fp16_prefill = bench_gemm(5120, 512, 17408, rocblas_datatype_f16_r, "FP16 pp512 FFN");
    ROCBLAS_CHECK(rocblas_destroy_handle(rb));
    printf("\n");
    js << "  \"rocblas_fp16_4096_tflops\": " << fp16_4k << ", \"rocblas_fp16_8192_tflops\": " << fp16_8k << ",\n";
    js << "  \"rocblas_bf16_4096_tflops\": " << bf16_4k << ", \"rocblas_bf16_8192_tflops\": " << bf16_8k << ",\n";
    js << "  \"rocblas_fp16_pp512_ffn_tflops\": " << fp16_prefill << ",\n";

    // 3. Register Pressure & Occupancy Sweep (1 GiB streaming read)
    printf("--- 3. Register Pressure & Occupancy Sweep (1 GiB Read BW) ---\n");
    size_t n_vec = BIG / sizeof(float4);
    auto run_occ = [&](auto kernel, const char* tag) {
        int max_blocks = 0;
        HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks, kernel, 256, 0));
        float ms = time_hip([&]() { hipLaunchKernelGGL(kernel, dim3(4096), dim3(256), 0, 0, d_a, d_sink, n_vec); }, 3, 12);
        double gbs = (BIG / 1e9) / (ms / 1e3);
        printf("  %-14s: maxBlocks/WGP=%2d (waves/WGP=%2d) -> %7.2f GB/s (%.3f ms)\n",
               tag, max_blocks, max_blocks * 8, gbs, ms);
        return gbs;
    };
    double bw_r16  = run_occ(k_vgpr_bw<16>,  "REG_ARR=16");
    double bw_r32  = run_occ(k_vgpr_bw<32>,  "REG_ARR=32");
    double bw_r64  = run_occ(k_vgpr_bw<64>,  "REG_ARR=64");
    double bw_r128 = run_occ(k_vgpr_bw<128>, "REG_ARR=128");
    printf("\n");
    js << "  \"occ_bw_r16\": " << bw_r16 << ", \"occ_bw_r32\": " << bw_r32
       << ", \"occ_bw_r64\": " << bw_r64 << ", \"occ_bw_r128\": " << bw_r128 << ",\n";

    // 4. Realistic 256-kernel RMSNorm chain: Eager vs HIP Graph (simulates 64-layer overhead!)
    printf("--- 4. Realistic 256x RMSNorm(5120) Chain: Eager vs HIP Graph ---\n");
    float* d_in = (float*)d_a;
    float* d_w  = (float*)d_a + 8192;
    float* d_out = (float*)d_b;
    const int N_CHAIN = 256;
    hipStream_t st;
    HIP_CHECK(hipStreamCreate(&st));

    double ms_chain_eager = time_host_ms([&]() {
        for (int i = 0; i < N_CHAIN; ++i)
            hipLaunchKernelGGL(k_rmsnorm_5120, dim3(1), dim3(256), 0, st, (i & 1) ? d_out : d_in, d_w, (i & 1) ? d_in : d_out);
    }, 3, 15);

    hipGraph_t g; hipGraphExec_t ge;
    HIP_CHECK(hipStreamBeginCapture(st, hipStreamCaptureModeGlobal));
    for (int i = 0; i < N_CHAIN; ++i)
        hipLaunchKernelGGL(k_rmsnorm_5120, dim3(1), dim3(256), 0, st, (i & 1) ? d_out : d_in, d_w, (i & 1) ? d_in : d_out);
    HIP_CHECK(hipStreamEndCapture(st, &g));
    HIP_CHECK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));

    double ms_chain_graph = time_host_ms([&]() {
        HIP_CHECK(hipGraphLaunch(ge, st));
    }, 5, 25);

    printf("  256x RMSNorm Eager (host wall): %.3f ms (%.2f us/kernel)\n", ms_chain_eager, ms_chain_eager * 1000.0 / N_CHAIN);
    printf("  256x RMSNorm Graph (host wall): %.3f ms (%.2f us/kernel, %.2fx)\n\n", ms_chain_graph, ms_chain_graph * 1000.0 / N_CHAIN, ms_chain_eager / ms_chain_graph);
    HIP_CHECK(hipGraphExecDestroy(ge));
    HIP_CHECK(hipGraphDestroy(g));
    HIP_CHECK(hipStreamDestroy(st));
    js << "  \"rmsnorm256_eager_ms\": " << ms_chain_eager << ", \"rmsnorm256_graph_ms\": " << ms_chain_graph << ",\n";

    // 5. IQ3_S GEMV Shootout (N=65536, K=5120 -> 144.2 MB GDDR6 resident, plus parity check!)
    printf("--- 5. IQ3_S Wave32 GEMV Shootout (N=65536, K=5120 -> 144.2 MB GDDR6) ---\n");
    std::vector<uint32_t> h_grid(512);
    for (int i = 0; i < 512; ++i) {
        // Synthetic valid odd grid entries in {1,3,5,7,9,11,13,15}
        uint8_t b0 = (uint8_t)(1 + 2 * ((i * 3 + 0) & 7));
        uint8_t b1 = (uint8_t)(1 + 2 * ((i * 5 + 1) & 7));
        uint8_t b2 = (uint8_t)(1 + 2 * ((i * 7 + 2) & 7));
        uint8_t b3 = (uint8_t)(1 + 2 * ((i * 11 + 3) & 7));
        h_grid[i] = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
    }
    HIP_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(c_iq3s_grid), h_grid.data(), 512 * sizeof(uint32_t)));

    const int IQ_N = 65536, IQ_K = 5120;
    const int nb = IQ_K / 256; // 20
    const size_t n_blocks = (size_t)IQ_N * nb;
    std::vector<block_iq3_s_t> h_w(n_blocks);
    std::vector<uint64_t> h_w_qs(n_blocks * 8);
    std::vector<uint32_t> h_w_signs(n_blocks * 8);
    std::vector<uint4> h_w_meta(n_blocks);
    __half h_d = __float2half(0.015625f);
    uint16_t d16 = 0;
    memcpy(&d16, &h_d, 2);

    for (size_t i = 0; i < n_blocks; ++i) {
        h_w[i].d = d16;
        uint32_t seed = (uint32_t)(i * 2654435761u);
        for (int j = 0; j < 64; ++j) h_w[i].qs[j] = (uint8_t)((seed >> (j & 15)) ^ (j * 17));
        for (int j = 0; j < 8; ++j)  h_w[i].qh[j] = (uint8_t)((seed >> (j * 3)) & 0xFF);
        for (int j = 0; j < 32; ++j) h_w[i].signs[j] = (uint8_t)((seed >> (j & 7)) ^ (j * 31));
        for (int j = 0; j < 4; ++j)  h_w[i].scales[j] = (uint8_t)(((seed + j) & 0xFF));

        memcpy(&h_w_qs[i * 8], h_w[i].qs, 64);
        memcpy(&h_w_signs[i * 8], h_w[i].signs, 32);
        uint32_t mx, my, mz;
        memcpy(&mx, h_w[i].qh, 4);
        memcpy(&my, h_w[i].qh + 4, 4);
        memcpy(&mz, h_w[i].scales, 4);
        h_w_meta[i] = make_uint4(mx, my, mz, (uint32_t)d16);
    }

    std::vector<block_q8_1_t> h_x(IQ_K / 32);
    for (int i = 0; i < IQ_K / 32; ++i) {
        h_x[i].ds = __halves2half2(__float2half(0.03125f), __float2half(0.0f));
        for (int j = 0; j < 32; ++j) h_x[i].qs[j] = (int8_t)(((i * 7 + j * 13) % 61) - 30);
    }

    block_iq3_s_t* d_iqw = (block_iq3_s_t*)d_a;
    uint64_t* d_w_qs = (uint64_t*)((uint8_t*)d_a + 256ULL * 1024 * 1024);
    uint32_t* d_w_signs = (uint32_t*)((uint8_t*)d_a + 400ULL * 1024 * 1024);
    uint4*    d_w_meta  = (uint4*)((uint8_t*)d_a + 480ULL * 1024 * 1024);
    block_q8_1_t* d_xq8 = (block_q8_1_t*)d_b;
    float* d_y0 = (float*)((uint8_t*)d_b + 16ULL * 1024 * 1024);
    float* d_y1 = (float*)((uint8_t*)d_b + 20ULL * 1024 * 1024);
    float* d_y2 = (float*)((uint8_t*)d_b + 24ULL * 1024 * 1024);

    HIP_CHECK(hipMemcpy(d_iqw, h_w.data(), n_blocks * sizeof(block_iq3_s_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_w_qs, h_w_qs.data(), n_blocks * 64, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_w_signs, h_w_signs.data(), n_blocks * 32, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_w_meta, h_w_meta.data(), n_blocks * 16, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(d_xq8, h_x.data(), h_x.size() * sizeof(block_q8_1_t), hipMemcpyHostToDevice));

    float ms_iq_const = time_hip([&]() {
        hipLaunchKernelGGL(k_iq3s_gemv_packed_const, dim3((IQ_N + 3) / 4), dim3(128), 0, 0, d_iqw, d_xq8, d_y0, IQ_N, IQ_K);
    }, 5, 25);
    float ms_iq_lds = time_hip([&]() {
        hipLaunchKernelGGL(k_iq3s_gemv_packed_lds, dim3((IQ_N + 3) / 4), dim3(128), 0, 0, d_iqw, d_xq8, d_y1, IQ_N, IQ_K);
    }, 5, 25);
    float ms_iq_repack = time_hip([&]() {
        hipLaunchKernelGGL(k_iq3s_gemv_repacked_lds, dim3((IQ_N + 3) / 4), dim3(128), 0, 0, d_w_qs, d_w_signs, d_w_meta, d_xq8, d_y2, IQ_N, IQ_K);
    }, 5, 25);

    std::vector<float> y0(IQ_N), y1(IQ_N), y2(IQ_N);
    HIP_CHECK(hipMemcpy(y0.data(), d_y0, IQ_N * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(y1.data(), d_y1, IQ_N * sizeof(float), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(y2.data(), d_y2, IQ_N * sizeof(float), hipMemcpyDeviceToHost));
    float max_diff1 = 0.0f, max_diff2 = 0.0f;
    for (int i = 0; i < IQ_N; ++i) {
        max_diff1 = std::max(max_diff1, std::fabs(y0[i] - y1[i]));
        max_diff2 = std::max(max_diff2, std::fabs(y0[i] - y2[i]));
    }

    double bytes_packed = (double)n_blocks * 110.0;
    double bytes_repack = (double)n_blocks * 112.0;
    double bw_const  = (bytes_packed / 1e9) / (ms_iq_const  / 1e3);
    double bw_lds    = (bytes_packed / 1e9) / (ms_iq_lds    / 1e3);
    double bw_repack = (bytes_repack / 1e9) / (ms_iq_repack / 1e3);
    double bw_repack_eff = (bytes_packed / 1e9) / (ms_iq_repack / 1e3);

    printf("  IQ3_S Packed + __constant__ grid:   %7.2f GB/s (%.3f ms)\n", bw_const, ms_iq_const);
    printf("  IQ3_S Packed + LDS grid (2 KiB):    %7.2f GB/s (%.3f ms, %.2fx vs const, max_diff=%.1e)\n",
           bw_lds, ms_iq_lds, ms_iq_const / ms_iq_lds, max_diff1);
    printf("  IQ3_S Repacked SoA + LDS grid:      %7.2f GB/s raw / %7.2f GB/s eff (%.3f ms, %.2fx vs const, max_diff=%.1e)\n",
           bw_repack, bw_repack_eff, ms_iq_repack, ms_iq_const / ms_iq_repack, max_diff2);

    js << "  \"iq3s_packed_const_gbs\": " << bw_const << ",\n";
    js << "  \"iq3s_packed_lds_gbs\": " << bw_lds << ",\n";
    js << "  \"iq3s_repacked_lds_gbs\": " << bw_repack << ",\n";
    js << "  \"iq3s_repacked_eff_gbs\": " << bw_repack_eff << ",\n";
    js << "  \"iq3s_max_diff_lds\": " << max_diff1 << ",\n";
    js << "  \"iq3s_max_diff_repack\": " << max_diff2 << "\n";
    js << "}\n";

    FILE* fp = fopen("hw_bench_part2_results.json", "w");
    if (fp) {
        std::string s = js.str();
        fwrite(s.data(), 1, s.size(), fp);
        fclose(fp);
        printf("\nSaved hw_bench_part2_results.json\n");
    }

    HIP_CHECK(hipFree(d_a));
    HIP_CHECK(hipFree(d_b));
    HIP_CHECK(hipFree(d_sink));
    return 0;
}
