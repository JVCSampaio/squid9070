// SQUID9070 — Phase A: RDNA 4 (gfx1201) Hardware Characterization Microbenchmarks
// Compile with ROCm 7.2:
//   "C:\Program Files\AMD\ROCm\7.2\bin\hipcc.exe" --offload-arch=gfx1201 -O3 -std=c++20 hw_bench.hip -lrocblas -o hw_bench.exe
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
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

// 1. Streaming Global Read BW (128-bit float4, grid-stride unrolled x4)
__global__ void k_read_bw(const float4* __restrict__ src, float* __restrict__ sink, size_t n_vec, int iters) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int it = 0; it < iters; ++it) {
        size_t i = tid;
        for (; i + 3 * stride < n_vec; i += 4 * stride) {
            float4 a = src[i];
            float4 b = src[i + stride];
            float4 c = src[i + 2 * stride];
            float4 d = src[i + 3 * stride];
            acc.x += a.x + b.x + c.x + d.x;
            acc.y += a.y + b.y + c.y + d.y;
            acc.z += a.z + b.z + c.z + d.z;
            acc.w += a.w + b.w + c.w + d.w;
        }
        for (; i < n_vec; i += stride) {
            float4 a = src[i];
            acc.x += a.x; acc.y += a.y; acc.z += a.z; acc.w += a.w;
        }
    }
    if (tid == 0) sink[0] = acc.x + acc.y + acc.z + acc.w;
    else if (acc.x == -1234567.0f) sink[tid & 1023] = acc.x;
}

// 2. Streaming Global Write BW (128-bit float4)
__global__ void k_write_bw(float4* __restrict__ dst, size_t n_vec, float val) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float4 v = make_float4(val, val + 1.0f, val + 2.0f, val + 3.0f);
    for (size_t i = tid; i < n_vec; i += stride) {
        dst[i] = v;
    }
}

// 3. Streaming D2D Copy BW (128-bit float4)
__global__ void k_copy_bw(const float4* __restrict__ src, float4* __restrict__ dst, size_t n_vec) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = tid; i < n_vec; i += stride) {
        dst[i] = src[i];
    }
}

// 4. Pointer-chasing memory latency kernel (1 thread, measures L1/L2/InfinityCache/GDDR6)
__global__ void k_ptr_chase(const uint32_t* __restrict__ next_idx, uint32_t* __restrict__ out, int steps) {
    uint32_t cur = 0;
    #pragma unroll 1
    for (int i = 0; i < steps; ++i) {
        cur = next_idx[cur];
    }
    out[0] = cur;
}

// 5. Empty kernel for launch & HIP Graph overhead
__global__ void k_empty() {}

// 6. LDS Bandwidth kernel (bank-conflict-free float4)
__global__ void k_lds_bw(float* __restrict__ out, int iters) {
    __shared__ float4 smem[2048]; // 32 KiB
    int tid = threadIdx.x;
    for (int i = tid; i < 2048; i += blockDim.x) {
        smem[i] = make_float4((float)i, (float)(i + 1), (float)(i + 2), (float)(i + 3));
    }
    __syncthreads();
    float4 acc = make_float4(0, 0, 0, 0);
    int idx = tid;
    #pragma unroll 1
    for (int it = 0; it < iters; ++it) {
        #pragma unroll 8
        for (int k = 0; k < 8; ++k) {
            float4 v = smem[(idx + k * 256) & 2047];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        idx = (idx + 1) & 255;
    }
    if (tid == 0) out[blockIdx.x] = acc.x + acc.y + acc.z + acc.w;
}

// 7. Native gfx1201 WMMA peak compute microbenchmarks (in-register loop, zero memory bottleneck)
using f16x8_t  = __attribute__((ext_vector_type(8))) _Float16;
using bf16x8_t = __attribute__((ext_vector_type(8))) __bf16;
using f32x8_t  = __attribute__((ext_vector_type(8))) float;
using i32x2_t  = __attribute__((ext_vector_type(2))) int;
using i32x8_t  = __attribute__((ext_vector_type(8))) int;

__global__ void k_wmma_fp16_f32(float* __restrict__ out, int iters) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    f16x8_t a0, a1, b0, b1;
    f32x8_t c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
    for (int i = 0; i < 8; ++i) {
        a0[i] = (_Float16)(0.01f * (threadIdx.x + i));
        a1[i] = (_Float16)(0.02f * (threadIdx.x + i));
        b0[i] = (_Float16)(0.015f * (threadIdx.x + i));
        b1[i] = (_Float16)(0.025f * (threadIdx.x + i));
    }
    #pragma unroll 1
    for (int it = 0; it < iters; ++it) {
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b1, c1);
        c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, c2);
        c3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, c3);
    }
    if (threadIdx.x == 0) out[blockIdx.x] = c0[0] + c1[0] + c2[0] + c3[0];
#endif
}

__global__ void k_wmma_fp16_f16(float* __restrict__ out, int iters) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    f16x8_t a0, a1, b0, b1;
    f16x8_t c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
    for (int i = 0; i < 8; ++i) {
        a0[i] = (_Float16)(0.001f * (i + 1));
        a1[i] = (_Float16)(0.002f * (i + 1));
        b0[i] = (_Float16)(0.001f * (i + 1));
        b1[i] = (_Float16)(0.002f * (i + 1));
    }
    #pragma unroll 1
    for (int it = 0; it < iters; ++it) {
        c0 = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(a0, b0, c0);
        c1 = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(a0, b1, c1);
        c2 = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(a1, b0, c2);
        c3 = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12(a1, b1, c3);
    }
    if (threadIdx.x == 0) out[blockIdx.x] = (float)c0[0] + (float)c1[0] + (float)c2[0] + (float)c3[0];
#endif
}

__global__ void k_wmma_bf16_f32(float* __restrict__ out, int iters) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    bf16x8_t a0, a1, b0, b1;
    f32x8_t c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
    for (int i = 0; i < 8; ++i) {
        a0[i] = (__bf16)(0.01f * (i + 1));
        a1[i] = (__bf16)(0.02f * (i + 1));
        b0[i] = (__bf16)(0.015f * (i + 1));
        b1[i] = (__bf16)(0.025f * (i + 1));
    }
    #pragma unroll 1
    for (int it = 0; it < iters; ++it) {
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b0, c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b1, c1);
        c2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b0, c2);
        c3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b1, c3);
    }
    if (threadIdx.x == 0) out[blockIdx.x] = c0[0] + c1[0] + c2[0] + c3[0];
#endif
}

__global__ void k_wmma_fp8_f32(float* __restrict__ out, int iters) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    i32x2_t a0 = {0x38383838, 0x38383838}, a1 = {0x3c3c3c3c, 0x3c3c3c3c};
    i32x2_t b0 = {0x38383838, 0x38383838}, b1 = {0x3c3c3c3c, 0x3c3c3c3c};
    f32x8_t c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
    #pragma unroll 1
    for (int it = 0; it < iters; ++it) {
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b1, c1);
        c2 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, c2);
        c3 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1, c3);
    }
    if (threadIdx.x == 0) out[blockIdx.x] = c0[0] + c1[0] + c2[0] + c3[0];
#endif
}

__global__ void k_wmma_iu8_i32(int* __restrict__ out, int iters) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    i32x2_t a0 = {0x01020304, 0x05060708}, a1 = {0x02030405, 0x06070809};
    i32x2_t b0 = {0x01010101, 0x02020202}, b1 = {0x03030303, 0x04040404};
    i32x8_t c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
    #pragma unroll 1
    for (int it = 0; it < iters; ++it) {
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, c0, false);
        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b1, c1, false);
        c2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b0, c2, false);
        c3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, c3, false);
    }
    if (threadIdx.x == 0) out[blockIdx.x] = c0[0] + c1[0] + c2[0] + c3[0];
#endif
}

__global__ void k_wmma_iu4_i32(int* __restrict__ out, int iters) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    int a0 = 0x12345678, a1 = 0x23456781;
    int b0 = 0x11112222, b1 = 0x33334444;
    i32x8_t c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
    #pragma unroll 1
    for (int it = 0; it < iters; ++it) {
        c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32_gfx12(true, a0, true, b0, c0, false);
        c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32_gfx12(true, a0, true, b1, c1, false);
        c2 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32_gfx12(true, a1, true, b0, c2, false);
        c3 = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32_gfx12(true, a1, true, b1, c3, false);
    }
    if (threadIdx.x == 0) out[blockIdx.x] = c0[0] + c1[0] + c2[0] + c3[0];
#endif
}

// 8. Quantized Q4_0 GEMV microbenchmark (Wave32-specialized, 4 rows/block, 128 threads = 4 waves)
struct block_q4_0_t {
    uint16_t d;       // fp16 scale
    uint8_t  qs[16];  // 32 4-bit weights
};
// Note: 18 bytes/block -> test both packed-GGUF (18B unaligned) and aligned Q4_0 SoA (16B qs + separate fp16 scales)!

__global__ void k_gemv_q4_0_soa(
    const uint4* __restrict__ W_qs,     // [N, K/32] uint4 (16 bytes = 32 nibbles, 128-bit aligned!)
    const __half* __restrict__ W_scale, // [N, K/32] fp16
    const float* __restrict__ x,        // [K]
    float* __restrict__ y,              // [N]
    int N, int K
) {
    // 1 wave32 per row, 4 waves per block -> 4 rows/block
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;

    int nb = K >> 5; // K / 32
    const uint4* w_row = W_qs + (size_t)row * nb;
    const __half* s_row = W_scale + (size_t)row * nb;

    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        uint4 q = w_row[b];
        float d = __half2float(s_row[b]);
        const float* xb = x + (b << 5);
        uint32_t words[4] = {q.x, q.y, q.z, q.w};
        float bsum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t v = words[w];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int lo = (int)((v >> (j * 8)) & 0xF) - 8;
                int hi = (int)((v >> (j * 8 + 4)) & 0xF) - 8;
                bsum += (float)lo * xb[w * 4 + j] + (float)hi * xb[16 + w * 4 + j];
            }
        }
        acc += d * bsum;
    }
    // Wave32 butterfly reduction
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor(acc, off, 32);
    }
    if (lane == 0) y[row] = acc;
}

// 9. Quantized Q8_0 GEMV microbenchmark using native v_dot4_i32_i8 (__builtin_amdgcn_sdot4)
__global__ void k_gemv_q8_0_sdot4(
    const uint4* __restrict__ W_qs,     // [N, K/32] two int4 per block (32 int8 = 32 bytes = 2x uint4)
    const __half* __restrict__ W_scale, // [N, K/32]
    const uint4* __restrict__ X_qs,     // [K/32] 2x uint4 int8
    const __half* __restrict__ X_scale, // [K/32]
    float* __restrict__ y,
    int N, int K
) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;

    int nb = K >> 5;
    const uint4* w_row = W_qs + (size_t)row * nb * 2;
    const __half* s_row = W_scale + (size_t)row * nb;

    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        uint4 w0 = w_row[2 * b + 0];
        uint4 w1 = w_row[2 * b + 1];
        uint4 x0 = X_qs[2 * b + 0];
        uint4 x1 = X_qs[2 * b + 1];
        int dp = 0;
        dp = __builtin_amdgcn_sudot4(true, (int)w0.x, true, (int)x0.x, dp, false);
        dp = __builtin_amdgcn_sudot4(true, (int)w0.y, true, (int)x0.y, dp, false);
        dp = __builtin_amdgcn_sudot4(true, (int)w0.z, true, (int)x0.z, dp, false);
        dp = __builtin_amdgcn_sudot4(true, (int)w0.w, true, (int)x0.w, dp, false);
        dp = __builtin_amdgcn_sudot4(true, (int)w1.x, true, (int)x1.x, dp, false);
        dp = __builtin_amdgcn_sudot4(true, (int)w1.y, true, (int)x1.y, dp, false);
        dp = __builtin_amdgcn_sudot4(true, (int)w1.z, true, (int)x1.z, dp, false);
        dp = __builtin_amdgcn_sudot4(true, (int)w1.w, true, (int)x1.w, dp, false);
        float d = __half2float(s_row[b]) * __half2float(X_scale[b]);
        acc += d * (float)dp;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor(acc, off, 32);
    }
    if (lane == 0) y[row] = acc;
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
    return times[times.size() / 2]; // median
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    HIP_CHECK(hipSetDevice(0));
    HIP_CHECK(hipFree(0));
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    size_t vram_free = 0, vram_total = prop.totalGlobalMem;
    hipError_t mem_err = hipMemGetInfo(&vram_free, &vram_total);
    if (mem_err != hipSuccess) {
        fprintf(stderr, "Note: hipMemGetInfo returned %d (%s) on WDDM; using prop.totalGlobalMem\n",
                (int)mem_err, hipGetErrorString(mem_err));
        vram_total = prop.totalGlobalMem;
        vram_free = 0;
    }

    int driver_ver = 0, runtime_ver = 0;
    HIP_CHECK(hipDriverGetVersion(&driver_ver));
    HIP_CHECK(hipRuntimeGetVersion(&runtime_ver));

    printf("=== SQUID9070 Phase A: RX 9070 XT (gfx1201) Hardware Characterization ===\n");
    printf("Device: %s (%s)\n", prop.name, prop.gcnArchName);
    printf("WGPs (multiProcessorCount): %d (CUs = %d)  warpSize: %d\n", prop.multiProcessorCount, prop.multiProcessorCount * 2, prop.warpSize);
    printf("Clock: %d MHz  MemClock: %d MHz  Bus: %d-bit  L2: %.1f MiB  LDS/WGP: %.1f KiB\n",
           prop.clockRate / 1000, prop.memoryClockRate / 1000, prop.memoryBusWidth,
           prop.l2CacheSize / (1024.0 * 1024.0), prop.sharedMemPerBlock / 1024.0);
    printf("VRAM Total: %.3f GiB  Free: %.3f GiB  HIP Driver: %d  Runtime: %d\n\n",
           vram_total / (double)(1ULL << 30), vram_free / (double)(1ULL << 30), driver_ver, runtime_ver);

    std::ostringstream js;
    js << "{\n";
    js << "  \"device\": \"" << prop.name << "\",\n";
    js << "  \"arch\": \"" << prop.gcnArchName << "\",\n";
    js << "  \"wgp_count\": " << prop.multiProcessorCount << ",\n";
    js << "  \"cu_count\": " << prop.multiProcessorCount * 2 << ",\n";
    js << "  \"warp_size\": " << prop.warpSize << ",\n";
    js << "  \"l2_bytes\": " << prop.l2CacheSize << ",\n";
    js << "  \"lds_bytes\": " << prop.sharedMemPerBlock << ",\n";
    js << "  \"vram_total_gib\": " << std::fixed << std::setprecision(4) << (vram_total / (double)(1ULL << 30)) << ",\n";
    js << "  \"vram_free_gib\": " << (vram_free / (double)(1ULL << 30)) << ",\n";

    // Allocate 1 GiB buffers
    const size_t BIG_BYTES = 1ULL << 30; // 1 GiB
    float4* d_a = nullptr;
    float4* d_b = nullptr;
    float* d_sink = nullptr;
    HIP_CHECK(hipMalloc(&d_a, BIG_BYTES));
    HIP_CHECK(hipMalloc(&d_b, BIG_BYTES));
    HIP_CHECK(hipMalloc(&d_sink, 65536 * sizeof(float)));
    HIP_CHECK(hipMemset(d_a, 1, BIG_BYTES));
    HIP_CHECK(hipMemset(d_b, 2, BIG_BYTES));

    // A. Cache hierarchy & GDDR6 Read BW sweep
    printf("--- 1. Global Memory Read BW Sweep (Cache Hierarchy + GDDR6) ---\n");
    std::vector<size_t> sizes = {
        256ULL << 10, 1ULL << 20, 4ULL << 20, 8ULL << 20, 16ULL << 20,
        32ULL << 20, 48ULL << 20, 64ULL << 20, 96ULL << 20, 128ULL << 20,
        256ULL << 20, 512ULL << 20, 1ULL << 30
    };
    js << "  \"read_bw_sweep_gbs\": {\n";
    double gddr_read_bw = 0.0;
    for (size_t idx = 0; idx < sizes.size(); ++idx) {
        size_t sz = sizes[idx];
        size_t n_vec = sz / sizeof(float4);
        int iters = (sz < (64ULL << 20)) ? (int)((256ULL << 20) / sz) : 1;
        if (iters < 1) iters = 1;
        int grid = std::min((int)((n_vec + 255) / 256), 4096);
        float ms = time_hip([&]() {
            hipLaunchKernelGGL(k_read_bw, dim3(grid), dim3(256), 0, 0, d_a, d_sink, n_vec, iters);
        }, 5, 15);
        double gbs = ((double)sz * iters / 1e9) / (ms / 1e3);
        if (sz == BIG_BYTES) gddr_read_bw = gbs;
        printf("  Size %7.2f MiB (iters=%4d): %8.2f GB/s  (%.3f ms)\n", sz / (1024.0 * 1024.0), iters, gbs, ms);
        js << "    \"" << (sz / 1024) << "_KiB\": " << std::setprecision(2) << gbs << (idx + 1 < sizes.size() ? ",\n" : "\n");
    }
    js << "  },\n";

    // B. Write & Copy BW at 1 GiB
    printf("\n--- 2. Global Write & D2D Copy BW (1 GiB) ---\n");
    size_t n_vec_big = BIG_BYTES / sizeof(float4);
    float ms_write = time_hip([&]() {
        hipLaunchKernelGGL(k_write_bw, dim3(4096), dim3(256), 0, 0, d_b, n_vec_big, 1.5f);
    }, 5, 15);
    double gddr_write_bw = (BIG_BYTES / 1e9) / (ms_write / 1e3);

    float ms_copy_k = time_hip([&]() {
        hipLaunchKernelGGL(k_copy_bw, dim3(4096), dim3(256), 0, 0, d_a, d_b, n_vec_big);
    }, 5, 15);
    double d2d_kernel_bw = (2.0 * BIG_BYTES / 1e9) / (ms_copy_k / 1e3);

    float ms_copy_api = time_hip([&]() {
        HIP_CHECK(hipMemcpyAsync(d_b, d_a, BIG_BYTES, hipMemcpyDeviceToDevice, 0));
    }, 5, 15);
    double d2d_api_bw = (2.0 * BIG_BYTES / 1e9) / (ms_copy_api / 1e3);

    printf("  Global Write (kernel 1 GiB):   %8.2f GB/s (%.3f ms)\n", gddr_write_bw, ms_write);
    printf("  D2D Copy (kernel 1 GiB R+W):   %8.2f GB/s (%.3f ms)\n", d2d_kernel_bw, ms_copy_k);
    printf("  D2D Copy (hipMemcpy 1 GiB):    %8.2f GB/s (%.3f ms)\n", d2d_api_bw, ms_copy_api);

    js << "  \"gddr6_read_1gib_gbs\": " << gddr_read_bw << ",\n";
    js << "  \"gddr6_write_1gib_gbs\": " << gddr_write_bw << ",\n";
    js << "  \"d2d_kernel_1gib_gbs\": " << d2d_kernel_bw << ",\n";
    js << "  \"d2d_api_1gib_gbs\": " << d2d_api_bw << ",\n";

    // C. H2D / D2H PCIe BW (256 MiB pinned & pageable)
    printf("\n--- 3. Host <-> Device PCIe BW (256 MiB) ---\n");
    const size_t PCIE_BYTES = 256ULL << 20;
    void* h_pinned = nullptr;
    HIP_CHECK(hipHostMalloc(&h_pinned, PCIE_BYTES));
    memset(h_pinned, 0x33, PCIE_BYTES);
    std::vector<uint8_t> h_pageable(PCIE_BYTES, 0x44);

    float ms_h2d_pin = time_hip([&]() { HIP_CHECK(hipMemcpyAsync(d_a, h_pinned, PCIE_BYTES, hipMemcpyHostToDevice, 0)); }, 3, 10);
    float ms_d2h_pin = time_hip([&]() { HIP_CHECK(hipMemcpyAsync(h_pinned, d_a, PCIE_BYTES, hipMemcpyDeviceToHost, 0)); }, 3, 10);
    float ms_h2d_pag = time_hip([&]() { HIP_CHECK(hipMemcpy(d_a, h_pageable.data(), PCIE_BYTES, hipMemcpyHostToDevice)); }, 2, 6);
    float ms_d2h_pag = time_hip([&]() { HIP_CHECK(hipMemcpy(h_pageable.data(), d_a, PCIE_BYTES, hipMemcpyDeviceToHost)); }, 2, 6);
    double h2d_pin = (PCIE_BYTES / 1e9) / (ms_h2d_pin / 1e3);
    double d2h_pin = (PCIE_BYTES / 1e9) / (ms_d2h_pin / 1e3);
    double h2d_pag = (PCIE_BYTES / 1e9) / (ms_h2d_pag / 1e3);
    double d2h_pag = (PCIE_BYTES / 1e9) / (ms_d2h_pag / 1e3);
    printf("  H2D Pinned:   %6.2f GB/s   D2H Pinned:   %6.2f GB/s\n", h2d_pin, d2h_pin);
    printf("  H2D Pageable: %6.2f GB/s   D2H Pageable: %6.2f GB/s\n", h2d_pag, d2h_pag);
    HIP_CHECK(hipHostFree(h_pinned));
    js << "  \"h2d_pinned_gbs\": " << h2d_pin << ", \"d2h_pinned_gbs\": " << d2h_pin << ",\n";
    js << "  \"h2d_pageable_gbs\": " << h2d_pag << ", \"d2h_pageable_gbs\": " << d2h_pag << ",\n";

    // D. Memory Latency (pointer chasing)
    printf("\n--- 4. Memory Latency (Pointer Chasing, stride=64B) ---\n");
    std::vector<size_t> lat_sizes = { 16ULL<<10, 128ULL<<10, 1ULL<<20, 4ULL<<20, 16ULL<<20, 48ULL<<20, 128ULL<<20 };
    uint32_t* d_chase_out = nullptr;
    HIP_CHECK(hipMalloc(&d_chase_out, sizeof(uint32_t)));
    js << "  \"latency_ns\": {\n";
    for (size_t idx = 0; idx < lat_sizes.size(); ++idx) {
        size_t sz = lat_sizes[idx];
        size_t n_elem = sz / sizeof(uint32_t);
        // Stride by 16 uint32s (64B cache line) with prime permutation over cache lines
        size_t n_lines = n_elem / 16;
        std::vector<uint32_t> h_idx(n_elem, 0);
        // Single cycle across all cache lines using coprime step
        size_t step = 131;
        while (n_lines > 1 && std::gcd(step, n_lines) != 1) step += 2;
        for (size_t k = 0; k < n_lines; ++k) {
            size_t cur_line = (k * step) % n_lines;
            size_t nxt_line = ((k + 1) * step) % n_lines;
            h_idx[cur_line * 16] = (uint32_t)(nxt_line * 16);
        }
        HIP_CHECK(hipMemcpy(d_a, h_idx.data(), sz, hipMemcpyHostToDevice));
        int steps = 200000;
        float ms = time_hip([&]() {
            hipLaunchKernelGGL(k_ptr_chase, dim3(1), dim3(1), 0, 0, (const uint32_t*)d_a, d_chase_out, steps);
        }, 2, 7);
        double ns = (ms * 1e6) / steps;
        printf("  Working set %7.2f MiB: %6.1f ns / load\n", sz / (1024.0 * 1024.0), ns);
        js << "    \"" << (sz / 1024) << "_KiB\": " << std::setprecision(2) << ns << (idx + 1 < lat_sizes.size() ? ",\n" : "\n");
    }
    js << "  },\n";
    HIP_CHECK(hipFree(d_chase_out));

    // E. Kernel Launch Overhead & HIP Graph Overhead
    printf("\n--- 5. Kernel Launch vs HIP Graph Replay Overhead (1000 kernels) ---\n");
    const int N_LAUNCH = 1000;
    float ms_eager = time_hip([&]() {
        for (int i = 0; i < N_LAUNCH; ++i) {
            hipLaunchKernelGGL(k_empty, dim3(1), dim3(32), 0, 0);
        }
    }, 3, 15);
    double us_eager = (ms_eager * 1e3) / N_LAUNCH;

    hipStream_t cap_stream;
    HIP_CHECK(hipStreamCreate(&cap_stream));
    hipGraph_t graph;
    hipGraphExec_t graph_exec;
    HIP_CHECK(hipStreamBeginCapture(cap_stream, hipStreamCaptureModeGlobal));
    for (int i = 0; i < N_LAUNCH; ++i) {
        hipLaunchKernelGGL(k_empty, dim3(1), dim3(32), 0, cap_stream);
    }
    HIP_CHECK(hipStreamEndCapture(cap_stream, &graph));
    HIP_CHECK(hipGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    float ms_graph = time_hip([&]() {
        HIP_CHECK(hipGraphLaunch(graph_exec, cap_stream));
    }, 5, 25);
    double us_graph = (ms_graph * 1e3) / N_LAUNCH;

    // Also measure host-side wall time including sync for 1000 launches vs 1 graph
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < N_LAUNCH; ++i) hipLaunchKernelGGL(k_empty, dim3(1), dim3(32), 0, cap_stream);
    HIP_CHECK(hipStreamSynchronize(cap_stream));
    auto t1 = std::chrono::steady_clock::now();
    double host_eager_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / N_LAUNCH;

    auto t2 = std::chrono::steady_clock::now();
    HIP_CHECK(hipGraphLaunch(graph_exec, cap_stream));
    HIP_CHECK(hipStreamSynchronize(cap_stream));
    auto t3 = std::chrono::steady_clock::now();
    double host_graph_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / N_LAUNCH;

    printf("  Eager launch (GPU event / host wall):    %.3f us / %.3f us per kernel\n", us_eager, host_eager_us);
    printf("  HIP Graph replay (GPU event / host):     %.3f us / %.3f us per kernel (%.2fx speedup)\n",
           us_graph, host_graph_us, us_eager / std::max(us_graph, 1e-6));
    js << "  \"launch_eager_us\": " << std::setprecision(3) << us_eager << ",\n";
    js << "  \"launch_graph_us\": " << us_graph << ",\n";
    js << "  \"launch_host_eager_us\": " << host_eager_us << ",\n";
    js << "  \"launch_host_graph_us\": " << host_graph_us << ",\n";
    HIP_CHECK(hipGraphExecDestroy(graph_exec));
    HIP_CHECK(hipGraphDestroy(graph));
    HIP_CHECK(hipStreamDestroy(cap_stream));

    // F. LDS Bandwidth
    printf("\n--- 6. LDS Read Bandwidth ---\n");
    int lds_blocks = prop.multiProcessorCount * 8; // 8 blocks/WGP
    int lds_threads = 256;
    int lds_iters = 4096;
    float ms_lds = time_hip([&]() {
        hipLaunchKernelGGL(k_lds_bw, dim3(lds_blocks), dim3(lds_threads), 0, 0, d_sink, lds_iters);
    }, 3, 10);
    double lds_bytes = (double)lds_blocks * lds_threads * lds_iters * 8.0 * 16.0;
    double lds_tbs = (lds_bytes / 1e12) / (ms_lds / 1e3);
    printf("  LDS Aggregate Read BW: %8.2f TB/s (%.3f ms)\n", lds_tbs, ms_lds);
    js << "  \"lds_read_tbs\": " << std::setprecision(2) << lds_tbs << ",\n";

    // G. Native gfx1201 WMMA Peak Compute Microbenchmarks
    printf("\n--- 7. Native gfx1201 WMMA Peak Throughput (Microbenchmark) ---\n");
    int wmma_blocks = prop.multiProcessorCount * 16; // 512 blocks
    int wmma_threads = 256; // 8 wave32s per block
    int wmma_waves = wmma_blocks * (wmma_threads / 32);
    int wmma_iters = 4096;
    // Each iter runs 4x 16x16x16 WMMA = 4 * 2 * 16 * 16 * 16 = 32768 FLOPs/OPs per wave
    double ops_total = (double)wmma_waves * wmma_iters * 4.0 * (2.0 * 16.0 * 16.0 * 16.0);

    float ms_fp16_f32 = time_hip([&]() { hipLaunchKernelGGL(k_wmma_fp16_f32, dim3(wmma_blocks), dim3(wmma_threads), 0, 0, d_sink, wmma_iters); }, 3, 10);
    float ms_fp16_f16 = time_hip([&]() { hipLaunchKernelGGL(k_wmma_fp16_f16, dim3(wmma_blocks), dim3(wmma_threads), 0, 0, d_sink, wmma_iters); }, 3, 10);
    float ms_bf16_f32 = time_hip([&]() { hipLaunchKernelGGL(k_wmma_bf16_f32, dim3(wmma_blocks), dim3(wmma_threads), 0, 0, d_sink, wmma_iters); }, 3, 10);
    float ms_fp8_f32  = time_hip([&]() { hipLaunchKernelGGL(k_wmma_fp8_f32,  dim3(wmma_blocks), dim3(wmma_threads), 0, 0, d_sink, wmma_iters); }, 3, 10);
    float ms_iu8_i32  = time_hip([&]() { hipLaunchKernelGGL(k_wmma_iu8_i32,  dim3(wmma_blocks), dim3(wmma_threads), 0, 0, (int*)d_sink, wmma_iters); }, 3, 10);
    float ms_iu4_i32  = time_hip([&]() { hipLaunchKernelGGL(k_wmma_iu4_i32,  dim3(wmma_blocks), dim3(wmma_threads), 0, 0, (int*)d_sink, wmma_iters); }, 3, 10);

    auto to_tops = [&](float ms) { return (ops_total / 1e12) / (ms / 1e3); };
    printf("  WMMA FP16->FP32 (16x16x16): %7.2f TFLOPS (%.3f ms)\n", to_tops(ms_fp16_f32), ms_fp16_f32);
    printf("  WMMA FP16->FP16 (16x16x16): %7.2f TFLOPS (%.3f ms)\n", to_tops(ms_fp16_f16), ms_fp16_f16);
    printf("  WMMA BF16->FP32 (16x16x16): %7.2f TFLOPS (%.3f ms)\n", to_tops(ms_bf16_f32), ms_bf16_f32);
    printf("  WMMA FP8 ->FP32 (16x16x16): %7.2f TFLOPS (%.3f ms)\n", to_tops(ms_fp8_f32),  ms_fp8_f32);
    printf("  WMMA INT8->I32  (16x16x16): %7.2f TOPS   (%.3f ms)\n", to_tops(ms_iu8_i32),  ms_iu8_i32);
    printf("  WMMA INT4->I32  (16x16x16): %7.2f TOPS   (%.3f ms)\n", to_tops(ms_iu4_i32),  ms_iu4_i32);
    js << "  \"wmma_fp16_f32_tflops\": " << to_tops(ms_fp16_f32) << ",\n";
    js << "  \"wmma_fp16_f16_tflops\": " << to_tops(ms_fp16_f16) << ",\n";
    js << "  \"wmma_bf16_f32_tflops\": " << to_tops(ms_bf16_f32) << ",\n";
    js << "  \"wmma_fp8_f32_tflops\": "  << to_tops(ms_fp8_f32)  << ",\n";
    js << "  \"wmma_int8_tops\": "       << to_tops(ms_iu8_i32)  << ",\n";
    js << "  \"wmma_int4_tops\": "       << to_tops(ms_iu4_i32)  << ",\n";

    // H. Real Sustained rocBLAS FP16 & BF16 GEMM (4096^3 and 8192^3)
    printf("\n--- 8. Sustained rocBLAS GEMM Throughput (4096^3 and 8192^3) ---\n");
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
    double rb_fp16_4k = bench_gemm(4096, 4096, 4096, rocblas_datatype_f16_r,  "FP16->FP32");
    double rb_fp16_8k = bench_gemm(8192, 8192, 8192, rocblas_datatype_f16_r,  "FP16->FP32");
    double rb_bf16_4k = bench_gemm(4096, 4096, 4096, rocblas_datatype_bf16_r, "BF16->FP32");
    double rb_bf16_8k = bench_gemm(8192, 8192, 8192, rocblas_datatype_bf16_r, "BF16->FP32");
    ROCBLAS_CHECK(rocblas_destroy_handle(rb));
    js << "  \"rocblas_fp16_4096_tflops\": " << rb_fp16_4k << ",\n";
    js << "  \"rocblas_fp16_8192_tflops\": " << rb_fp16_8k << ",\n";
    js << "  \"rocblas_bf16_4096_tflops\": " << rb_bf16_4k << ",\n";
    js << "  \"rocblas_bf16_8192_tflops\": " << rb_bf16_8k << ",\n";

    // I. Quantized GEMV microbenchmarks (LLM realistic shape: N=17408, K=5120 -> ~45-95 MB weight matrix!)
    // Use 4x matrix size (N=65536, K=5120) so it clearly exceeds 64 MiB Infinity Cache (tests true GDDR6 decode!)
    printf("\n--- 9. Quantized Wave32 GEMV Microbenchmark (N=65536, K=5120 -> GDDR6 Resident) ---\n");
    const int GM_N = 65536, GM_K = 5120;
    const size_t q4_bytes = (size_t)GM_N * (GM_K / 32) * (16 + 2); // ~188.7 MB (> 64 MiB IC!)
    const size_t q8_bytes = (size_t)GM_N * (GM_K / 32) * (32 + 2); // ~356.5 MB (> 64 MiB IC!)
    __half* d_w_scale = (__half*)((uint8_t*)d_a + 512ULL * 1024 * 1024);
    float* d_x = (float*)d_b;
    float* d_y = (float*)((uint8_t*)d_b + 64ULL * 1024 * 1024);

    float ms_q4 = time_hip([&]() {
        hipLaunchKernelGGL(k_gemv_q4_0_soa, dim3((GM_N + 3) / 4), dim3(128), 0, 0,
                           (const uint4*)d_a, d_w_scale, d_x, d_y, GM_N, GM_K);
    }, 5, 20);
    double q4_gbs = (q4_bytes / 1e9) / (ms_q4 / 1e3);

    uint4* d_x_q8 = (uint4*)((uint8_t*)d_b + 128ULL * 1024 * 1024);
    __half* d_x_s8 = (__half*)((uint8_t*)d_b + 129ULL * 1024 * 1024);
    float ms_q8 = time_hip([&]() {
        hipLaunchKernelGGL(k_gemv_q8_0_sdot4, dim3((GM_N + 3) / 4), dim3(128), 0, 0,
                           (const uint4*)d_a, d_w_scale, d_x_q8, d_x_s8, d_y, GM_N, GM_K);
    }, 5, 20);
    double q8_gbs = (q8_bytes / 1e9) / (ms_q8 / 1e3);

    printf("  Q4_0 SoA Wave32 GEMV (188.7 MB):     %7.2f GB/s (%.3f ms, %.1f%% of GDDR6 read)\n",
           q4_gbs, ms_q4, 100.0 * q4_gbs / gddr_read_bw);
    printf("  Q8_0 sdot4 Wave32 GEMV (356.5 MB):   %7.2f GB/s (%.3f ms, %.1f%% of GDDR6 read)\n",
           q8_gbs, ms_q8, 100.0 * q8_gbs / gddr_read_bw);

    js << "  \"gemv_q4_0_soa_gbs\": " << q4_gbs << ",\n";
    js << "  \"gemv_q8_0_sdot4_gbs\": " << q8_gbs << "\n";
    js << "}\n";

    FILE* fp = fopen("hw_bench_results.json", "w");
    if (fp) {
        std::string s = js.str();
        fwrite(s.data(), 1, s.size(), fp);
        fclose(fp);
        printf("\nSaved hw_bench_results.json\n");
    }

    HIP_CHECK(hipFree(d_a));
    HIP_CHECK(hipFree(d_b));
    HIP_CHECK(hipFree(d_sink));
    return 0;
}
