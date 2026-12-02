# SQUID9070 — Hardware Characterization (`HARDWARE.md`)

All values below were measured directly on the deployment host using compiled native HIP microbenchmarks (`benchmarks/hw_bench.hip`, `benchmarks/hw_bench_part2.hip`), `hipInfo.exe`, DXGI `IDXGIAdapter3::QueryVideoMemoryInfo`, and compiler-generated `gfx1201` AMDGPU ISA (`build_hw/hw_bench-hip-amdgcn-amd-amdhsa-gfx1201.s`). Machine-readable raw JSON outputs are stored in `bin/hw_bench_results.json` and `bin/hw_bench_part2_results.json`.

---

## 1. Verified Host & Device Specification

| Component | Verified Value |
|---|---|
| **GPU** | AMD Radeon RX 9070 XT (RDNA 4, Navi 48) |
| **LLVM / AMDGPU Target** | `gfx1201` (Wave32 native, `warpSize = 32`) |
| **Compute Units / WGPs** | `32` WGPs (`multiProcessorCount = 32`) = **`64` CUs** |
| **Dedicated VRAM (Physical / HIP / DXGI)** | `16,304 MiB` (`15.922 GiB` HIP total; `15.774 GiB` free at idle) / **`15.058 GiB` Windows 11 WDDM DXGI Local Budget** |
| **Shared System RAM Budget (DXGI Non-Local)** | `15.208 GiB` (must stay near `0.000 GiB` during inference — zero spill) |
| **Memory Bus & Spec Bandwidth** | 256-bit GDDR6, theoretical `640.0 GB/s` |
| **On-Chip Cache & LDS** | `64 KiB` LDS per WGP, `8.0 MiB` L2 cache (`hipInfo`), **`64 MiB` L3 Infinity Cache** (confirmed empirically by BW cliff between 48–96 MiB) |
| **VGPR File** | `256` DWORDs/thread max (`196,608` regs/block) |
| **CPU & System RAM** | AMD Ryzen 5 5600 (6C/12T), 32 GiB System RAM |
| **OS** | Windows 11 Pro (`10.0.26200`, x64, WDDM) |
| **Primary HIP SDK** | ROCm 7.2 (`C:\Program Files\AMD\ROCm\7.2`, HIP `7.2.60201`, AMD clang `21.0.0git`, rocBLAS + hipBLASLt + rocWMMA) |
| **Secondary Toolchain Installed** | TheRock (`C:\TheRock\build`, HIP `7.14.60850`, AMD clang `23.0.0git`, CK / ck_tile) — **do NOT mix DLLs with ROCm 7.2** |
| **Host Compiler & Build Tools** | MSVC `14.44.35207` (VS Build Tools 18), CMake `4.4.2`, Ninja `1.13.2` |
| **Vulkan Runtime** | Vulkan `1.4.357`, `AMD Radeon RX 9070 XT` (KHR cooperative matrix, fp16/bf16, int dot) |

### Critical Windows 11 ROCm Runtime Finding (Root-Caused)
- `C:\WINDOWS\SYSTEM32\amdhip64_7.dll` (Adrenalin driver version `71726434`, 17,382,040 B) returns `hipErrorInvalidValue (1)` on `hipMemGetInfo` and crashes with `0xC0000005` inside `hipMalloc` when invoked from ROCm 7.2 compiled binaries.
- Colocating ROCm 7.2's `amdhip64_7.dll` (`70260201`, 17,492,744 B) beside the executable resolves this cleanly **provided the executable path contains no semicolon (`;`)**. Because Windows `LdrpSearchPath` uses `;` as a directory delimiter, launching an executable from any directory path containing `;` splits the application directory entry and falls through to `System32\amdhip64_7.dll`.
- **Verified fix:** Deploy to a semicolon-free path (or launch via the Windows 8.3 short path as `scripts/build_all.ps1` does automatically); colocate ROCm 7.2's `amdhip64_7.dll` and `rocblas.dll` beside `bin\squid9070.exe`.

---

## 2. Memory Hierarchy Bandwidth & Latency (Measured)

### 2.1 Streaming Read Bandwidth Sweep (`float4` 128-bit coalesced loads)

| Working Set | Measured Read BW | Regime |
|---:|---:|---|
| `0.25 MiB` | `1,437.79 GB/s` | Small grid / dispatch amortized |
| `1.00 MiB` | `3,029.75 GB/s` | L2 cache |
| `4.00 MiB` | `3,550.73 GB/s` | L2 cache |
| `8.00 MiB` | `3,593.51 GB/s` | L2 cache boundary (`8 MiB`) |
| `16.00 MiB` | `3,637.34 GB/s` | **L3 Infinity Cache** |
| **`32.00 MiB`** | **`3,786.11 GB/s`** | **L3 Infinity Cache peak (6.0× GDDR6!)** |
| `48.00 MiB` | `3,243.02 GB/s` | L3 Infinity Cache |
| `64.00 MiB` | `1,698.96 GB/s` | L3 Infinity Cache cliff (`64 MiB`) |
| `96.00 MiB` | `580.53 GB/s` | GDDR6 |
| `256.00 MiB` | `613.43 GB/s` | GDDR6 |
| `512.00 MiB` | `619.66 GB/s` | GDDR6 |
| **`1,024.00 MiB`** | **`627.85 GB/s`** | **Sustained GDDR6 Read Ceiling (98.1% of 640 GB/s spec)** |

### 2.2 Global Write, D2D, LDS, and PCIe Bandwidth

| Transfer / Subsystem | Measured Bandwidth | Notes |
|---|---:|---|
| **GDDR6 Read (1 GiB, `float4` kernel)** | **`627.85 GB/s`** | **Primary decode ceiling reference** |
| **GDDR6 Write (1 GiB, `float4` kernel)** | **`599.53 GB/s`** | 93.7% of spec |
| **GDDR6 D2D Copy (1 GiB, kernel R+W)** | **`550.80 GB/s`** | `hipMemcpyAsync` D2D: `549.18 GB/s` |
| **LDS Aggregate Read BW (32 KiB/block)** | **`12.14 TB/s`** | Bank-conflict-free `ds_read_b128` |
| **PCIe H2D (256 MiB, Pinned / Pageable)** | **`21.25` / `11.34 GB/s`** | Host-wall-timed + `hipDeviceSynchronize` |
| **PCIe D2H (256 MiB, Pinned / Pageable)** | **`17.60` / `10.88 GB/s`** | Pinned buffers are **1.6–1.9× faster** |

### 2.3 Pointer-Chasing Memory Latency (64B stride, single thread)

| Working Set | Latency (ns/load) | Cache Level |
|---:|---:|---|
| `16 KiB` | `27.9 ns` | L0 Vector Cache (~67–80 cycles) |
| `128 KiB` – `4 MiB` | `104.5 – 147.4 ns` | L1 / L2 Cache |
| `16 MiB` | `122.7 ns` | L3 Infinity Cache (hit) |
| `48 MiB` | `226.3 ns` | L3 Infinity Cache / GDDR6 transition |
| `128 MiB` | **`246.9 ns`** | **GDDR6 DRAM latency** |

---

## 3. Compute Throughput & Verified `gfx1201` ISA Capabilities

### 3.1 Native `gfx1201` WMMA Instructions (Verified in Generated `.s` Assembly)

All six RDNA 4 Wave32 (`16×16×16`) WMMA instructions compiled with zero VGPR spills (`private_seg_size = 0`):

| Format | Clang Builtin & Verified ISA Instruction | VGPRs (4-tile loop) | Measured Peak |
|---|---|---:|---:|
| **FP16 → FP32** | `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12` (`v_wmma_f32_16x16x16_f16`) | 49 | **`144.26 TFLOPS`** |
| **FP16 → FP16** | `__builtin_amdgcn_wmma_f16_16x16x16_f16_w32_gfx12` (`v_wmma_f16_16x16x16_f16`) | 25 | **`198.88 TFLOPS`** (+37.9%) |
| **BF16 → FP32** | `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12` (`v_wmma_f32_16x16x16_bf16`) | 49 | **`188.05 TFLOPS`** |
| **FP8 → FP32** | `__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12` (`v_wmma_f32_16x16x16_fp8_fp8`) | 37 | **`371.86 TFLOPS`** (2.58× FP16) |
| **INT8 → INT32** | `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12` (`v_wmma_i32_16x16x16_iu8`) | 41 | **`353.73 TOPS`** |
| **INT4 → INT32** | `__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32_gfx12` (`v_wmma_i32_16x16x16_iu4`) | 37 | **`369.16 TOPS`** |

**Critical `gfx1201` ISA Differences vs RDNA 3 & CDNA:**
1. **No A/B mirroring in RDNA 4 WMMA:** Lanes `0..15` hold `K[0..7]` and lanes `16..31` hold `K[8..15]` (`VRegF32x4` for FP16/BF16, `VRegI32x2` for FP8/INT8, single `VGPR` for INT4) — halving operand VGPR pressure vs RDNA 3.
2. **4-way INT8 dot product (`dp4a`):** `gfx1201` **removed** `dot1-insts` (`__builtin_amdgcn_sdot4` fails to compile). Native instruction is `dot8-insts` **`v_dot4_i32_iu8`** via `__builtin_amdgcn_sudot4(true, a, true, b, acc, false)`.

### 3.2 Sustained `rocBLAS` GEMM (Tensile `gfx1201`)

| GEMM Shape & Precision | Measured Sustained Throughput | Latency |
|---|---:|---:|
| `rocBLAS FP16→FP32 (4096×4096×4096)` | `80.53 TFLOPS` | `1.707 ms` |
| `rocBLAS FP16→FP32 (8192×8192×8192)` | `77.51 TFLOPS` | `14.185 ms` |
| `rocBLAS BF16→FP32 (4096×4096×4096)` | `76.49 TFLOPS` | `1.797 ms` |
| `rocBLAS BF16→FP32 (8192×8192×8192)` | `77.77 TFLOPS` | `14.137 ms` |
| **`rocBLAS FP16→FP32 pp512 FFN (5120×512×17408)`** | **`136.14 TFLOPS`** | **`0.670 ms`** |

---

## 4. Launch Overhead, Register Pressure, and Quantized GEMV Baselines

### 4.1 Kernel Dispatch & HIP Graph Overhead (Windows 11 WDDM)

| Test | Eager Host Wall | HIP Graph Host Wall | Ratio |
|---|---:|---:|---:|
| 1,000× Empty Kernel | `2.65 µs/kernel` | `8.54 µs/kernel` | `0.31×` (Graph slower on empty nodes) |
| 256× `RMSNorm(5120)` Chain | `1.597 ms` (`6.24 µs/k`) | `1.581 ms` (`6.18 µs/k`) | **`1.01×`** |

**Engineering Implication:** Unlike Linux/CUDA where graphs cut launch overhead 5–10×, on Windows 11 WDDM + ROCm 7.2 each graph node still incurs ~6 µs dispatch latency. Therefore, **aggressive kernel fusion** (reducing ~600 kernels/step to ~100–200 fused kernels) is a primary lever alongside HIP Graphs.

### 4.2 Register / Scratch Spill Cliff (`1 GiB` Read BW)

| Kernel State | Max Blocks / WGP | Measured BW | Takeaway |
|---|---:|---:|---|
| `REG_ARR=16` (all in VGPRs) | 8 (64 waves/WGP) | **`614.07 GB/s`** | Zero spill (`private_seg_size = 0`) |
| `REG_ARR=32` (dynamic scratch spill) | 8 | **`163.35 GB/s`** | **3.76× collapse!** Never allow scratch spills |

### 4.3 Early Quantized Wave32 GEMV Microbenchmarks (`N=65536, K=5120`, GDDR6-resident `> 140 MB`)

| Kernel | Raw Weight Size | Measured BW | % of GDDR6 Read (`627.85 GB/s`) | Parity (`max_diff`) |
|---|---:|---:|---:|---:|
| **`Q8_0` (`v_dot4_i32_iu8`, aligned SoA)** | `356.5 MB` | **`607.50 GB/s`** | **`96.8%`** | — |
| **`Q4_0` (aligned SoA, FP32 FMA)** | `188.7 MB` | **`588.98 GB/s`** | **`93.8%`** | — |
| `IQ3_S` Packed (110B, `__constant__` grid) | `144.2 MB` | `406.25 GB/s` | `64.7%` | Reference (`0.0`) |
| `IQ3_S` Packed (110B, 2 KiB LDS grid) | `144.2 MB` | `373.13 GB/s` | `59.4%` (`0.92×` — LDS bank conflicts!) | `0.0e+00` |
| **`IQ3_S` Repacked SoA (112B) + LDS grid** | `146.8 MB` | **`451.58 GB/s` (`443.5 eff`)** | **`70.6%` (`+9.2%` vs packed)** | **`0.0e+00`** |

**Immediate Optimization Opportunity Revealed:** Combining **Repacked 16B-aligned SoA `IQ3_S`** with **L0-cached `__constant__` `iq3s_grid` (NO LDS bank conflicts!)** + wider `v_perm_b32` unpacking has clear headroom from `406 GB/s` toward `550–600 GB/s`!
