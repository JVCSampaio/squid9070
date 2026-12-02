# SQUID9070 — Hardware-Specialized RDNA 4 (`gfx1201`) LLM Inference Engine

[![Target](https://img.shields.io/badge/Target-AMD%20RX%209070%20XT%20(gfx1201)-ED1C24)](HARDWARE.md)
[![Backend](https://img.shields.io/badge/Backend-Native%20HIP%20%2F%20ROCm%207.2-blue)](BENCHMARKS.md)
[![OS](https://img.shields.io/badge/OS-Windows%2011%20x64-0078D6)](HARDWARE.md)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**SQUID9070** is a hardware-specialized, zero-bloat C++20/HIP single-user (`c=1`) LLM inference engine and kernel research project engineered specifically for the **AMD Radeon RX 9070 XT** (**RDNA 4 / `gfx1201`**, 16 GiB GDDR6, 32 WGPs / 64 CUs, Wave32, 64 MiB L3 Infinity Cache) on **native Windows 11 + ROCm 7.2**.

Inspired by the hardware-first, roofline-driven methodology of [`squid5090`](https://github.com/tensorfish/squid5090), SQUID9070 does **not** port NVIDIA CUDA assumptions to AMD. Every kernel, memory layout, and execution graph was derived from direct `gfx1201` microbenchmarks (`627.85 GB/s` sustained GDDR6, `3.79 TB/s` L3 Infinity Cache), AMDGPU ISA inspection (**0 VGPR scratch spills across every kernel**), and root-cause analysis of Windows 11 WDDM + ROCm 7.2 behavior.

---

## Headline Benchmarks (AMD RX 9070 XT, Windows 11, ROCm 7.2, `c=1`)

> **Transparency rule:** Pure `B=1` autoregressive decode and lossless speculative decode (`--mtp` / `--lookup`) are always reported separately. All speculative modes verify against the exact target model (`temp=0`) with full GDN recurrent-state rollback.

### 1. Pure `B=1` Single-User Decode (No Speculation, 100% Dedicated VRAM)

| Model (Arch, Size) | Stock `llama.cpp` HIP (`b10975`) | Patched `ggml-hip` ([PR Patch](patches/)) | Stock `llama.cpp` Vulkan (`b12110`) | **SQUID9070 Native (`squid9070.exe`)** | Speedup vs HIP / VK | % of Roofline | Logit Parity (`248K` vocab) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`KAT-Coder 35B-A3B`** `dynamic-v2` (`qwen35moe`, `11.90 GiB`) | `84.91 t/s` | `90.46 t/s` | `102.41 t/s` | **`174.91 t/s`** (`2K f16`)<br>**`171.81 t/s`** (`8K q8_0`)<br>**`169.37 t/s`** (`32K q4_0`) | **`2.06×`** / **`1.71×`** | `55.6%` (`314.5 t/s` ceil) | `cos=0.998666`, Top-1 exact |
| **`KAT-Coder 35B-A3B`** `I-Mini` (`qwen35moe`, `12.54 GiB`) | `76.83 t/s` | `79.36 t/s` | `87.14 t/s` | **`154.02 t/s`** (100% VRAM)<br>**`160.83 t/s`** (`--host-embd`) | **`2.00×`** / **`1.77×`**<br>**`2.09×`** / **`1.85×`** | `42.7%` (`376.6 t/s` ceil)* | `cos=0.9985+`, Top-1 exact |
| **`Qwen3.8-27B`** `IQ3_S-mtp` (`qwen35`, `11.29 GiB`) | `26.88 t/s`<br>(`29.20` no-graph) | **`37.97 t/s`**<br>(`pp512: 1,241`) | `35.56 t/s` | **`42.93 t/s`** (`4K f16`)<br>**`30.95 t/s`** (`16K q8_0`)<br>**`27.20 t/s`** (`32K q4_0`) | **`1.60×`** / **`1.21×`** | **`80.1%`** (`53.6 t/s` ceil) | `KL=0.0000129`, `16/16` top-16 |
| **`RedSage-Qwen3-8B`** `Q8_0` (`qwen3`, `8.11 GiB`) | `60.40 t/s` | — | `66.50 t/s` | **`68.01 t/s`** (`pos=0`)<br>`pp512: 3,487.7 t/s` | **`1.13×`** / **`1.02×`** | **`87.1%`** (`78.1 t/s` ceil) | `cos=0.999982`, 32/32 exact |

*\*`KAT-Coder I-Mini` (`12.54 GiB` weights → `12.95 GiB` DXGI) crosses the `~12.4 GiB` Windows 11 desktop WDDM tail-eviction cliff, whereas `dynamic-v2` (`11.90 GiB` → `12.33 GiB`) stays 100% resident with 0% eviction.*

### 2. Lossless Speculative Decode (`temp=0`, Exact Target Model + Exact GDN State Rollback)

| Model & Mode | Workload | Accepted / Pass | **Net Throughput** | Speedup vs Stock HIP | Speedup vs Vulkan | Exactness |
|---|---|---:|---:|---:|---:|---|
| **`KAT-Coder dynamic-v2`** `--lookup --draft-k 7` | Python Bug-Fix Editing (220 tok) | `5.95 tok/pass` (`75.8%`) | **`406.70 t/s`** | **`4.79×`** | **`3.97×`** | 100% exact verify + `0.85 ms` L3 GDN rollback |
| **`KAT-Coder dynamic-v2`** `--lookup --draft-k 5` | Python Refactoring (220 tok) | `2.78 tok/pass` (`58.1%`) | **`310.51 t/s`** | **`3.66×`** | **`3.03×`** | 100% exact verify + `0.85 ms` L3 GDN rollback |
| **`Qwen3.8-27B IQ3_S-mtp`** `--mtp --draft-k 3` | Code (Python binary search) | `3.56 tok/pass` (`85.0%`) | **`70.47 t/s`** | **`2.62×`** | **`1.98×`** | **100% bit-exact** vs standard greedy |
| **`Qwen3.8-27B IQ3_S-mtp`** `--mtp --draft-k 3` | Reasoning (algebra) | `3.20 tok/pass` (`77.6%`) | **`63.90 t/s`** | **`2.38×`** | **`1.80×`** | **100% bit-exact** vs standard greedy |
| **`Qwen3.8-27B IQ3_S-mtp`** `--mtp --draft-k 2` | Prose (technical essay) | `2.23 tok/pass` (`61.2%`) | **`46.90 t/s`** | **`1.74×`** | **`1.32×`** | **100% bit-exact** vs standard greedy |

---

## Key RDNA 4 (`gfx1201`) & Windows 11 WDDM Engineering Discoveries

1. **The Single-`hipMalloc` Windows WDDM Residency Law (`unified_arena_`):**
   - On Windows 11 + ROCm 7.2, allocating weights and runtime/KV buffers across multiple `hipMalloc` calls triggers silent WDDM residency demotion on secondary allocations.
   - Measured monotonically on `Qwen3.8-27B`: `10 slabs` (`12.68 t/s`) → `3 slabs` (`30.76 t/s`) → `2 slabs` (`26.83 t/s`, GDN `12.22 ms`) → **1 single `unified_arena_` `hipMalloc`** (**`42.93 t/s`**, GDN **`0.31 ms`**, a **`39.4×`** kernel speedup). `lm_head` hits **`611–613 GB/s` (`97.6%` of sustained GDDR6)**.
2. **The `~12.4 GiB` Windows 11 Desktop Tail Eviction Cliff:**
   - Even when `DXGI Local Budget` reports `13.67 GiB`, allocations exceeding `~12.4 GiB` under an active desktop cause WDDM to evict the tail end of the arena over PCIe.
   - Direct layer-0 vs layer-39 profiling proved `APEX-dynamic-v2` (`12.33 GiB` DXGI) runs `blk.0 = 0.045 ms` / `blk.39 = 0.044 ms` (**0% eviction**), while `APEX-I-Mini` (`12.95 GiB` DXGI) hits `blk.39 = 0.454 ms` (**10.1× tail eviction**).
3. **Zero-Bubble Pipelined `hipGraph` Execution on Windows WDDM:**
   - Per-token `hipStreamSynchronize` creates WDDM wakeup bubbles, while raw `hipGraphLaunch` queues in the user-mode PAL command buffer without flushing to hardware until poked.
   - Issuing `(void)hipStreamQuery(stream)` immediately after `hipGraphLaunch` and polling a mapped pinned sequence ring (`hipHostMallocMapped` + `_mm_pause()`) sustains `5.717 ms/token` (`174.91 t/s`) with sub-30 µs jitter (`p50=5.717 ms, p95=5.746 ms`).
4. **Universal Pure-Register SWAR + Coalesced `float4` GDN Patches for `llama.cpp` ([`patches/`](patches/)):**
   - Rebased against **`llama.cpp` `b11829` (`184f65360`)** (after upstream already merged SWAR `__vsub4`/`__vcmpne4` and `gdn_cols_per_warp=4`) and verified across **6 AMD targets (`gfx1201`, `gfx1200`, `gfx1151` Strix Halo, `gfx1100`, `gfx1030`, `gfx942`)** with **0 VGPR scratch spills**:
   - **PR #1 (`pr1_hip_iq_swar_b11829.patch`):** Pure-register SWAR carry-free negation for all 5 GGML `IQ2_*`/`IQ3_*` formats + SWAR `__vcmpeq4` — **0 extra VMEM loads**, **`-22.4%` VALU** on RDNA 4 & Strix Halo (`-24.7%` on CDNA 3), **`+22.63%`** on `IQ3_S` (`313.7 → 384.7 GB/s`) & **`+19.76%`** on `IQ2_XXS`, **100% bit-exact** (exhaustively verified across `2,228,224` GPU grid×sign combinations).
   - **PR #2 (`pr2_hip_gdn_float4_b11829.patch`):** Universal coalesced 128-bit `float4` loads/stores in `gated_delta_net.cu` (`rows_per_lane % 4 == 0 && S_v >= 64`) — cuts `load_b32` from `51 → 3` (`-94.1%` on RDNA 4, `52 → 4` on Strix Halo `gfx1151`), **`+14.4%` to `+31.6%`** on prefill (`NT=64`) and **`+1.3%` to `+4.0%`** on decode (`NT=1`), `NMSE = 1.22e-14`.
5. **Hoisted `B=2..8` Batched Verify + `0.85 ms` L3-Cached GDN Rollback:**
   - For MoE (`qwen35moe`) speculative decoding (`--lookup`), weights are unpacked once per super-block and multiplied against `B=2..8` Q8_1 token vectors in registers. GDN recurrent states (`30 layers × 16 × 128 × 128 × 4B = 30 MiB`) fit inside RDNA 4's **64 MiB L3 Infinity Cache**, rolling back in `~0.85 ms` (`>3.5 TB/s` L3 bandwidth).
6. **Zero ISA VGPR Scratch Spills (`private_segment_fixed_size: 0`):**
   - Verified automatically on every build (`-CheckIsa`) across all 3 `.hip` kernel units (`qwen3_kernels.hip`, `qwen35_kernels.hip`, `qwen35moe_kernels.hip`).
7. **Transparent Negative Results (Reverted Experiments Logged in [`EXPERIMENTS.md`](EXPERIMENTS.md)):**
   - `K1-LDS` (caching `iq3s_grid` in LDS): random per-lane bank conflicts (`-11%`) → reverted.
   - `D2a` (`MMVQ_PARAMETERS_RDNA4` `nwarps=4` on `Q3_K`): hurt small-row MoE occupancy (`-8.6%`) → reverted.
   - `G3-W4` (4-way `shexp_f32` with per-WG LDS quant in MoE `down`): hurt occupancy (`-6.3%`) → reverted (kept FP16 router `-40 MiB` VRAM).
   - `G3-W5` (RDNA 4 `TH_LOAD_NT` non-temporal loads on quantized weights): bypassed L0/L1 reuse of shared `hmask`/`qh`/`qs` across `sb=0..7` (`-9.6%`) → reverted.

---

## Supported Architectures & Features

- **`qwen3`** (Dense Transformer, e.g., `RedSage-Qwen3-8B Q8_0`) — 16B SoA Q8_0 repacking, fused QKV / SwiGLU / QK-RoPE, GQA FlashDecoding, rocBLAS FP16 prefill.
- **`qwen35`** (Hybrid GDN + Full-Attention Dense, e.g., `Qwen3.8-27B IQ3_S-mtp`) — 12 native quant formats (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ4_XS`, `IQ4_NL`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`), built-in `blk.64` **lossless MTP speculative decoding**, FP16 / Q8_0 / Q4_0 KV cache (100% NIAH recall at 4K), up to 128K context without OOM.
- **`qwen35moe`** (256-Expert Top-8 MoE + Shared Expert + Hybrid GDN/Full-Attn, e.g., `KAT-Coder 35B-A3B`) — mega-fused `norm+router+shexp_gate+Q8_1`, zero-loop `K=512` `down+weighted_add`, pipelined `hipGraph`, FP16 router, hoisted `B=2..8` Prompt Lookup (`--lookup --draft-k 5..7`), optional `--host-embd` for >12.4 GiB models.
- **OpenAI-Compatible HTTP/SSE Server (`serve`)** — `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health` via native Winsock2 (`src/http_server.hpp`), zero external library dependencies beyond ROCm 7.2 (`amdhip64_7.dll`, `rocblas.dll`) + Windows SDK (`dxgi`, `ws2_32`).

---

## Requirements & Build (Windows 11)

### Prerequisites
- **GPU:** AMD Radeon RX 9070 XT (RDNA 4, `gfx1201`) — or other `gfx1201` RDNA 4 GPU.
- **OS:** Windows 11 x64 with AMD Adrenalin driver supporting ROCm 7.2.
- **SDK:** AMD ROCm 7.2 HIP SDK (default `C:\Program Files\AMD\ROCm\7.2`, overridable via `$env:ROCM_PATH` or `-RocmPath`).
- **Host Compiler:** MSVC Build Tools (VS 2022+) for host C++20 linking.
- **Python 3.10+ & NumPy** (optional, for automated ISA checks and regression test suite).

> **Windows Path & DLL Tip:** Avoid placing the repo in a directory path containing `;` (Windows `LdrpSearchPath` uses `;` as a delimiter and will fall through to `System32\amdhip64_7.dll`). `scripts/build_all.ps1` automatically resolves 8.3 short paths, and you should colocate ROCm 7.2's `amdhip64_7.dll` and `rocblas.dll` (plus `rocblas/library/` for FP16 prefill) next to `bin\squid9070.exe`.

### Build in One Command
```powershell
# Compile squid9070.exe + vram_probe.exe and verify 0 gfx1201 ISA VGPR scratch spills
.\scripts\build_all.ps1 -CheckIsa
```

---

## Usage Examples

### 1. Pure `B=1` Benchmark & Generation (`KAT-Coder 35B-A3B` / `Qwen3.8-27B` / `Qwen3-8B`)
```powershell
# KAT-Coder 35B-A3B dynamic-v2 — 171.8 t/s @ 8K Q8_0 KV (0 WDDM spill)
.\bin\squid9070.exe bench -m path\to\KAT-Coder-V2.5-Dev-APEX-dynamic-v2.gguf -c 8192 --kv-type q8_0 -p 512 -n 128 -r 6

# KAT-Coder 35B-A3B dynamic-v2 — 169.4 t/s @ 32K Q4_0 KV (0 WDDM spill)
.\bin\squid9070.exe bench -m path\to\KAT-Coder-V2.5-Dev-APEX-dynamic-v2.gguf -c 32768 --kv-type q4_0 -p 512 -n 128 -r 6

# Qwen3.8-27B IQ3_S-mtp — 42.9 t/s B=1 (80.1% of GDDR6 roofline)
.\bin\squid9070.exe bench -m path\to\Huihui-Qwen3.8-27B-abliterated-GSQ-RCO-IQ3_S-mtp.gguf -c 4096 --kv-type f16 -p 512 -n 128 -r 6
```

### 2. Lossless Speculative Decoding (`--lookup` for Code Editing / `--mtp` for Built-in MTP Head)
```powershell
# KAT-Coder 35B-A3B + Hoisted B=2..8 Prompt Lookup (310–406 t/s on code refactor/edit)
.\bin\squid9070.exe generate -m path\to\KAT-Coder-V2.5-Dev-APEX-dynamic-v2.gguf -c 8192 --kv-type q8_0 --lookup --draft-k 7 -f benchmarks\prompt_bugfix.txt -n 220 --temp 0

# Qwen3.8-27B IQ3_S-mtp + Lossless Built-in blk.64 MTP (63.9–70.5 t/s, 100% bit-exact greedy)
.\bin\squid9070.exe generate -m path\to\Huihui-Qwen3.8-27B-abliterated-GSQ-RCO-IQ3_S-mtp.gguf -c 4096 --kv-type f16 --chat --no-think --mtp --draft-k 3 --draft-vocab 32768 --lookup -p "Write a Python binary search with unit tests." -n 256 --temp 0
```

### 3. OpenAI-Compatible Local Server
```powershell
.\bin\squid9070.exe serve -m path\to\KAT-Coder-V2.5-Dev-APEX-dynamic-v2.gguf -c 8192 --kv-type q8_0 --host 127.0.0.1 --port 8080
```

### 4. Automated Verification Suite
```powershell
$env:SQUID9070_MODEL_8B  = "path\to\RedSage-Qwen3-8B-Ins.Q8_0.gguf"
$env:SQUID9070_MODEL_27B = "path\to\Huihui-Qwen3.8-27B-abliterated-GSQ-RCO-IQ3_S-mtp.gguf"
$env:SQUID9070_MODEL_KAT = "path\to\KAT-Coder-V2.5-Dev-APEX-dynamic-v2.gguf"
python tests\run_all_tests.py
```

---

## Repository Structure & Documentation Index

| Path | Description |
|---|---|
| [`src/`](src/) | C++20/HIP runtime: `main.cpp`, `gguf.hpp`, `tokenizer.hpp`, `vram_arena.hpp`, `http_server.hpp`, `engine_qwen3.hpp`, `engine_qwen35.hpp`, `engine_qwen35moe.hpp` |
| [`kernels/hip/`](kernels/hip/) | Native `gfx1201` Wave32 HIP kernels (`qwen3_kernels.hip`, `qwen35_kernels.hip`, `qwen35moe_kernels.hip`, `quant_tables.cuh`, `gemv_gfx1201_lab.hip`) |
| [`patches/`](patches/) | Standalone upstream `llama.cpp` PR patch (`llama_cpp_rdna4_d1_d3.patch`, `+41.3%` on `Qwen3.8-27B`) + instructions |
| [`HARDWARE.md`](HARDWARE.md) | Phase A RX 9070 XT (`gfx1201`) measured ceilings: GDDR6/L3/L2/LDS BW, FP16/FP8/INT8/INT4 WMMA TFLOPS, WDDM analysis |
| [`THEORY.md`](THEORY.md) | Phase B roofline calculations, active bytes/token, KV cache budgets, and decode ceilings per model |
| [`BENCHMARKS.md`](BENCHMARKS.md) | Full reproducible benchmark tables, context-depth sweeps, and async per-operator GPU profiles |
| [`EXPERIMENTS.md`](EXPERIMENTS.md) | Complete optimization ledger including all kept wins and reverted negative experiments |
| [`QUALITY.md`](QUALITY.md) | Logit cosine/KL parity tables, 100% bit-exact MTP proofs, 4K NIAH retrieval, and 0-spill ISA checks |
| [`configs/best-config.json`](configs/best-config.json) | Machine-readable winning configurations and verified metrics |
| [`ledger.jsonl`](ledger.jsonl) | Structured append-only experiment log |

---

## License

MIT License — see [`LICENSE`](LICENSE).
