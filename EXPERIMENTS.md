# SQUID9070 — Experiment Log & Engineering Analysis (`EXPERIMENTS.md`)

All experiments follow the `inference-optimisation-skill` methodology: single-lever isolation, theoretical ceilings first, Control-Candidate-Control (`C1 -> Candidate -> C2`) validation, >= 6 reps where applicable, bit-level or cosine logit parity checks, and full logging of negative/reverted experiments.

---

## 1. Kernel Lab Microbenchmarks (`kernels/hip/gemv_gfx1201_lab.hip`, `N=65536, K=5120`, GDDR6-resident)

| Exp ID | Target Quant | Hypothesis / Lever | Measured Time | Effective BW | % of `627.85 GB/s` | Speedup vs Stock | Parity (`max_diff`) | Verdict |
|--------|--------------|--------------------|--------------:|-------------:|-------------------:|-----------------:|--------------------:|---------|
| **K1-base** | `IQ3_S` (`30.1%` of 27B) | `llama.cpp`-style packed + scalar `__vcmpne4`/`__vsub4` | `0.727 ms` | `198.30 GB/s` | `31.6%` | `1.00×` | ref | Baseline |
| **K1-lut** | `IQ3_S` | Zero-repack + 16-entry `c_sign_mask[16]` L0 LUT (drop-in `ggml-hip` patch) | `0.342 ms` | **`421.70 GB/s`** | `67.2%` | **`2.13×`** | `0.0` | **KEEP** |
| **K1-lds** | `IQ3_S` | Cache 2 KiB `iq3s_grid[512]` in LDS | `0.386 ms` | `373.4 GB/s` | `59.5%` | `0.92×` vs K1-lut | `0.0` | **REVERT** (random per-lane LDS bank conflicts + `__syncthreads`) |
| **K1-soa** | `IQ3_S` | Repacked 16B-aligned SoA + L0 `__constant__` grid (256 thr) | `0.313 ms` | **`460.34 GB/s`** | `73.3%` | **`2.32×`** | `0.0` | **KEEP** |
| **K1-ilp2** | `IQ3_S` | Repacked 16B-aligned SoA + **2-row/wave ILP** (`B=1`) | **`0.263 ms`** | **`548.21 GB/s`** | **`87.3%`** | **`2.76×`** | `0.0` | **KEEP** |
| **K1-spec4** | `IQ3_S` | Speculative batched verification `B=4` (16B SoA) | `0.402 ms` | `1.53×` of `B=1` for 4 tok | — | **`2.61×` tok/ms** | `0.0` | **KEEP** (confirms MTP batch-4 verify headroom!) |
| **K2-base** | `IQ4_XS` (`25.0%` of 27B) | Packed 136B raw super-blocks | `0.323 ms` | `551.03 GB/s` | `87.8%` | `1.00×` | ref | Baseline |
| **K2-soa** | `IQ4_XS` | Repacked 16B-aligned SoA (`0B` VRAM bloat!) | **`0.302 ms`** | **`588.89 GB/s`** | **`93.8%`** | **`1.07×`** | `0.0` | **KEEP** |
| **K3-dot4** | `Q8_0` (`100%` of 8B) | Wave32 `v_dot4_i32_iu8` (`B=1/2/4/8/16`) vs RDNA 4 INT8 WMMA | `0.590/0.592/0.593/0.603/1.287 ms` | **`604.5 GB/s`** (`B=1`) | **`96.3%`** | **`5.10×`** vs WMMA at `B=1` | `1.67e-6` | **KEEP** (use Wave32 dot4 for `B<=8`, WMMA/rocBLAS for `B>=16`) |

---

## 2. Phase D — `llama.cpp` HIP (`ggml-hip.dll`, `gfx1201`) Optimization Loop

### Experiment D0 — Disable Windows WDDM HIP Graphs (`GGML_HIP_DISABLE_GRAPHS=1`)
- **Hypothesis:** Phase A microbenchmarks showed Windows 11 WDDM HIP Graph replay is `1.01×` vs eager dispatch (`6.18` vs `6.24 µs/kernel`), while graph capture/update overhead and synchronization barriers hurt dynamic graphs on `qwen35`.
- **Result (`Qwen3.8-27B IQ3_S-mtp`, 6 reps):**
  - `tg128`: `26.88 ± 0.35 t/s` -> **`28.25 ± 0.59 t/s` (`+5.1%`)**
  - `pp512`: `1061.07 t/s` -> **`1111.92 t/s` (`+4.8%`)**
- **Verdict:** **KEEP** (`GGML_HIP_DISABLE_GRAPHS=1` default for Windows 11 WDDM).

### Experiment D1 — Eliminate Scalar `__vcmpne4`/`__vsub4` + 64B L0 Sign LUT (`vendors/hip.h`, `vecdotq.cuh`, `mmq-load-tiles.cuh`)
- **Root Cause (Measured by `SQUID_PROFILE_OPS=1`):** On `Qwen3.8-27B`, `IQ3_S` (`153–183 GB/s`), `IQ3_XXS` (`104–150 GB/s`), `IQ2_S` (`127–136 GB/s`), `IQ2_XS` (`102–122 GB/s`), and `IQ2_XXS` (`134 GB/s`) accounted for **56.5% of model weights and >70% of decode latency** because `vendors/hip.h` emulated `__vcmpne4` and `__vsub4` with 4-iteration scalar loops + saturating subtraction. We mathematically proved all 5 GGML IQ2/IQ3 grids have `min_byte >= 1` (`1, 4, 8, 8, 8`), enabling exact 2-instruction carry-free negation `(grid ^ m) + (m & 0x01010101u)` via a 64-byte L0 constant table `ggml_hip_sign_mask16[16]`, plus exact 5/6-instruction SWAR `__vsub4`/`__vcmpne4` globally.
- **Control-Candidate-Control Result (`Huihui-Qwen3.8-27B-abliterated-GSQ-RCO-IQ3_S-mtp.gguf`, 6 reps, `fa=1`):**
  - **C1 (Stock HIP, no-graphs):** `pp512 = 1107.43 ± 27.74 t/s`, **`tg128 = 28.61 ± 0.03 t/s`**
  - **Candidate D1 (no-graphs):** **`pp512 = 1199.96 ± 26.00 t/s` (`+8.4%`)**, **`tg128 = 37.12 ± 0.15 t/s` (`+29.7%` vs C1, `+38.1%` vs stock graphs-ON `26.88 t/s`, `+4.4%` FASTER THAN VULKAN `35.56 t/s`!!)**
  - **Candidate D1 (graphs ON):** **`pp512 = 1203.01 ± 15.74 t/s`**, **`tg128 = 37.06 ± 0.15 t/s`**
  - **C2 (Stock HIP, no-graphs):** `pp512 = 1105.33 ± 16.35 t/s`, `tg128 = 28.48 ± 0.09 t/s` (`0.45%` drift)
  - **`KAT-Coder 35B-A3B` (`qwen35moe`):** `pp512` jumped **`608.42 -> 793.04 ± 23.41 t/s` (`+30.3%`)**!
- **Numerical Parity (`llama_parity_probe.exe`, all 248,320 float32 logits + 32 greedy tokens):**
  - **`cos_sim = 1.0000000000`**, **`max_abs_diff = 0.00000000`**, **`mae = 0.00000000`**, **32/32 bit-identical tokens!**
- **Verdict:** **KEEP** (Massive, zero-drift, bit-exact win!).

### Experiment D2a — Unlock `MMVQ_PARAMETERS_RDNA4` `nwarps = 4` for `IQ3_*`, `IQ2_*`, `Q3_K`, `IQ1_*` (`mmvq.cu`)
- **Result (Clean Dedicated VRAM, 6 reps):** Regressed `Qwen3.8-27B` `tg128` (`37.12 -> 36.80 t/s`, `-0.9%`) and regressed `KAT-Coder 35B-A3B` (`Q3_K` MoE!) `tg128` (`76.83 -> 70.19 t/s`, `-8.6%`) because spending 4 waves/row on small MoE expert matrices (`N=512..2048`) reduces row-level occupancy.
- **Verdict:** **REVERTED** (clean negative result logged per methodology).

### Experiment D3 — Vectorized `float4` Coalesced GDN Recurrence (`gated_delta_net.cu`)
- **Hypothesis:** Replace strided scalar loads `curr_state[r * 32 + lane]` (4 separate 32-bit loads/thread) with coalesced 128-bit `float4` loads/stores + `fmaf` for `S_v == 128` on RDNA 4 Wave32.
- **Result (Combined D1 + D3, D2a reverted, clean dedicated VRAM, 6 reps):**
  - `Qwen3.8-27B`: **`pp512 = 1240.75 ± 14.89 t/s` (`+10.0%` vs clean stock `1128.23`, `+39.4%` vs Vulkan)**, **`tg128 = 37.97 ± 0.06 t/s` (`+41.3%` vs stock graphs ON `26.88`, `+30.0%` vs clean stock `29.20`, `+6.8%` faster than Vulkan `35.56`!)**
  - `KAT-Coder 35B-A3B`: **`tg128 = 79.36 ± 0.93 t/s` (`+3.3%` vs clean stock `76.83`, `+8.6%` vs stock graphs ON `73.10`)**!
- **Verdict:** **KEEP**.

---

## 3. Phase G — Dedicated Native C++20/HIP Runtime (`squid9070.exe`) Optimization Loop

### Milestone G1 — `RedSage-Qwen3-8B-Ins.Q8_0.gguf` (`qwen3`, 8.11 GiB, `78.1 t/s` ceiling)
| Exp ID | Change | `pp512` (t/s) | `tg128` @ `pos=512` | `tg128` @ `pos=0` | ITL p50 / p95 | Parity vs `llama.cpp` | Verdict |
|--------|--------|--------------:|--------------------:|------------------:|--------------:|-----------------------|---------|
| *Ref HIP* | Stock `llama.cpp` HIP (`b10975`) | `3697.57` | — | `60.42 t/s` (`77.4%`) | — | ref | Baseline |
| *Ref VK* | Stock `llama.cpp` Vulkan (`b12110`) | `3211.13` | — | `66.50 t/s` (`85.1%`) | `15.06 ms` | ref | Baseline |
| **G1-0** | Initial `squid9070.exe` (16B SoA Q8_0, static 2-arena, fused QKV/SwiGLU/QK-RoPE, 1-wave FlashDecode) | `3366.16` | `58.22 t/s` | — | `17.18 / 17.40 ms` | **100% exact (22/22 tok, 32/32 greedy)** | Baseline |
| **G1-A** | GQA-grouped FlashDecoding (`dim3(32, 4)`), native 1-cycle RDNA 4 `exp2f`, `n_splits=16`, + `hipblaslt` mapping fix | `3485.54` | `62.97 t/s` (`+8.2%`) | — | `15.87 / 16.00 ms` | 100% exact | **KEEP** |
| **G1-B** | 2-row/wave ILP GEMV (`ffn_down` `+14.2%`, `lm_head` `619.2 GB/s`) + 128-thr `ffn_gu_swiglu` (regressed `-0.45 ms`) | `3488.00` | `62.77 t/s` | — | `15.92 / 16.05 ms` | 100% exact | **PARTIAL** (keep 2-row ILP, revert 128-thr FFN) |
| **G1-C** | Contiguous `[n_kv_heads, max_ctx, 128]` KV layout + `n_splits=32` + split-loop 512-thr `ffn_gu_swiglu` (`602.0 GB/s`, `-1.17 ms`!) + `exp2f` RoPE | **`3487.69`** | **`65.97 t/s`** (`60.72` @ 4K!) | **`68.01 t/s`** (**`87.1%`** ceiling!) | **`14.72 / 14.94 ms`** | **100% exact** | **KEEP (+12.6% vs stock HIP, +2.3% vs Vulkan!)** |

### Milestone G2 — `Huihui-Qwen3.8-27B-abliterated-GSQ-RCO-IQ3_S-mtp.gguf` (`qwen35`, 11.29 GiB, `53.6 t/s` ceiling)
| Exp ID | Change | `pp512` (t/s) | `tg128` B=1 (t/s) | `gdn_recur(48L)` | `gdn_ab(48L)` | MTP Code `K=3` | MTP Reasoning `K=3` | MTP Prose `K=2` | Verdict |
|--------|--------|--------------:|------------------:|-----------------:|--------------:|---------------:|--------------------:|----------------:|---------|
| *Ref HIP* | Stock `llama.cpp` HIP (`b10975`, graphs ON / OFF) | `1061 / 1128` | `26.88 / 29.20` | — | — | — | — | — | Baseline |
| *Ref VK* | Stock `llama.cpp` Vulkan (`b12110`) | `890.26` | `35.56` | — | — | — | — | — | Reference |
| **G2-0** | Initial 2-arena (`weight` 1st, `runtime` 2nd) + mixed `f16->f32` `rocBLAS` | `46.73` | `26.83` (`25.49` @ 512) | `12.22 ms` (WDDM!) | `2.77 ms` | `57.05 t/s` | `50.91 t/s` | `35.95 t/s` | Baseline (`runtime_arena` hit WDDM slow path; `rocBLAS` mixed-f32 fallback) |
| **G2-A** | `runtime` 1st + 2 weight arenas + FP16 Tensile `rocBLAS` + fused 96-WG BF16 AB | `690.10` (`14.8×`!) | `30.76` | **`0.76 ms` (`16×`!)** | **`0.16 ms` (`17×`!)** | `39.82 t/s` | `37.26 t/s` | `33.78 t/s` | **Diagnostic** (proved 3rd `hipMalloc` `weight_b` + `blk.64` demoted by WDDM!) |
| **G2-A9** | 10 `hipMalloc` slabs (`runtime` + 9 × `~1.3 GiB` weight slabs) | `371.68` | `12.68` | **`0.65 ms`** | `0.22 ms` | `24.35 t/s` | `23.84 t/s` | `16.13 t/s` | **REVERT** (proved monotonically that Windows WDDM ROCm 7.2 demotes secondary `hipMalloc`s!) |
| **G2-U1** | **SINGLE unified `hipMalloc` (`unified_arena_` = `11.64 GiB`)** | `404.66` (`CHUNK=128`) | **`42.32`** (`41.49` @ 512; `43.38` GPU) | **`0.31 ms` (`39.4×`!)** | **`0.11 ms` (`25.2×`!)** | **`70.28 t/s`** | **`63.74 t/s`** | **`46.90 t/s`** | **KEEP (MASSIVE WDDM BREAKTHROUGH!)** |
| **G2-B/C** | Hoist `Q4_K`/`IQ2_*` weight unpack out of `B_TOK` loop + `CHUNK=256` (`0` ISA spills) | **`696.45`** (`+72%`!) | **`42.93`** `[42.32–43.05]` (**`80.1%`** ceiling!) | **`0.31 ms`** | **`0.11 ms`** | **`70.47 t/s`** (`2.62×` HIP!) | **`63.90 t/s`** (`2.38×` HIP!) | `45.41–46.90 t/s` (`1.74×` HIP!) | **KEEP (FINAL CHAMPION!)** |

- **Exact Parity (`EXACT15`, 248,320 float32 logits):** `FP16` `KL = 0.0000129`, `Q8_1 DEC` `KL = 0.0000055`, `Q8_0 KV` `KL = 0.0000286`, `Q4_0 KV` `KL = 0.0001278`, **16/16 top-16 across all four**, **100% bit-exact greedy match across 39 GDN rollbacks**, **100% 4K NIAH recall** across `f16`/`q8_0`/`q4_0`.

### Milestone G3 — `KAT-Coder` (`qwen35moe` 35B-A3B, 256 Experts / Top-8 + Shared Expert, 30 GDN + 10 Full-Attn)
| Exp ID | Change | `APEX-dynamic-v2` `tg128` (`314.5` ceil) | `APEX-I-Mini` `tg128` (`376.6` ceil) | Coding `--lookup` Net t/s | Parity (`248,320` logits) | Verdict |
|--------|--------|-----------------------------------------:|-------------------------------------:|--------------------------:|---------------------------|---------|
| *Ref HIP* | Stock `llama.cpp` HIP (`b10975`, no-graphs) | `84.91 ± 3.52` | `76.83 ± 0.95` | — | Reference | Baseline |
| *Ref VK* | Stock `llama.cpp` Vulkan (`b12110`) | `102.41 ± 3.66` | `87.14` | — | Reference | Reference |
| **G3-W1** | Initial native `Qwen35MoeEngine` (1-`hipMalloc` `unified_arena_`, 9 quant types, 4-launch MoE, zero-loop `K=512` down+add, `0` ISA spills) | **`168.56`** (`5.93 ms` no-graph) / `165.88` (graph) | **`141.36`** (`7.07 ms` no-graph) / `137.07` (graph) | — | `cos=0.998542`, `top1=220`, `15/16` | **KEEP (`+98.5%` vs HIP!)** |
| **G3-W2** | Fused GDN `QKV+Gate+AB` (-60L) + FA `Q+K+V` (-20L) + Fused GDN `Conv+L2` & `Recur+Norm+Q8` (-60L) + 65-WG router + `by=0` shared expert first | **`169.25`** (graph) / `166.56` (no-graph) | **`143.59`** (graph) / `141.55` (no-graph) | — | `cos=0.998195`, `top1=220` | **KEEP** (proved `APEX-I-Mini` tail `blk.39` 10.1× WDDM eviction `>12.4 GiB`!) |
| **G3-W3** | **Zero-bubble GPU-pipelined `hipGraph`** (pinned mapped ring + `hipStreamQuery` kick) + **fused `post_attn_norm+router+shexp_gate+Q8_1`** (-40L) + `--host-embd` | **`174.91`** (`5.717 ms`, `100%` VRAM, **0 spill!**) | **`154.02`** (100% VRAM) / **`160.83`** (`--host-embd`) | — | `cos=0.9985+`, `top1=220` | **KEEP (BEST RAW B=1!)** |
| **G3-W4** | FP16 Router (`-40 MiB` VRAM, 2× BW) + 4-way `shexp_f32` split with LDS quant in `down` | `163.86` (`-6.3%` regress!) | `157.20` | `289.57` (`K=3` refactor) | **`cos=0.998666`** | **PARTIAL REVERT** (keep FP16 router `-40 MiB`; revert `shexp_f32` LDS quant) |
| **G3-W5** | RDNA 4 `TH_LOAD_NT` (`__builtin_nontemporal_load`, 426 loads) on weight reads | `158.05` (`-9.6%` regress!) | `154.57` | `280.84` (`K=7` refactor) | Verified | **REVERT** (bypassed L0/L1 reuse of shared `hmask`/`qh`/`qs` across `sb=0..7`!) |
| **G3-W6** | Cached `memcpy` loads + FP16 Router (`-40 MiB`) + **Hoisted `B=2..8` Batched Dense GEMV** for `--lookup` up to `K=7` (`0` ISA spills, `0` warnings) | **`171.81`** (`8K q8_0`) / **`169.37`** (`32K q4_0`, 100% VRAM!) | **`159.20`** (`--host-embd`) | **`310.51`** (refactor `K=5`) / **`406.70`** (bug-fix `K=7`, `5.95 tok/pass`!) | **`cos=0.998666`**, `top1=220`, `15/16` | **KEEP (FINAL CHAMPION: `4.79×` HIP on code edit!)** |
