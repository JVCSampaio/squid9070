# Upstream-Ready `llama.cpp` HIP Patches (Universal AMD RDNA 2/3/3.5 Strix Halo/4 & CDNA)

This directory contains **two independent, clean, upstream-ready patches** rebased against **`llama.cpp` `b11829` (`184f65360`)** — where upstream had already merged SWAR `__vsub4`/`__vcmpne4` and `gdn_cols_per_warp = 4` — plus the historical `b10975` combined patch for archival reproducibility.

None of the techniques below are tied to Qwen or to `gfx1201`:
- **Pure-register SWAR + carry-free negation** accelerates **any GGUF model** using `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, or `IQ3_S` across **every AMD HIP target** (`gfx1201`, `gfx1200`, `gfx1151` Strix Halo, `gfx1100`, `gfx1030`, `gfx942`), on both Linux and Windows, with **zero VMEM / cache pressure** and **zero `__constant__` symbols**.
- **Vectorized 128-bit `float4` coalesced GDN recurrence** accelerates **any Gated Delta Net model** across every Wave32 (RDNA) and Wave64 (CDNA) GPU where `rows_per_lane % 4 == 0 && S_v >= 64`.

---

## PR #1 — Pure-Register SWAR Carry-Free Sign Negation for `IQ2_*`/`IQ3_*` + SWAR `__vcmpeq4`

- **Patch file:** [`pr1_hip_iq_swar_b11829.patch`](pr1_hip_iq_swar_b11829.patch)
- **Files touched (3):** `ggml/src/ggml-cuda/vendors/hip.h`, `ggml/src/ggml-cuda/vecdotq.cuh`, `ggml/src/ggml-cuda/mmq-load-tiles.cuh`
- **Problem in `b11829`:**
  1. `vendors/hip.h` still implements `__vcmpeq4` as a 4-iteration scalar byte loop (even though `__vcmpne4` is already branchless SWAR).
  2. In `vecdotq.cuh` and `mmq-load-tiles.cuh`, all 5 IQ2/IQ3 formats compute per-byte sign negation via `unpack_ksigns` (table load) + bit-shuffling + `__vcmpne4` + `XOR` + `__vsub4` (~20 VALU ops per 4 weights).
- **Solution:**
  - Replace `__vcmpeq4(a, b)` with `return ~__vcmpne4(a, b);`.
  - Compute `ksigns` parity branchlessly in registers via `__popc`: `sb = v ^ ((__popc(v) & 1u) << 7)` (eliminates `ksigns_iq2xs` table load).
  - Because every byte in all 5 GGML IQ2/IQ3 grids (`iq2xxs_grid`, `iq2xs_grid`, `iq2s_grid`, `iq3xxs_grid`, `iq3s_grid`) is strictly positive (`min_byte >= 1`, verified exhaustively: `8, 8, 8, 4, 1`), two's-complement negation `(grid ^ m) + m1` **never overflows across bytes** (`~x + 1` for `x in [1..127]` stays in `[0x81..0xFF]`, zero carry out of bit 7!).
  - Expand sign masks purely in registers with **zero VMEM / constant-cache loads**:
    ```cpp
    const uint32_t nz = ((signs_rep & bit_mask) + 0x7F7F7F7Fu) & 0x80808080u;
    const uint32_t m1 = nz >> 7;
    const uint32_t m  = nz | (nz - m1);
    return (int) ((grid_word ^ m) + m1);
    ```
  - *(Note: We also tested a 64-byte `__constant__` L0 sign LUT; on `b11829` it emitted `+8` extra divergent `global_load_b32` instructions per super-block and added VMEM/L0 pressure on real full-model runs, whereas the pure-register SWAR implementation adds **0 VMEM loads** and generalizes safely to iGPUs like Strix Halo `gfx1151`.)*

### PR #1 Verification & Measured Results

1. **Exhaustive GPU Bit-Exact Proof (`tests/run_pr1_validation.py`):**
   - `__vsub4`, `__vcmpne4`, `__vcmpeq4`: **0 bit mismatches** across all 65,536 byte-pair boundary tests.
   - `ggml_hip_unpack_ksigns_rep`: **0 bit mismatches** across **all 256 byte values (`0..255`)**, including non-zero bit 7 from shifted `aux32`.
   - `ggml_hip_apply_signs_nz_swar`: **0 bit mismatches** across **all 5 real GGML IQ2/IQ3 grids × all 256 sign bytes × lo/hi nibbles (`2,228,224` combinations tested on GPU)**.
2. **Multi-Architecture Compiler & ISA Audit (`0` VGPR scratch spills across all 6 targets):**

| AMD Target | Architecture | `IQ3_S` VALU (`b11829` -> PR #1) | `IQ2_XXS` VALU (`b11829` -> PR #1) | Extra VMEM Loads | VGPR Spills |
|---|---|---:|---:|---:|---:|
| `gfx1201` | RDNA 4 (RX 9070 XT) | `232 -> 180` (**`-22.4%`**) | `183 -> 167` (**`-8.7%`**) | `0` | `0` |
| `gfx1200` | RDNA 4 (Navi 44) | `232 -> 180` (**`-22.4%`**) | `183 -> 167` (**`-8.7%`**) | `0` | `0` |
| **`gfx1151`** | **RDNA 3.5 (Strix Halo)** | `232 -> 180` (**`-22.4%`**) | `183 -> 167` (**`-8.7%`**) | `0` | `0` |
| `gfx1100` | RDNA 3 (RX 7900 XTX) | Clean compile | Clean compile | `0` | `0` |
| `gfx1030` | RDNA 2 (RX 6900 XT) | Clean compile | Clean compile | `0` | `0` |
| `gfx942` | CDNA 3 (MI300X) | `243 -> 183` (**`-24.7%`**) | `191 -> 167` (**`-12.6%`**) | `0` | `0` |

3. **Measured Performance Above `b11829` Stock (RX 9070 XT, ROCm 7.2):**
   - **Same-session warmed GPU kernel microbenchmark (`tests/bench_pr1_pr2_kernels.hip`, `16384×5120` GDDR6, 40 alternating reps, median):**
     - `IQ3_S`: `0.1149 ms (313.7 GB/s)` → **`0.0937 ms (384.7 GB/s, +22.63%)`**
     - `IQ2_XXS`: `0.1006 ms (215.0 GB/s)` → **`0.0840 ms (257.5 GB/s, +19.76%)`**
   - **End-to-end `llama-bench` CCC (`b11829` apples-to-apples, 6 reps, `GGML_HIP_DISABLE_GRAPHS=1`):**
     - `Qwen3.8-27B IQ3_S`: `tg128` `31.56 / 34.04` (C1/C2) → **`34.83 ± 0.28 t/s` (`+6.19%` CCC)**, `pp512` **`+4.42%`**
     - `RedSage-Qwen3-8B Q8_0` (non-IQ zero-regression check): `tg128` `-0.73%` (`±0.95` noise), `pp512` `-0.59%` — **zero regression**.

---

## PR #2 — Coalesced 128-Bit `float4` Loads/Stores for `gated_delta_net.cu` (Universal Wave32 & Wave64)

- **Patch file:** [`pr2_hip_gdn_float4_b11829.patch`](pr2_hip_gdn_float4_b11829.patch)
- **Files touched (1):** `ggml/src/ggml-cuda/gated_delta_net.cu`
- **Problem in `b11829`:**
  With `gdn_cols_per_warp = 4`, RDNA Wave32 (`lanes_per_col = 8`) assigns `rows_per_lane = 16` for `S_v = 128` (and `8` for `S_v = 64`; CDNA Wave64 assigns `8` for `S_v = 128` and `4` for `S_v = 64`). The current kernel issues 16 separate strided 32-bit loads (`curr_state[r * lanes_per_col + lane_in_col]`) for initial state, 32 strided 32-bit loads per token for `k_t`/`q_t`, and 16 strided 32-bit stores for final state.
- **Solution:**
  When `(!KDA && (rows_per_lane % 4 == 0) && (S_v >= 64))` under `GGML_USE_HIP`, issue `n_vec4 = rows_per_lane / 4` coalesced 128-bit `float4` loads/stores at `(v * lanes_per_col + lane_in_col) * 4`. Each 8-lane segment in Wave32 (or 16-lane segment in Wave64) reads/writes contiguous 128B/256B cache-line blocks with 4× fewer VMEM instructions.

### PR #2 Verification & Measured Results

1. **Numerical Accuracy (`tests/verify_pr1_exhaustive.hip`, `S_v=128, n_tokens=64`):**
   - Output tensor vs stock scalar: **`max_abs = 2.794e-09`**, **`NMSE = 1.220e-14`** (FP32 non-associative reduction rounding only).
   - Recurrent state vs stock scalar: **`max_abs = 7.451e-09`**, **`NMSE = 1.503e-15`**.
2. **Multi-Architecture ISA Audit (`0` VGPR scratch spills across all 6 targets):**

| AMD Target | `load_b32` (`b11829` -> PR #2) | `load_b128` (`b11829` -> PR #2) | `store_b128` (`b11829` -> PR #2) | VGPR Spills |
|---|---:|---:|---:|---:|
| `gfx1201` / `gfx1200` (RDNA 4) | `51 -> 3` (**`-94.1%`**) | `0 -> 12` | `0 -> 4` | `0` |
| **`gfx1151` (Strix Halo / RDNA 3.5)** | `52 -> 4` (**`-92.3%`**) | `1 -> 13` | `0 -> 4` | `0` |
| `gfx942` (CDNA 3 / MI300X) | `57 -> 21` (**`-63.2%`**) | `1 -> 13` | `0 -> 4` | `0` |

3. **Measured Performance Above `b11829` Stock (RX 9070 XT, ROCm 7.2):**
   - **Same-session warmed GPU kernel microbenchmark (`tests/bench_pr1_pr2_kernels.hip`, 32 independent layers, 25 alternating reps, median):**

| Shape (`32 layers`) | `b11829` Stock (`scalar`) | **PR #2 (`float4`)** | Speedup |
|---|---:|---:|---:|
| `H=48, NT=1` (27B decode) | `0.4190 ms` (`480.5 GB/s`) | **`0.4139 ms` (`486.5 GB/s`)** | **`+1.25%`** |
| **`H=48, NT=64` (27B prefill)** | `3.2545 ms` (`61.9 GB/s`) | **`2.4725 ms` (`81.4 GB/s`)** | **`+31.63%`** |
| `H=32, NT=1` (35B MoE decode) | `0.3729 ms` (`360.0 GB/s`) | **`0.3586 ms` (`374.3 GB/s`)** | **`+3.98%`** |
| **`H=32, NT=64` (35B MoE prefill)** | `1.8321 ms` (`73.3 GB/s`) | **`1.5426 ms` (`87.0 GB/s`)** | **`+18.76%`** |
| `H=16, NT=1` (4B decode) | `0.1374 ms` (`488.5 GB/s`) | **`0.1328 ms` (`505.4 GB/s`)** | **`+3.46%`** |
| **`H=16, NT=64` (4B prefill)** | `1.8002 ms` (`37.3 GB/s`) | **`1.5740 ms` (`42.6 GB/s`)** | **`+14.37%`** |

   - **End-to-end `llama-bench` CCC (`b11829` apples-to-apples):**
     - `Qwen3.8-27B`: `pp512 +6.59%` (`1194 -> 1273 t/s`), `tg128 +7.43%` (`33.36 -> 35.84 ± 0.30 t/s`)
     - `Kev-4B Q8_0 GDN`: `pp512 +6.50%` (`6017 t/s`), `tg128 -0.24%` (neutral)

---

## Applying the Patches (`llama.cpp` `b11829`+)

```bash
cd /path/to/llama.cpp

# PR #1 (IQ2/IQ3 pure-register SWAR + __vcmpeq4)
git apply --check /path/to/squid9070/patches/pr1_hip_iq_swar_b11829.patch
git apply /path/to/squid9070/patches/pr1_hip_iq_swar_b11829.patch

# PR #2 (Universal coalesced float4 GDN recurrence)
git apply --check /path/to/squid9070/patches/pr2_hip_gdn_float4_b11829.patch
git apply /path/to/squid9070/patches/pr2_hip_gdn_float4_b11829.patch
```

> **Legacy `b10975` archive:** [`llama_cpp_rdna4_d1_d3.patch`](llama_cpp_rdna4_d1_d3.patch) is preserved for reproducing the historical `+41.3%` (`26.88 -> 37.97 t/s`) Phase D milestone against `llama.cpp` `b10975` (`4c9233c03`), prior to upstream's SWAR `__vsub4`/`__vcmpne4` merge.
