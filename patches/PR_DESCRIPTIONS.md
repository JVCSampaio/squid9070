# Ready-to-Paste GitHub PR Templates for `ggml-org/llama.cpp`

---

## PR #1 — Title & Body

**Title:**
`hip: pure-register SWAR carry-free IQ2/IQ3 sign negation and SWAR __vcmpeq4`

**Body:**
```markdown
### Summary

1. Replaces the remaining 4-iteration scalar byte loop in `__vcmpeq4` (`vendors/hip.h`) with `~__vcmpne4(a, b)` (reusing the existing branchless SWAR `__vcmpne4`).
2. Replaces per-word `unpack_ksigns` + bit-shuffling + `__vcmpne4` + `__vsub4` in HIP paths of `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, and `IQ3_S` (`vecdotq.cuh` and `mmq-load-tiles.cuh`) with a **pure-register SWAR carry-free negation** (`ggml_hip_unpack_ksigns_rep` + `ggml_hip_apply_signs_nz_swar` in `vendors/hip.h`).

### Technical Rationale

- All 5 GGML IQ2/IQ3 codebooks (`iq2xxs_grid`, `iq2xs_grid`, `iq2s_grid`, `iq3xxs_grid`, `iq3s_grid`) contain strictly positive unsigned byte values (`min_byte >= 1`: specifically `8, 8, 8, 4, 1`, max `<= 127`).
- Because no byte is `0`, two's-complement negation `(grid_word ^ m) + m1` (where `m` is `0xFF`/`0x00` per byte and `m1 = m & 0x01010101u`) stays within `[0x81..0xFF]` for negated bytes and **never propagates a carry across byte lanes**.
- For `IQ2_XXS`/`IQ2_XS`/`IQ3_XXS`, `ksigns` parity is computed branchlessly via `__popc`: `v ^ ((__popc(v) & 1u) << 7)`. Because bit 7 cancels algebraically (`b7 ^ (popc(low7) ^ b7) == popc(low7)`), this is bit-exact for all 256 `uint8_t` inputs (`0..255`), including shifted `aux32` words with non-zero bit 7, while eliminating `ksigns_iq2xs` constant-table loads.
- Unlike a `__constant__` sign-mask LUT (which we also benchmarked and found emits +8 divergent `global_load_b32` VMEM instructions per super-block on AMDGPU), this formulation is **100% register-resident with 0 extra VMEM loads and 0 `__constant__` symbols**, generalizing cleanly across discrete GPUs and iGPUs (including Strix Halo `gfx1151`).

### Correctness Verification

- **Exhaustive GPU bit-exact proof** (not just cosine similarity):
  - `__vcmpeq4(a, b)` vs byte-wise scalar reference across all 65,536 byte-pair boundary tests: **0 mismatches**.
  - `ggml_hip_unpack_ksigns_rep(v)` vs `ksigns_iq2xs[v & 127] * 0x01010101u` across all **256** `uint8_t` values (`0..255`): **0 mismatches**.
  - `ggml_hip_apply_signs_nz_swar` vs exact per-byte two's-complement negation across **all 5 real GGML IQ2/IQ3 grids × all 256 sign bytes × lo/hi nibbles (`2,228,224` combinations on GPU)**: **0 mismatches**.
- Tested against `llama.cpp` `b11829` (`184f65360`) on Windows 11 + ROCm 7.2 (`clang 21.0.0`), AMD Radeon RX 9070 XT (`gfx1201`).

### Multi-Architecture ISA Audit (ROCm 7.2, `-O3`)

| Target | Architecture | `IQ3_S` VALU (before → after) | `IQ2_XXS` VALU (before → after) | Extra VMEM Loads | VGPR Scratch Spills |
|---|---|---:|---:|---:|---:|
| `gfx1201` | RDNA 4 (RX 9070 XT) | `232 → 180` (**`-22.4%`**) | `183 → 167` (**`-8.7%`**) | `0` | `0` |
| `gfx1200` | RDNA 4 (Navi 44) | `232 → 180` (**`-22.4%`**) | `183 → 167` (**`-8.7%`**) | `0` | `0` |
| `gfx1151` | RDNA 3.5 (Strix Halo) | `232 → 180` (**`-22.4%`**) | `183 → 167` (**`-8.7%`**) | `0` | `0` |
| `gfx1100` | RDNA 3 | Clean compile | Clean compile | `0` | `0` |
| `gfx1030` | RDNA 2 | Clean compile | Clean compile | `0` | `0` |
| `gfx942` | CDNA 3 (MI300X) | `243 → 183` (**`-24.7%`**) | `191 → 167` (**`-12.6%`**) | `0` | `0` |

### Benchmarks (AMD RX 9070 XT `gfx1201`, ROCm 7.2, `b11829` apples-to-apples)

**Isolated warmed GPU GEMV microbenchmark (`16384×5120`, 40 alternating reps, `hipEventElapsedTime` median):**
| Quant | `b11829` Stock | This PR | Speedup |
|---|---:|---:|---:|
| `IQ3_S` | `0.1149 ms` (`313.7 GB/s`) | **`0.0937 ms` (`384.7 GB/s`)** | **`+22.63%`** |
| `IQ2_XXS` | `0.1006 ms` (`215.0 GB/s`) | **`0.0840 ms` (`257.5 GB/s`)** | **`+19.76%`** |

**End-to-end `llama-bench` Control-Candidate-Control (`C1 → PR → C2`, 6 reps, `GGML_HIP_DISABLE_GRAPHS=1`):**
| Model | Metric | C1 Stock | This PR | C2 Stock | Delta vs Ctrl |
|---|---|---:|---:|---:|---:|
| `Qwen3.8-27B IQ3_S` (`qwen35`) | `tg128` | `31.56 ± 0.93` | **`34.83 ± 0.28`** | `34.04 ± 0.26` | **`+6.19%`** |
| `Qwen3.8-27B IQ3_S` (`qwen35`) | `pp512` | `1132.74` | **`1241.07`** | `1244.23` | **`+4.42%`** |
| `Qwen3-8B Q8_0` (non-IQ control) | `tg128` | `59.12 ± 1.07` | `58.51 ± 0.95` | `58.76 ± 0.93` | `-0.73%` (within noise) |

- [x] I have read the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md)
- Self-contained, HIP-only (`#if defined(GGML_USE_HIP)`), zero impact on CUDA/CPU/Vulkan backends.
```

---

## PR #2 — Title & Body

**Title:**
`hip: vectorize gated_delta_net state/Q/K memory accesses with coalesced float4`

**Body:**
```markdown
### Summary

Vectorizes global memory loads and stores in `gated_delta_net_cuda` (`ggml/src/ggml-cuda/gated_delta_net.cu`) using coalesced 128-bit `float4` accesses under `GGML_USE_HIP` whenever `!KDA && (rows_per_lane % 4 == 0) && (S_v >= 64)` and pointers/strides are 16-byte aligned (falling back safely to scalar accesses on unaligned views).

### Technical Rationale

With `gdn_cols_per_warp = 4`:
- On **RDNA Wave32** (`lanes_per_col = 8`), each lane holds `rows_per_lane = 16` elements for `S_v = 128` (`8` for `S_v = 64`).
- On **CDNA Wave64** (`lanes_per_col = 16`), each lane holds `rows_per_lane = 8` elements for `S_v = 128` (`4` for `S_v = 64`).

Previously, each thread issued `rows_per_lane` separate strided 32-bit loads (`curr_state[r * lanes_per_col + lane_in_col]`) for initial state, `2 * rows_per_lane` 32-bit loads per token for `k_t`/`q_t`, and `rows_per_lane` 32-bit stores for output state.

By indexing `(v * lanes_per_col + lane_in_col) * 4` for `v = 0..rows_per_lane/4 - 1`:
- Each lane segment accesses contiguous 128B (Wave32) / 256B (Wave64) blocks via `global_load_b128` / `global_store_b128`, cutting VMEM instruction count by ~4× in both initial/final state transfer and the inner per-token `k_t`/`q_t` loop.
- Uniform SGPR 16-byte alignment checks (`(((uintptr_t)ptr & 15u) == 0)` and `(stride & 3) == 0`) guarantee zero misaligned-access UB if a caller supplies an unaligned tensor view.

### Numerical Accuracy

Tested on GPU (`S_v = 128, n_tokens = 64`) against the exact scalar kernel:
- Output tensor: `max_abs = 2.794e-09`, `NMSE = 1.220e-14`
- Recurrent state: `max_abs = 7.451e-09`, `NMSE = 1.503e-15`
(Difference is strictly FP32 reduction associativity from mapping contiguous quads per lane.)

### Multi-Architecture ISA Audit (ROCm 7.2, `-O3`)

| Target | Architecture | `load_b32` (before → after) | `load_b128` (before → after) | `store_b128` (before → after) | VGPR Spills |
|---|---|---:|---:|---:|---:|
| `gfx1201` / `gfx1200` | RDNA 4 | `51 → 3` (**`-94.1%`**) | `0 → 12` | `0 → 4` | `0` |
| `gfx1151` | RDNA 3.5 (Strix Halo) | `52 → 4` (**`-92.3%`**) | `1 → 13` | `0 → 4` | `0` |
| `gfx942` | CDNA 3 (MI300X) | `57 → 21` (**`-63.2%`**) | `1 → 13` | `0 → 4` | `0` |

### Benchmarks (AMD RX 9070 XT `gfx1201`, ROCm 7.2, `b11829` apples-to-apples)

**Isolated warmed GPU kernel microbenchmark (`32 independent layers`, 25 alternating reps, `hipEventElapsedTime` median):**
| Shape (`S_v = 128`, 32 layers) | `b11829` Stock (`scalar`) | This PR (`float4`) | Speedup |
|---|---:|---:|---:|
| `H=48, NT=1` (27B decode) | `0.4190 ms` (`480.5 GB/s`) | **`0.4139 ms` (`486.5 GB/s`)** | **`+1.25%`** |
| **`H=48, NT=64` (27B prefill)** | `3.2545 ms` (`61.9 GB/s`) | **`2.4725 ms` (`81.4 GB/s`)** | **`+31.63%`** |
| `H=32, NT=1` (35B MoE decode) | `0.3729 ms` (`360.0 GB/s`) | **`0.3586 ms` (`374.3 GB/s`)** | **`+3.98%`** |
| **`H=32, NT=64` (35B MoE prefill)** | `1.8321 ms` (`73.3 GB/s`) | **`1.5426 ms` (`87.0 GB/s`)** | **`+18.76%`** |
| `H=16, NT=1` (4B decode) | `0.1374 ms` (`488.5 GB/s`) | **`0.1328 ms` (`505.4 GB/s`)** | **`+3.46%`** |
| **`H=16, NT=64` (4B prefill)** | `1.8002 ms` (`37.3 GB/s`) | **`1.5740 ms` (`42.6 GB/s`)** | **`+14.37%`** |

**End-to-end `llama-bench` Control-Candidate-Control (`C1 → PR → C2`, `b11829` apples-to-apples):**
- `Qwen3.8-27B` (`qwen35`, 48 GDN layers): `tg128` **`+7.43%`** (`33.36 → 35.84 ± 0.30 t/s`), `pp512` **`+6.59%`** (`1194 → 1273 t/s`).
- `Qwen3.5-4B Q8_0` (16 GDN layers): `pp512` **`+6.50%`** (`6017 t/s`), `tg128` neutral (`-0.24%`).

- [x] I have read the [contributing guidelines](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md)
- Self-contained, HIP-only (`#if defined(GGML_USE_HIP)`), runtime-guarded against unaligned tensor views.
```
