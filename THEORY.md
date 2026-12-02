# SQUID9070 — Theoretical Performance Ceilings (`THEORY.md`)

All ceilings below are computed directly from **measured RX 9070 XT (`gfx1201`) hardware limits** (`HARDWARE.md`) and **exact GGUF tensor metadata & byte sizes** (`benchmarks/models_inventory.json`, `scripts/compute_theory.py`), never from spec sheets or parameter-count approximations.

## 1. Measured Hardware Reference Constants

| Limit | Value | Source |
|---|---:|---|
| **GDDR6 Streaming Read Bandwidth (Decode Ceiling)** | **`627.85 GB/s`** | `hw_bench.exe` (`1 GiB float4`, 98.1% of 640 GB/s spec) |
| **GDDR6 D2D Copy Bandwidth** | **`550.80 GB/s`** | `hw_bench.exe` (`1 GiB R+W`) |
| **L3 Infinity Cache Bandwidth (`<= 48 MiB`)** | **`3,243 – 3,786 GB/s`** | Holds per-layer GDN state (`3.1 MiB`), activations, LUTs |
| **Sustained FP16 GEMM (Prefill FFN Shape)** | **`136.14 TFLOPS`** | `rocBLAS` (`5120×512×17408`); square `4096³` = `80.53 TFLOPS` |
| **Practical Prefill Compute Ceiling (65% of 136.1 TFLOPS)** | **`88.5 TFLOPS`** | Accounts for dequantization, attention, and GDN overhead |
| **Native FP8 / INT8 / INT4 WMMA Peak** | **`371.9 / 353.7 / 369.2 T(FL)OPS`** | Upper bound if quantized prefill GEMM uses native `gfx12` WMMA |
| **Windows 11 DXGI Dedicated VRAM Budget** | **`15.058 GiB`** | Conservative app cap = **`14.0 GiB`**; tight zero-spill cap = `14.7 GiB` |

---

## 2. Candidate Local Models — Exact GGUF Architecture & Weight Inventory

| Model File (Read-Only on `E:`) | Arch | File GiB | Layers (Full / GDN) | Active Bytes/Tok (`B=1`) | Active Params | MTP | Role in SQUID9070 |
|---|---|---:|---|---:|---:|:---:|---|
| **`Huihui-Qwen3.8-27B-abliterated-GSQ-RCO-IQ3_S-mtp.gguf`** | `qwen35` | `11.288` | **64** (`16` Full + `48` GDN) + `1` MTP | **`11.391 GB`** | `25.60B` | **Yes (`blk.64`)** | **Primary target (dense hybrid + MTP)** |
| `Huihui-Qwen3.8-27B-Coder390-EfficientThink-abliterated-IQ3_S3.gguf` | `qwen35` | `11.310` | **64** (`16` Full + `48` GDN) + `1` MTP | `11.415 GB` | `25.60B` | Yes (`blk.64`) | Alternate primary (identical geometry) |
| **`KAT-Coder-V2.5-Dev-APEX-I-Mini.gguf`** | `qwen35moe` | `12.542` | **40** (`10` Full + `30` GDN, 256E top-8) | **`1.536 GB`** | `2.95B` | No | **Secondary high-throughput MoE target** |
| `Air-26B-A4B.gguf` | `gemma4` | `12.545` | **30** (`5` Global + `25` SWA-1K, 128E top-8) | `~3.05 GB`* | `3.08B` | No | Secondary MoE (*incl. tied embed LM head) |
| **`RedSage-Qwen3-8B-Ins.Q8_0.gguf`** | `qwen3` | `8.111` | **36** (`36` Full, GQA 32Q/8KV×128) | **`8.042 GB`** | `7.57B` | No | **Rapid kernel dev & parity reference** |

---

## 3. Deep Dive: Primary Target — `Huihui-Qwen3.8-27B-abliterated-GSQ-RCO-IQ3_S-mtp`

### 3.1 Architecture Verified from GGUF Metadata (NOT guessed from name!)
- **Architecture:** `qwen35` — **Hybrid Gated DeltaNet (GDN / Linear Attention) + Full Attention**:
  - `64` main transformer blocks: **`48` GDN/SSM layers** (every 3 of 4 layers) + **`16` Full-Attention layers** (`full_attention_interval = 4`: layers `3, 7, 11, ..., 63`).
  - `1` built-in **Next-Token Prediction (MTP) block (`blk.64`)**: 1 Full-Attention + FFN layer + `blk.64.nextn.eh_proj.weight [10240, 5120]` (`Q6_K`, `43.0 MB`), sharing `output.weight` (`lm_head`, `715.2 MB`). Total MTP layer weights = **`310.3 MB`**.
  - Dimensions: `d_model = 5120`, `ffn = 17408`, `24` Q heads, **`4` KV heads**, `head_dim = 256`, partial RoPE `64` dims (`[11, 11, 10, 0]`, `theta = 1e7`).
  - GDN/SSM geometry: `conv_kernel = 4`, `group_count = 16`, `inner_size = 6144`, `state_size = 128`, `time_step_rank = 48` (48 recurrent heads of `128×128` FP32 state = `3.15 MB/layer` × 48 layers = **`156.9 MB` constant recurrent state**, independent of context length!).
- **Heterogeneous Quantization Mix (GSQ-RCO Dynamic Quant):**
  - `IQ3_S`: `3.643 GB` (`30.1%`) — dominant!
  - `IQ4_XS`: `3.022 GB` (`25.0%`) — second largest!
  - `IQ3_XXS`: `2.075 GB` (`17.1%`) — third largest!
  - `Q4_K`: `1.582 GB` (`13.1%`) — includes `lm_head` (`715.2 MB`)!
  - `IQ2_S`: `0.800 GB` (`6.6%`) — includes `embed` (`407 MB`)!
  - `Q6_K` (`348 MB`), `Q2_K` (`241 MB`), `IQ2_XS` (`221 MB`), `IQ2_XXS` (`99 MB`), `BF16` (`47 MB`, `ssm_alpha`/`ssm_beta`), `IQ1_M` (`19 MB`), `F32` (`11 MB`).
  - **Key takeaway:** Just **4 quant types (`IQ3_S`, `IQ4_XS`, `IQ3_XXS`, `Q4_K`) account for `85.3%` of all active bytes per token** (`10.32 GB` of `11.39 GB`)! Optimizing those 4 GEMV kernels on `gfx1201` unlocks almost the entire non-speculative bandwidth gap.

### 3.2 Per-Token Memory Traffic & Decode Roofline (`627.85 GB/s` Measured Read BW)

| Traffic Component (`B=1`, short context) | Bytes / Token | Share | Notes |
|---|---:|---:|---|
| Dense FFN (64 layers: `gate`, `up`, `down`) | `7,500 MB` | `64.1%` | **Dominant bottleneck!** (`5120×17408`) |
| Full Attention projections (16 layers) | `2,401 MB` | `20.5%` | `attn_q` `[5120,12288]`, `k/v`, `o` |
| GDN / SSM projections (48 layers) | `774 MB` | `6.6%` | `attn_qkv`, `attn_gate`, `ssm_out`, `alpha/beta` |
| LM Head (`output.weight`, `Q4_K`, 248K vocab) | `715 MB` | `6.1%` | Large 248K vocab; prime target for draft pruning! |
| GDN Recurrent State R+W (`48 × 3.27 MB × 2`) | `314 MB` | `2.7%` | Each `3.15 MB` layer fits in L2/Infinity Cache! |
| **Total Memory Traffic (`ctx = 0`)** | **`11,705 MB`** | **100%** | **`11.391 GB` weights + `0.314 GB` state** |
| + KV Cache at `4K` (FP16 `64 KiB/tok`) | `+268 MB` | — | Total `11.97 GB` → **`52.4 tok/s`** |
| + KV Cache at `32K` (Q8_0 `34 KiB/tok`) | `+1,141 MB` | — | Total `12.85 GB` → **`48.9 tok/s`** |
| + KV Cache at `64K` (Q4_0 `18 KiB/tok`) | `+1,208 MB` | — | Total `12.91 GB` → **`48.6 tok/s`** |

### 3.3 Speculative Decoding (MTP & Prompt-Lookup) Ceilings — Primary Model

Because Qwen3.8-27B is a **dense 27B model**, verifying `B = k + 1` tokens in parallel reads the **exact same `11.39 GB` weights ONCE**, amortizing weight bandwidth across all `a` accepted tokens!

| Decoding Regime (at `ctx = 4K`, FP16 KV) | Draft Cost / Step | Verify Cost / Step | Total GB / Accepted Tok | **Decode Ceiling (`627.85 GB/s`)** |
|---|---:|---:|---:|---:|
| **Autoregressive (`k = 0`, `a = 1.0`)** | `0` | `11.97 GB` | `11.97 GB` | **`52.4 tok/s`** (`53.6` @ ctx=0) |
| Built-in MTP `k = 1`, full 248K head (`a = 1.70`) | `1.03 GB` | `11.97 GB` | `7.65 GB` | **`82.1 tok/s`** |
| Built-in MTP `k = 1`, pruned 32K head (`a = 1.70`) | `0.40 GB` | `11.97 GB` | `7.28 GB` | **`86.3 tok/s`** |
| Built-in MTP `k = 3`, pruned 32K head (`a = 2.50`) | `1.21 GB` | `11.97 GB` | `5.27 GB` | **`119.1 tok/s`** |
| **Prompt-Lookup / N-gram `k = 7` (code-edit/RAG, `a = 4.5`)** | **`~0 GB`** | `11.97 GB` | **`2.66 GB`** | **`236.0 tok/s`** |

*Note:* Speculative verification (`B = 2..8`) requires efficient small-batch GEMM / multi-token GEMV (`MMVQ` / `WMMA`) AND decode-style GDN recurrence so step latency stays close to `B = 1`.

---

## 4. All Candidate Models — Decode, Prefill & Max Context Summary

| Model | Decode Ceiling (`ctx=0` / `4K` / `32K Q8`) | Prefill Practical Ceiling (`pp512` / `pp4K` / `pp32K`) | KV Bytes/Tok (FP16 / Q8 / Q4) | Max Ctx @ `14.0 GiB` (FP16 / Q8 / Q4) | Max Ctx @ `14.7 GiB` (Q4) |
|---|---|---|---|---|---|
| **Qwen3.8-27B IQ3_S-mtp** (`qwen35`) | **`53.6 / 52.4 / 48.9 tok/s`** *(MTP: 82–119)* | `1,725 / 1,702 / 1,535 tok/s` | `64 / 34 / 18 KiB` | **`33K / 62K / 118K`** | **`158K`** |
| **KAT-Coder 35B-A3B** (`qwen35moe`) | **`376.6 / 358.5 / 310.2 tok/s`** | `14,911 / 14,208 / 10,317 tok/s` | `20 / 10.6 / 5.6 KiB` | **`44K / 84K / 159K`** | **`290K`** |
| **Air-26B-A4B** (`gemma4`) | `~205 / 199 / 183 tok/s` *(incl. tied head)* | `14,224 / 13,432 / 9,291 tok/s` | `20 / 10.6 / 5.6 KiB` (+210 MB SWA) | `38K / 71K / 135K` | `265K` |
| **RedSage-Qwen3-8B Q8_0** (`qwen3`) | **`78.1 / 72.6 / 59.2 tok/s`** | `5,788 / 5,414 / 3,568 tok/s` | `144 / 76.5 / 40.5 KiB` | `38K / 73K / 138K` | `156K` |

---

## 5. Priority Gaps (Measured vs Ceiling) — Experiment Roadmap Drivers

1. **Gap #1 (Primary Model `Qwen3.8-27B` Decode): `31.8 tok/s` (prior Vulkan) vs `52.4 tok/s` (`B=1`) / `82–119+ tok/s` (MTP/Lookup).**
   - Unoptimized `IQ3_S` / `IQ4_XS` / `IQ3_XXS` GEMV (`~406 GB/s` vs `627.85 GB/s` ceiling) + WDDM dispatch overhead (`~6 µs × 600 kernels = 3.6 ms/tok`) + unexploited MTP / prompt-lookup speculation.
2. **Gap #2 (Primary Model `Qwen3.8-27B` Prefill): `84.3 tok/s` (prior Vulkan) vs `1,725 tok/s` ceiling (`20.5×` gap!).**
   - Diagnose immediately in Phase C HIP vs Vulkan baselines: check if `llama-rocm-stock` uses chunked GDN + `MMQ` `gfx1201` INT8 WMMA or falls back to slow paths on `IQ3_S`/`IQ4_XS`.
3. **Gap #3 (Secondary MoE `KAT-Coder 35B-A3B` Decode): `63.6 tok/s` (prior Vulkan) vs `376.6 tok/s` ceiling (`5.9×` gap!).**
   - Massive headroom in MoE expert dispatch, `Q3_K` / `IQ2_S` Wave32 GEMV, and kernel fusion for 40 layers (`30` GDN + `10` Full Attn).
4. **Gap #4 (Rapid Dev Model `RedSage-Qwen3-8B Q8_0`): `63.35 tok/s` (`llama-rocm-stock`, `81%` of ceiling) vs `78.1 tok/s` ceiling.**
   - Our Wave32 `Q8_0` `v_dot4_i32_iu8` kernel already measured `607.5 GB/s` (`96.8%` of ceiling) — proving we can push a dedicated C++20/HIP runtime to **`~72–75+ tok/s` (>92% of physical GDDR6 ceiling)** on `RedSage-Qwen3-8B` as our first clean-room runtime proof before scaling to `qwen35` & `qwen35moe`!
