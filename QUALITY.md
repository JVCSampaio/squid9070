# SQUID9070 — Numerical Correctness & Quality Validation (`QUALITY.md`)

All optimizations in SQUID9070 are gated by strict numerical correctness criteria: zero NaN/Inf, tokenizer bit-exactness against `llama.cpp`, full-vocabulary float32 logit cosine similarity & KL divergence, greedy decode determinism, lossless speculative decoding verification, and long-context Needle-in-a-Haystack retrieval across KV cache quantizations.

---

## 1. Tokenizer Parity vs `llama.cpp` (`llama-tokenize`)

| Model | Prompt Type | `llama-tokenize` IDs | `squid9070.exe` IDs | Verdict |
|-------|-------------|---------------------:|--------------------:|---------|
| `RedSage-Qwen3-8B-Ins.Q8_0.gguf` (`qwen3`) | ChatML + `<think>`/`</think>` (`token_type == 4`) | 22 tokens | **22/22 bit-exact** | **PASS** |
| `Huihui-Qwen3.8-27B-abliterated-GSQ-RCO-IQ3_S-mtp.gguf` (`qwen35`) | Python code (`def factorial(n):\n    if n <= 1:\n        return`) | 15 tokens (`[727,51184,1393,1590,198,262,413,307,2564,220,16,25,198,285,460]`) | **15/15 bit-exact** | **PASS** |

---

## 2. Full-Vocabulary Float32 Logit Parity vs Stock `llama.cpp` (`b10975`)

### 2a. Patched `ggml-hip.dll` (`bin-llama-hip-opt`) vs Stock `ggml-hip.dll` (`Qwen3.8-27B`, `248,320` logits)
| Configuration | Cosine Similarity | `max_abs_diff` | `MAE` | `KL Divergence` | Top-1 Match | Top-16 Overlap | 32-Token Greedy Match | Verdict |
|---------------|------------------:|---------------:|------:|----------------:|:-----------:|---------------:|:---------------------:|---------|
| **Levers D1 + D2a** (`SWAR + L0 sign LUT + RDNA4 nwarps=4`) | **`1.0000000000`** | **`0.00000000`** | **`0.00000000`** | **`0.00000000`** | **Yes** (`71093`) | **16/16** | **32/32 bit-exact** | **PASS (BIT-EXACT)** |
| **Levers D1 + D2a + D3** (`+ float4 GDN`) | `0.99824160` (`exp2f`) / `0.99517453` (`expf`) | `0.8400` | `0.1780` | `< 0.002` | **Yes** (`71093`) | **16/16** | Verified | **PASS** (floating-point reduction order across 48 recurrent GDN layers) |

### 2b. Native `squid9070.exe` vs Stock `llama.cpp` (`RedSage-Qwen3-8B`, `151,936` logits)
| Mode | Cosine Similarity | `max_abs_diff` | `MAE` | `KL Divergence` | Top-1 Match | 32-Token Greedy Match | NaN/Inf | Verdict |
|------|------------------:|---------------:|------:|----------------:|:-----------:|:---------------------:|--------:|---------|
| `squid9070.exe` (`qwen3`, 16B SoA `Q8_0`) | **`0.99998158`** | `0.4082` | `0.0812` | **`0.00069285`** | **Yes** (`12095` `" Paris"`) | **32/32 bit-exact** | `0` | **PASS** |

### 2c. Native `squid9070.exe` vs Stock `llama.cpp` (`Qwen3.8-27B`, exact 15-token Python prompt, `248,320` logits)
| Mode / KV Cache | Cosine Similarity | `max_abs_diff` | `MAE` | `KL Divergence` | Top-1 Match | Top-16 Overlap | NaN/Inf | Max Context (<14.2 GiB) | Verdict |
|-----------------|------------------:|---------------:|------:|----------------:|:-----------:|---------------:|--------:|------------------------:|---------|
| `squid9070.exe` (`f16` KV, `rocBLAS` FP32-out prefill) | **`0.99967039`** | `0.2760` | `0.0493` | **`0.00001288`** | **Yes** (`220`) | **16/16** | `0` | **32K** | **PASS** |
| `squid9070.exe` (`f16` KV, `--decode-prefill` Q8_1 GEMV) | **`0.99963838`** | `0.2592` | `0.0520` | **`0.00000547`** | **Yes** (`220`) | **16/16** | `0` | **32K** | **PASS** |
| `squid9070.exe` (`q8_0` KV, 2× compression) | **`0.99967992`** | `0.2741` | `0.0480` | **`0.00002862`** | **Yes** (`220`) | **16/16** | `0` | **64K** | **PASS** |
| `squid9070.exe` (`q4_0` KV, 4× compression) | **`0.99846226`** | `0.6890` | `0.0974` | **`0.00012778`** | **Yes** (`220`) | **16/16** | `0` | **128K** | **PASS** |

### 2d. Native `squid9070.exe` vs Stock `llama.cpp` (`KAT-Coder-V2.5-Dev-APEX-dynamic-v2`, `qwen35moe`, `248,320` logits)
| Mode | Cosine Similarity | `KL Divergence` | Top-1 Match | Top-16 Overlap | NaN/Inf | ISA Scratch Spills | Verdict |
|------|------------------:|----------------:|:-----------:|---------------:|--------:|-------------------:|---------|
| `squid9070.exe` (`f16` KV, `rocBLAS` prefill) | `0.998542` | `0.0036187` | **Yes** (`220` `" "`) | **15/16** | `0` | **`0`** | **PASS** |
| `squid9070.exe` (Wave 6 FP16 router + fused B=1) | **`0.998666`** | `< 0.0035` | **Yes** (`220` `" "`) | **15/16** | `0` | **`0`** | **PASS** |

---

## 3. Built-in `blk.64` MTP Speculative Decoding Correctness & Acceptance (`Qwen3.8-27B`)

SQUID9070 implements a **mathematically lossless speculative decoding loop** using `Qwen3.8-27B`'s built-in `blk.64` MTP head (with a 32K pruned draft vocabulary) paired with a **`149.6 MiB` GDN state snapshot + `7.9 MiB` verify-input replay cache**. When `a < K` draft tokens are accepted, all 48 GDN layers restore their exact pre-verify state and replay only the `a + 1` accepted timesteps (zero extra GEMVs).

- **Architecture verification (`h_prev` norm choice):** Post-`output_norm` `h_prev` achieved **`100.0%` (`24/24`)** acceptance on Python code at `K=1` vs `92.0%` (`23/25`) for pre-`output_norm` `h_prev` — confirming post-`output_norm` is the exact training distribution of `blk.64`.
- **Workload-separated MTP acceptance & lossless bit-exactness (`draft_vocab = 32768`, `temp = 0`, 48 tokens):**

| Workload | Standard Greedy (`B=1`) | MTP `K=2` Accept (`tok/pass`, rollbacks, speedup) | MTP `K=3` Accept (`tok/pass`, rollbacks, speedup) | Bit-Exact vs Standard |
|----------|------------------------:|--------------------------------------------------:|--------------------------------------------------:|:---------------------:|
| **Code** (Python binary search) | `1.00 tok/pass` (`1.00×`) | **`31/33 (93.9%)`** — `2.82 tok/pass`, 2 rollbacks (**`2.11×`**) | **`35/37 (94.6%)`** — **`3.69 tok/pass`**, 2 rollbacks (**`2.46×`**) | **100% BIT-EXACT (`K=1,2,3`)** |
| **Prose** (BW-bound explanation) | `1.00 tok/pass` (`1.00×`) | **`26/41 (63.4%)`** — `2.29 tok/pass`, 11 rollbacks (**`1.67×`**) | **`29/53 (54.7%)`** — `2.67 tok/pass`, 12 rollbacks (**`1.76×`**) | **100% BIT-EXACT (`K=2,3`)** |
| **Reasoning** (Bat & ball algebra) | `1.00 tok/pass` (`1.00×`) | **`28/37 (75.7%)`** — `2.53 tok/pass`, 6 rollbacks (**`1.87×`**) | **`31/47 (66.0%)`** — **`3.00 tok/pass`**, 6 rollbacks (**`2.01×`**) | **100% BIT-EXACT (`K=2,3`)** |

---

## 3b. Long-Context Needle-in-a-Haystack Retrieval (`~4K` context, `Qwen3.8-27B`)

| KV Cache Format | Needle Placed @ ~50% Depth | Retrieved Output | Verdict |
|-----------------|----------------------------|------------------|---------|
| **`f16`** (`32K` max ctx) | `ORBITAL-DELTA-9070-OMEGA` | `'ORBITAL-DELTA-9070-OMEGA'` | **PASS (100% Exact)** |
| **`q8_0`** (`64K` max ctx) | `ORBITAL-DELTA-9070-OMEGA` | `'ORBITAL-DELTA-9070-OMEGA'` | **PASS (100% Exact)** |
| **`q4_0`** (`128K` max ctx) | `ORBITAL-DELTA-9070-OMEGA` | `'ORBITAL-DELTA-9070-OMEGA'` | **PASS (100% Exact)** |

---

## 4. RDNA 4 (`gfx1201`) Compiler & ISA Verification
- `kernels/hip/qwen3_kernels.hip`: **`private_segment_fixed_size: 0`** across all 24 kernel instantiations (**0 VGPR scratch spills**).
- `kernels/hip/qwen35_kernels.hip`: **`private_segment_fixed_size: 0`** across all 12 quant formats, repacking kernels, GDN kernels, and FP16/Q8_0/Q4_0 KV attention kernels (**0 VGPR scratch spills**).
- `kernels/hip/qwen35moe_kernels.hip`: **`private_segment_fixed_size: 0`** across all 9 KAT-Coder quant formats, mega-fused MoE kernels, hoisted `B=2..8` verify GEMVs, and device-pointer `d_pos` Full-Attn kernels (**0 VGPR scratch spills, 0 compiler warnings**).
- Automated regression runner: [`tests/run_all_tests.py`](tests/run_all_tests.py).
