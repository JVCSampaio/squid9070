# SQUID9070 — Reproducible Benchmarks (`BENCHMARKS.md`)

## Reproduce a run

Use Windows 11, an RX 9070 XT, ROCm 7.2, an x64 Visual Studio Developer
PowerShell and Python 3.10+. From the checkout, run the following with the
weights on a local disk. The runner does not fetch weights or upload results.

~~~powershell
.\scripts\build_all.ps1 -CheckIsa
$env:PATH = "$env:ROCM_PATH\bin;$env:PATH"
Copy-Item "$env:ROCM_PATH\bin\amdhip64_7.dll" .\bin\
$env:SQUID9070_MODEL_KAT = "D:\models\KAT-Coder-V2.5-Dev-APEX-dynamic-v2.gguf"
python scripts\reproduce.py kat --dry-run
python scripts\reproduce.py kat
~~~

The local HIP DLL keeps the executable on the SDK runtime when the Windows
system directory contains another revision. Keep the ROCm bin directory on
PATH for rocBLAS and its kernel library. Close other GPU workloads and finish
compilation before collecting timings. The first pass hashes the whole GGUF.

| Preset | Environment variable | Expected GGUF |
|---|---|---|
| kat | SQUID9070_MODEL_KAT | KAT-Coder-V2.5-Dev-APEX-dynamic-v2.gguf |
| 27b | SQUID9070_MODEL_27B | Huihui-Qwen3.8-27B-abliterated-GSQ-RCO-IQ3_S-mtp.gguf |
| 8b | SQUID9070_MODEL_8B | RedSage-Qwen3-8B-Ins.Q8_0.gguf |

The KAT reference file has 12,785,596,800 bytes and SHA-256
~~~
a21c2549d1771460f37efb9265b4d402a1594d08012d588ea5ce3d8a0fcd248e
~~~
The 8B and 27B presets check filenames and record hashes. Their historical
hashes are unavailable. Use --model to override the path. A different KAT
hash or a different 8B/27B filename requires --allow-other-weights.

Each preset uses batch one, context 2048, FP16 KV, 512 prompt tokens, 128
decode steps, six repetitions and no speculation. The engine warms up with
one prefill and four decode steps. Each measured decode starts at position
512. Compare the 8B result with the position-512 column below. The historical
68.01 tok/s measurement started at position zero.

Reports in benchmarks/runs/ include the exact flags, model and executable
SHA-256, checkout revision, timing range, median rates, token latency and DXGI
memory usage. Use --out to set a new filename. Keep the SDK version, driver,
clock settings and other GPU activity with your report. The timing runner
measures throughput only. Run the checks below separately.

### Example report

The [December 12 repeat](benchmarks/kat-2026-12-12.json) used the unchanged
engine from 4ed7d64, ROCm 7.2 and an RX 9070 XT. Median decode was 169.92
tokens/s after compilation finished. A run during a large parallel C++
build measured 96.15 tokens/s. Record competing workloads when sharing
results. Neither run repeats the original stock llama.cpp control.

### Reference checks

Build a shared llama.cpp checkout with Ninja and HIP. Keep its DLLs beside
the probe. Use the matching header and import library from that build. Record
its revision with git rev-parse HEAD. For example, with the reference source
at ..\llama.cpp and its existing build at ..\llama.cpp\build:

~~~powershell
python -m pip install numpy
.\scripts\build_probe.ps1 -LlamaSource ..\llama.cpp -LlamaBuild ..\llama.cpp\build
python tests\run_all_tests.py --quick --probe ..\llama.cpp\build\bin\llama_parity_probe.exe --model-kat "$env:SQUID9070_MODEL_KAT"
~~~

Quick mode requires KAT or 8B. It compares token IDs and produces fresh
reference logits in a temporary directory. The KAT gate requires cosine
similarity above 0.998 and identical top-1. For --full, set all three model
variables, supply the stock probe and put a second probe built with your
patched llama.cpp DLLs in bin-llama-hip-opt/ or supply --opt-probe. The full suite also checks
27B KV modes, patched DLL parity and greedy MTP. Missing required files
produce a nonzero exit. The CPU-only tests need NumPy and no model files.

~~~powershell
python -m unittest discover -s tests -p test_reproduce.py -v
~~~

## Historical measurements

**Hardware:** AMD Radeon RX 9070 XT (`gfx1201`, RDNA 4, 64 CUs / 32 WGPs, 16 GiB GDDR6, `627.85 GB/s` sustained read BW, `136.14 TFLOPS` FP16 GEMM, `15.058 GiB` idle DXGI Local Budget / `13.654–13.671 GiB` active desktop budget) | AMD Ryzen 5 5600 | 32 GiB DDR4 | Windows 11 x64.
**Software:** ROCm/HIP SDK `7.2.60201` (`C:\Program Files\AMD\ROCm\7.2`), `clang++ 21.0.0`, `llama.cpp` HIP `b10975` (`4c9233c03`), `llama.cpp` Vulkan `b12110`.
**Methodology:** Single-user concurrency (`c=1`), 6 repetitions (mean ± std for `llama-bench`; median `[min–max]` + ITL p50/p95 for `squid9070.exe`), Control-Candidate-Control (`C1 -> Cand -> C2`), DXGI dedicated/shared residency verification.

---

## 1. Primary Model: `Huihui-Qwen3.8-27B-abliterated-GSQ-RCO-IQ3_S-mtp.gguf` (`qwen35`, 11.29 GiB)
- **Theoretical `c=1` B=1 Decode Ceiling (`THEORY.md`):** **`53.6 tok/s`** (`11.39 GB` active/tok @ `627.85 GB/s` minus 3% floor).

### 1a. Pure `B=1` Decode & Prefill Throughput (No Speculation, `c=1`, 6 reps)
| Runtime / Config | Load Time | `pp512` (t/s) | `tg128` (t/s) | ITL p50 / p95 | % of `53.6` Ceiling | Delta vs Stock HIP (`26.88`) | Parity (`248,320` logits) |
|------------------|-----------|--------------:|--------------:|--------------:|--------------------:|-----------------------------:|---------------------------|
| Stock `llama.cpp` HIP (`b10975`, graphs ON) | `~10s` | `1061.07` | `26.88 ± 0.35` | `~37.2 ms` | `50.1%` | `1.00×` | Reference |
| Stock `llama.cpp` HIP (`b10975`, `DISABLE_GRAPHS=1`) | `~10s` | `1128.23 ± 15.48` | `29.20 ± 0.05` | `~34.2 ms` | `54.5%` | `+8.6%` | Reference |
| Stock `llama.cpp` Vulkan (`b12110`) | `~11s` | `890.26` | `35.56 ± 0.54` | `~28.1 ms` | `66.3%` | `+32.3%` | Reference |
| **SQUID9070 Patched `ggml-hip.dll` (Lever D1)** | `~10s` | `1199.96 ± 26.00` | `37.12 ± 0.15` | `~26.9 ms` | `69.3%` | `+38.1%` (+4.4% vs VK) | **`cos=1.0000000000, max_diff=0.0`** |
| **SQUID9070 Patched `ggml-hip.dll` (Levers D1+D3)** | `~10s` | **`1240.75 ± 14.89`** | **`37.97 ± 0.06`** | `~26.3 ms` | `70.8%` | **`+41.3%` (+6.8% vs VK)** | `cos=0.9982`, 16/16 top-16 |
| **SQUID9070 Native `squid9070.exe` (`unified_arena_`, `pos=0`)** | **`6.20s`** | `696.45` | **`42.32`** `[42.04–42.73]` | `23.41 / 23.53 ms` | `79.0%` | **`+57.4%` (+19.0% vs VK)** | **`KL=0.0000129, cos=0.999670`** |
| **SQUID9070 Native `squid9070.exe` (`unified_arena_`, `pos=512`, G2-B/C)** | **`6.20s`** | `696.45` | **`42.93`** `[42.32–43.05]` | **`23.27 / 23.32 ms`** | **`80.1%`** (`43.38 t/s` GPU) | **`+59.7%` (+20.7% vs VK, +13.1% vs D1+D3!)** | **`KL=0.0000129, 16/16 top-16`** |

### 1b. Built-in `blk.64` MTP Speculative Decoding (`squid9070.exe`, Clean VRAM, `draft_vocab=32768`, 96 tok, `temp=0`)
| Workload | Standard `B=1` | MTP `K=2` (Accept / tok/pass / Net t/s) | MTP `K=3` (Accept / tok/pass / Net t/s) | Speedup vs Stock HIP (`26.88`) | Speedup vs Vulkan (`35.56`) | Bit-Exact vs Standard |
|----------|---------------:|----------------------------------------:|----------------------------------------:|-------------------------------:|----------------------------:|:---------------------:|
| **Code** (Python binary search + tests) | `42.79 t/s` | `89.7%` / `2.82` / **`59.76 t/s`** | `85.0%` / **`3.56`** / **`70.47 t/s`** | **`2.62×`** | **`1.98×`** | **100% Bit-Exact** |
| **Reasoning** (Bat & ball algebra) | `42.79 t/s` | `81.9%` / `2.59` / **`54.96 t/s`** | `77.6%` / **`3.20`** / **`63.90 t/s`** | **`2.38×`** | **`1.80×`** | **100% Bit-Exact** |
| **Prose** (GPU bandwidth explanation) | `42.19 t/s` | `61.2%` / `2.23` / **`46.90 t/s`** | `43.5%` / `2.29` / `45.41 t/s` | **`1.74×`** | **`1.32×`** | **100% Bit-Exact** |

*(Draft overhead: `~1.34 ms/draft`; exact GDN state rollback on partial reject: `~1.6 ms/rollback`; `DXGI ded = 12.708 GiB < budget = 13.671 GiB`.)*

### 1c. Empirical Context Depth & WDDM Spill Behavior (`Qwen3.8-27B`, Active Desktop `DXGI budget = 13.654–13.671 GiB`)
| Context / KV Type | Stock `llama.cpp` HIP (`b10975`) | SQUID9070 Native `squid9070.exe` (`pp512` / `tg`) | `squid9070` DXGI Ded | Notes |
|-------------------|---------------------------------:|--------------------------------------------------:|---------------------:|-------|
| `4K` `f16` | `27.95 t/s` | **`696.5 / 42.93 t/s`** (`ITL p50 = 23.27 ms`) | `12.214 GiB` | **Full GDDR6 zero-spill speed (`+53.6%` vs stock!)** |
| `8K` `f16` | `~26 t/s` | **`690.8 / 30.88 t/s`** (`ITL p50 = 32.28 ms`) | `12.464 GiB` | Subtle WDDM tail paging begins `>12.35 GiB` on desktop |
| `16K` `f16` | `12.69 t/s` (SPILL) | **`665.9 / 19.72 t/s`** | `12.964 GiB` | **`+55%` faster than stock HIP at 16K FP16** |
| `16K` `q8_0` | `24.79 t/s` | **`680.4 / 30.95 t/s`** (`ITL p50 = 32.28 ms`) | `12.495 GiB` | **`+24.8%` faster than stock HIP at 16K Q8_0 (`KL=0.0000286`)** |
| `32K` `q8_0` | `11.41 t/s` (SPILL) | **`656.2 / 18.15 t/s`** | `13.026 GiB` | **`+59%` faster than stock HIP at 32K Q8_0** |
| `32K` `q4_0` | Spill / Timeout | **`676.5 / 27.20 t/s`** (`ITL p50 = 36.73 ms`) | `12.526 GiB` | **`2.38×` faster than stock 32K `q8_0`; 100% 4K NIAH recall** |
| `64K` `q4_0` | OOM | **`657.1 / 18.10 t/s`** | `13.089 GiB` | Stable execution without OOM |
| `128K` `q4_0` | OOM | **`616.8 / 10.34 t/s`** | `14.214 GiB` | Allocates & runs cleanly without OOM |

---

## 2. Rapid Dev & Native Engine Parity Model: `RedSage-Qwen3-8B-Ins.Q8_0.gguf` (`qwen3`, 8.11 GiB)
- **Theoretical `c=1` Decode Ceiling (`THEORY.md`):** **`78.1 tok/s`** (`7.79 GB` active/tok @ `627.85 GB/s`).

| Runtime / Config | Load Time | `pp512` (t/s) | `tg128` @ `pos=0` | `tg128` @ `pos=512` | `tg128` @ `pos=4096` | ITL p50 / p95 (`pos=0`) | % of Ceiling | DXGI Ded / Budget |
|------------------|-----------|--------------:|------------------:|--------------------:|---------------------:|------------------------:|-------------:|-------------------|
| Stock `llama.cpp` HIP (`b10975`, no-graphs) | `~7.5s` | `4075.80` | `60.40 t/s` | — | — | `~16.5 ms` | `77.3%` | — |
| Stock `llama.cpp` Vulkan (`b12110`) | `7.51s` | `3211.13` | `66.50 t/s` | — | — | `15.06 ms` | `85.1%` | — |
| **SQUID9070 Native `squid9070.exe` (G1-C)** | **`4.92s`** | **`3487.69`** | **`68.01 t/s`** `[67.02–68.11]` | **`65.97 t/s`** | **`60.72 t/s`** | **`14.72 / 14.94 ms`** | **`87.1%`** | **`10.49 / 13.23 GiB` (0 spill)** |

---

## 3. Secondary MoE Models: `KAT-Coder` (`qwen35moe` 35B-A3B, 256 Experts / Top-8 + Shared Expert, 30 GDN + 10 Full-Attn)

### 3a. `KAT-Coder-V2.5-Dev-APEX-dynamic-v2.gguf` (`11.90 GiB`, 100% Zero-Spill GDDR6, `314.5 tok/s` B=1 Ceiling)
| Runtime / Config | Load Time | `pp512` (t/s) | `tg128` / Net t/s | ITL p50 / p95 | % of `314.5` Ceiling | Speedup vs Stock HIP (`84.91`) | Speedup vs Vulkan (`102.41`) | DXGI Ded |
|------------------|----------:|--------------:|------------------:|--------------:|---------------------:|-------------------------------:|-----------------------------:|---------:|
| Stock `llama.cpp` HIP (`b10975`, no-graphs) | `~10s` | `893.59 ± 13.44` | `84.91 ± 3.52` | `~11.78 ms` | `27.0%` | `1.00×` | `0.83×` | — |
| SQUID9070 Patched `ggml-hip.dll` (D1+D3) | `~10s` | `927.16 ± 14.17` | `90.46 ± 4.45` | `~11.05 ms` | `28.8%` | `1.07×` | `0.88×` | — |
| Stock `llama.cpp` Vulkan (`b12110`) | `~11s` | `642.11 ± 12.55` | `102.41 ± 3.66` | `~9.76 ms` | `32.6%` | `1.21×` | `1.00×` | — |
| **SQUID9070 Native `squid9070.exe` (`B=1`, `2K f16`, Pipelined HIP Graph, Wave 3)** | **`6.04s`** | **`1090.27`** | **`174.91`** `[174.56–175.43]` | **`5.717 / 5.746 ms`** | **`55.6%`** | **`2.06×`** | **`1.71×`** | **`12.324 GiB` (0 spill)** |
| **SQUID9070 Native `squid9070.exe` (`B=1`, `8K q8_0`, Wave 6, FP16 router)** | **`5.98s`** | **`1096.03`** | **`171.81`** `[171.58–171.94]` | **`5.819 / 5.847 ms`** | **`54.6%`** | **`2.02×`** | **`1.68×`** | **`12.332 GiB` (0 spill)** |
| **SQUID9070 Native `squid9070.exe` (`B=1`, `16K q8_0`, Wave 6)** | `6.05s` | `1060.71` | **`168.05`** `[166.92–168.05]` | `5.949 / 5.982 ms` | `53.4%` | `1.98×` | `1.64×` | `12.415 GiB` |
| **SQUID9070 Native `squid9070.exe` (`B=1`, `32K q4_0`, Wave 6)** | `6.04s` | `1048.70` | **`169.37`** `[169.27–169.48]` | `5.901 / 5.950 ms` | `53.9%` | **`1.99×`** | **`1.65×`** | `12.425 GiB` |
| **SQUID9070 Native + `--lookup --draft-k 5` (Python Refactoring, 220 tok)** | `6.0s` | — | **`310.51 t/s`** (`2.78 tok/pass`, `58.1%` acc) | — | **`98.7%`** | **`3.66×`** | **`3.03×`** | `12.357 GiB` |
| **SQUID9070 Native + `--lookup --draft-k 7` (Python Bug-Fix Edit, 220 tok)** | `6.0s` | — | **`406.70 t/s`** (`5.95 tok/pass`, `75.8%` acc) | — | **`129.3%`** | **`4.79×`** | **`3.97×`** | `12.396 GiB` |

### 3b. `KAT-Coder-V2.5-Dev-APEX-I-Mini.gguf` (`12.54 GiB`, `376.6 tok/s` B=1 Ceiling)
| Runtime / Config | `pp512` (t/s) | `tg128` (t/s) | ITL p50 / p95 | Speedup vs Stock HIP (`76.83`) | Speedup vs Vulkan (`87.14`) | Notes |
|------------------|--------------:|--------------:|--------------:|-------------------------------:|-----------------------------:|-------|
| Stock `llama.cpp` HIP (`b10975`, clean VRAM, no-graphs) | `880.31 ± 12.52` | `76.83 ± 0.95` | `~13.02 ms` | `1.00×` | `0.88×` | `20.4%` of ceiling |
| SQUID9070 Patched `ggml-hip.dll` (D1+D3) | `863.83 ± 10.56` | `79.36 ± 0.93` | `~12.60 ms` | `1.03×` | `0.91×` | `+8.6%` vs graphs-ON `73.10` |
| Stock `llama.cpp` Vulkan (`b12110`) | `2282.89` | `87.14` | `~11.48 ms` | `1.13×` | `1.00×` | — |
| **SQUID9070 Native `squid9070.exe` (100% VRAM, `2K q4_0`, Pipelined Graph)** | `704.33` | **`154.02`** `[152.98–154.19]` | `6.495 / 6.537 ms` | **`2.00×`** | **`1.77×`** | `dxgi_ded = 12.930 GiB` (WDDM tail paging `>12.4 GiB` on `blk.39`) |
| **SQUID9070 Native `squid9070.exe` (`--host-embd`, `2K q4_0`, Pipelined Graph)** | **`820.31`** | **`160.83`** `[159.76–160.91]` | **`6.215 / 6.272 ms`** | **`2.09×`** | **`1.85×`** | `dxgi_ded = 12.692–12.727 GiB` (`token_embd` 218 MiB lookup table in pinned host RAM) |

---

## 4. Per-Operator Async HIP-Event Decode Profiles
1. **`Qwen3.8-27B` (`squid9070.exe`, `unified_arena_`, `pos=512`, `23.05 ms` total = `43.38 t/s` GPU):**
   - `ffn_gate_up(64L)`: `9.16 ms` (`39.7%`) | `ffn_down(64L)`: `5.17 ms` (`22.4%`) | `gdn_qkv_g(48L)`: `3.02 ms` (`13.1%`) | `gdn_out(48L)`: `1.74 ms` (`7.6%`) | `lm_head_q4k`: **`1.17 ms` (`611 GB/s`, `97.3%` GDDR6!)** | `rmsnorm_q8`: `0.96 ms` (`4.2%`) | `fa_qkv(16L)`: `0.83 ms` (`3.6%`) | `fa_o(16L)`: `0.37 ms` (`1.6%`) | `gdn_recur(48L)`: **`0.31 ms` (`1.4%`, down `39.4×` from `12.22 ms`!)** | `fa_flash(16L)`: `0.18 ms` (`0.8%`) | `gdn_ab_bf16(48L)`: **`0.11 ms` (`0.5%`, down `25.2×` from `2.77 ms`!)** | `ffn_swiglu(64L)`: `0.06 ms` (`0.2%`).
2. **`KAT-Coder APEX-dynamic-v2` (`squid9070.exe`, zero-distortion category profile, `pos=512`, `4.969 ms` GPU sum = `201.24 t/s`):**
   - `moe_all(40L)`: `1.497 ms` (`378 GB/s`) | `gdn_qkv_gate_ab(30L)`: `1.191 ms` (`520 GB/s`) | `lm_head_q6k`: **`0.680 ms` (`613 GB/s`, `97.6%` GDDR6!)** | `gdn_out(30L)`: `0.381 ms` (`541 GB/s`) | `rmsnorm_q8(81L)`: `0.334 ms` (halved by fused `norm+router`!) | `fa_qkv_fused(10L)`: `0.323 ms` (`480 GB/s`) | `gdn_conv_recur_q8(30L)`: `0.316 ms` | `fa_flash(10L)`: `0.153 ms` | `fa_o(10L)`: `0.092 ms`.
   - Early-vs-tail residency proof: `APEX-dynamic-v2` (`12.33 GiB`) `blk.0 moe = 0.045 ms` vs `blk.39 moe = 0.044 ms` (**0% WDDM eviction!**); `APEX-I-Mini` (`12.95 GiB`) `blk.0 moe = 0.045 ms` vs `blk.39 moe = 0.454 ms` (**10.1× WDDM tail eviction above `12.4 GiB` on desktop!**).
3. **`RedSage-Qwen3-8B` (`squid9070.exe`, `pos=512`):** `lm_head` (`610.2 GB/s`), `ffn_gu_swiglu` (`602.0 GB/s`), `wo_gemv` (`552.0 GB/s`), `qkv_gemv` (`545.9 GB/s`), `ffn_down` (`500.5 GB/s`), `flash_dec` (`1.065 ms`, down `3.5×`).
