# SQUID9070 — Status & Checkpoint

**Last Updated:** 2026-11-26
**Current Phase:** **ALL PHASES (0, A, B, C, D, E, F, G, H) COMPLETE & VERIFIED ON CLEAN DEDICATED VRAM!**

## Final Verified Headline Results (RX 9070 XT `gfx1201`, Windows 11, ROCm 7.2)
- **Primary Model `Qwen3.8-27B IQ3_S-mtp` (`53.6 t/s` B=1 ceiling):**
  - Stock `llama.cpp` HIP (`b10975`): `26.88 t/s` (graphs ON) / `29.20 t/s` (no-graphs) | Stock Vulkan: `35.56 t/s`.
  - **SQUID9070 Patched `ggml-hip.dll` (Levers D1+D3):** **`37.97 ± 0.06 t/s`** (`+41.3%` vs stock HIP, `+6.8%` vs Vulkan), **`pp512 = 1240.75 ± 14.89 t/s`** (`+39.4%` vs Vulkan).
  - **SQUID9070 Native `squid9070.exe` (1-`hipMalloc` `unified_arena_`, `B=1`):** **`42.93 t/s` (`[42.32–43.05]`, `ITL p50=23.27 ms`, `80.1%` ceiling, `+59.7%` vs stock HIP, `+20.7%` vs Vulkan!)**, `pp512 = 696.45 t/s`, cold load **`6.20s`**, `KL = 0.0000129`, **0 VGPR scratch spills in ISA**.
  - **SQUID9070 Native `squid9070.exe` + Lossless Built-in `blk.64` MTP + Exact GDN Rollback (`100%` bit-exact greedy!):**
    - **Code (`K=3`, `85.0%` accept, `3.56 tok/pass`):** **`70.47 t/s`** (**`2.62×` stock HIP, `1.98×` Vulkan!**)
    - **Reasoning (`K=3`, `77.6%` accept, `3.20 tok/pass`):** **`63.90 t/s`** (**`2.38×` stock HIP, `1.80×` Vulkan!**)
    - **Prose (`K=2`, `61.2%` accept, `2.23 tok/pass`):** **`46.90 t/s`** (**`1.74×` stock HIP, `1.32×` Vulkan!**)
  - **Long Context (`f16` / `q8_0` / `q4_0` KV):** `30.95 t/s` @ `16K q8_0` (`+24.8%` vs stock), `27.20 t/s` @ `32K q4_0` (vs stock crash/timeout), runs cleanly up to `128K q4_0` without OOM, **100% 4K NIAH recall** across all three formats.
- **Rapid Dev Model `RedSage-Qwen3-8B Q8_0` (`78.1 t/s` ceiling):**
  - **SQUID9070 Native `squid9070.exe`:** **`68.01 t/s`** (`87.1%` ceiling, `+12.6%` vs stock HIP `60.40`, `+2.3%` vs Vulkan `66.50`), `pp512 = 3487.69 t/s`, `4.92s` load, `cos = 0.999982`, 0 spill.
- **Secondary MoE Models `KAT-Coder 35B-A3B` (`qwen35moe`, Milestone G3 COMPLETE!):**
  - **`KAT-Coder-V2.5-Dev-APEX-dynamic-v2.gguf` (`11.90 GiB`, 100% Zero-Spill GDDR6, `314.5 t/s` B=1 ceiling):**
    - Stock `llama.cpp` HIP (`b10975`): `84.91 ± 3.52 t/s` | Stock Vulkan (`b12110`): `102.41 ± 3.66 t/s`.
    - **SQUID9070 Native `squid9070.exe` (`B=1`, Pipelined HIP Graph, 0 ISA spills):** **`174.91 t/s`** @ `2K f16` (`ITL p50 = 5.717 ms`), **`171.81 t/s`** @ `8K q8_0`, **`169.37 t/s`** @ `32K q4_0` (**`2.06×` stock HIP, `+71%` Vulkan!**), `lm_head_q6k = 613 GB/s`, `cos = 0.998666`.
    - **SQUID9070 Native + Lossless `--lookup` (Hoisted `B=8` Verify + `0.89 ms` L3 GDN Rollback):** **`310.51 t/s`** on Python Refactoring (`K=5`, `2.78 tok/pass`, **`3.66×` stock HIP**) and **`406.70 t/s`** on Python Bug-Fix Editing (`K=7`, `5.95 tok/pass`, `75.8%` accept — **`4.79×` stock HIP, `3.97×` Vulkan, EXCEEDING BOTH THE `314.5` AND `376.6 t/s` B=1 CEILINGS!!**).
  - **`KAT-Coder-V2.5-Dev-APEX-I-Mini.gguf` (`12.54 GiB`, `376.6 t/s` B=1 ceiling):**
    - Stock HIP: `76.83 t/s` | Stock Vulkan: `87.14 t/s` | Patched `ggml-hip.dll`: `79.36 t/s`.
    - **SQUID9070 Native `squid9070.exe`:** **`154.02 t/s`** (100% VRAM, **`2.00×` HIP**) and **`160.83 t/s`** (`--host-embd`, **`2.09×` HIP**; tail `blk.39` hits Windows 11 desktop WDDM eviction cliff `>12.4 GiB`).
- **OpenAI HTTP/SSE Server (`squid9070.exe serve`):** Live-verified `/v1/models` and `/v1/chat/completions` (JSON + streaming SSE) across `qwen3`, `qwen35`, and `qwen35moe`.
