# SQUID9070 — Persistent Agent Instructions

## Mission
Build, characterize, benchmark, validate, and iteratively optimize the fastest practical single-user (`c=1`) LLM inference engine specifically engineered for **AMD Radeon RX 9070 XT (RDNA 4, `gfx1201`, 16 GiB GDDR6, 32 WGPs / 64 CUs, Wave32)** on native **Windows 11 + HIP/ROCm 7.2**.

## Hard Rules
1. **Hardware specialization:** Target `gfx1201` (RDNA 4) natively. Translate principles from `references/squid5090` and `references/inference-skill`, NEVER NVIDIA PTX/warp assumptions blindly.
   - Wavefront size is **Wave32** on RDNA 4 (`multiProcessorCount = 32` WGPs = 64 CUs, 64 KiB LDS/WGP, 8 MiB L2 + 64 MiB Infinity Cache, 256-bit GDDR6 640 GB/s spec).
   - Native RDNA 4 WMMA instructions (`*_w32_gfx12`) do **not** mirror A/B across half-waves (unlike RDNA 3): lanes `0..15` hold `K[0..7]` and lanes `16..31` hold `K[8..15]`.
2. **ROCm 7.2 vs TheRock isolation:**
   - Do **NOT** mix DLLs between `C:\Program Files\AMD\ROCm\7.2` (HIP 7.2, clang 21) and `C:\TheRock\build` (HIP 7.14, clang 23). Mixing causes `0xC0000005` in `amdhip64_7.dll`.
   - Use `C:\Program Files\AMD\ROCm\7.2\bin\hipcc.exe` / `clang++.exe` with `ROCM_PATH=C:\Program Files\AMD\ROCm\7.2` and ROCm 7.2 DLLs colocated for reproducible native Windows builds.
3. **Methodology (`references/inference-skill/skills/inference-optimisation/SKILL.md`):**
   - Measure hardware ceilings first (`HARDWARE.md`, `THEORY.md`).
   - One isolated lever per experiment; derive each config from current best.
   - Control-Candidate-Control (CCC) serial trials, >=6 decode samples per run, report medians + min/max + p95 ITL.
   - Accept only if candidate beats both neighbouring controls and regresses no other metric by >3%, while passing all correctness gates.
   - Log every experiment (including negative/reverted results) in `PLAN.md`, `EXPERIMENTS.md`, and `ledger.jsonl`.
4. **Correctness & Safety:**
   - Never modify or delete original GGUF model files.
   - Keep dedicated VRAM application footprint strictly <= 14.0 GiB initially (adjust only with verified zero shared-memory spill).
   - Never fabricate benchmark numbers or claim zero spill without checking dedicated + shared GPU memory.
   - Never overclock, undervolt, modify GPU BIOS, disable TDR/security, or touch system-wide settings.
   - Keep `STATUS.md` updated at every phase boundary so another agent can resume immediately.

## Key Paths & Environment Variables
- Project root: repository root (`squid9070/`)
- ROCm 7.2 HIP SDK: `$env:ROCM_PATH` (default `C:\Program Files\AMD\ROCm\7.2`)
- Build tools: `cmake`, `ninja`, and MSVC Build Tools on `PATH`
- Reference baselines (optional, for parity/comparison scripts):
  - `LLAMA_HIP_BENCH` / `LLAMA_HIP_SERVER`: stock `llama.cpp` HIP build (`b10975`, `4c9233c0`)
  - `LLAMA_VK_BENCH` / `LLAMA_VK_SERVER`: stock `llama.cpp` Vulkan build (`b12110`)
- Local GGUF models (read-only, supplied via CLI flags or environment variables):
  - `SQUID9070_MODEL_27B`: `Huihui-Qwen3.8-27B-abliterated-GSQ-RCO-IQ3_S-mtp.gguf`
  - `SQUID9070_MODEL_KAT`: `KAT-Coder-V2.5-Dev-APEX-dynamic-v2.gguf` (or `KAT-Coder-V2.5-Dev-APEX-I-Mini.gguf`)
  - `SQUID9070_MODEL_8B`: `RedSage-Qwen3-8B-Ins.Q8_0.gguf`
