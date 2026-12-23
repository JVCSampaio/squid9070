# squid9070

A single-user LLM inference engine written for one GPU: the AMD Radeon RX 9070 XT
(RDNA 4, `gfx1201`, 16 GiB GDDR6, Wave32) on native Windows 11 and ROCm 7.2.

C++20 and HIP, no framework. Every kernel and memory layout starts from a measured
ceiling on this card (627.85 GB/s sustained GDDR6, 3.79 TB/s Infinity Cache), and
every speedup is gated on logit parity with stock `llama.cpp`.

The method follows [`squid5090`](https://github.com/tensorfish/squid5090)
(roofline first, one lever per experiment, control-candidate-control trials),
applied to RDNA 4 instead of carried over from CUDA.

## First run

From the repository root, use Python 3.10+ to preview the KAT-Coder command. This prints the executable, model path and benchmark options without loading weights or running the GPU.

```powershell
python scripts\reproduce.py kat --dry-run
```

## Build

Requires an RDNA 4 GPU, Windows 11, the ROCm 7.2 HIP SDK and MSVC build tools.
The test suite also needs Python 3.10+ with NumPy.

```powershell
.\scripts\build_all.ps1 -CheckIsa
```

Copy `amdhip64_7.dll`, `rocblas.dll` and `rocblas\library\` from ROCm 7.2 next to
`bin\squid9070.exe`, and keep the repository out of paths that contain `;`.

### Check the build

With a supported GGUF in the working directory as `model.gguf`, run one short decode to check that the model loads and the GPU produces tokens.

```powershell
.\bin\squid9070.exe bench -m .\model.gguf -c 8192 --kv-type q8_0 --pp 512 --tg 128 --reps 1
```

## Reproduce the KAT-Coder run

After the [build](#build), point the runner at the local GGUF. It checks the
SHA-256 of the weights, runs six repetitions and saves a timestamped JSON report.

```powershell
$model = Read-Host "Full path to KAT-Coder-V2.5-Dev-APEX-dynamic-v2.gguf"
python scripts\reproduce.py kat --model $model
```

[All three presets and reference checks](BENCHMARKS.md#reproduce-a-run)

A [repeat run on December 12](benchmarks/kat-2026-12-12.json) measured
**169.92 tokens/s** (169.02–170.25) on the RX 9070 XT. The figures below
come from the original benchmark campaign.

## Results

Batch size 1 decode, no speculation, weights fully resident in VRAM. Baselines are
stock `llama.cpp` HIP (`b10975`) and Vulkan (`b12110`) on the same card, 6 runs each.

| Model | Stock HIP | Vulkan | squid9070 | vs HIP | Roofline | Parity vs `llama.cpp` |
|---|---:|---:|---:|---:|---:|---|
| KAT-Coder 35B-A3B, MoE (`qwen35moe`, 11.90 GiB) | 84.91 t/s | 102.41 t/s | 174.91 t/s | 2.06× | 55.6 % | cos 0.998666, top-1 exact |
| Qwen3.8-27B IQ3_S, hybrid GDN (`qwen35`, 11.29 GiB) | 26.88 t/s | 35.56 t/s | 42.93 t/s | 1.60× | 80.1 % | KL 1.29e-5, top-16 16/16 |
| RedSage-Qwen3-8B Q8_0, dense (`qwen3`, 8.11 GiB) | 60.40 t/s | 66.50 t/s | 68.01 t/s | 1.13× | 87.1 % | cos 0.999982, 32/32 greedy |

Lossless speculative decoding, verified against the target model at `temp=0`:

| Model and mode | Workload | Tokens per pass | Throughput | vs stock HIP |
|---|---|---:|---:|---:|
| KAT-Coder, prompt lookup, `k=7` | Python bug fix | 5.95 | 406.70 t/s | 4.79× |
| KAT-Coder, prompt lookup, `k=5` | Python refactor | 2.78 | 310.51 t/s | 3.66× |
| Qwen3.8-27B, built-in MTP head, `k=3` | Code | 3.56 | 70.47 t/s | 2.62× |
| Qwen3.8-27B, built-in MTP head, `k=2` | Prose | 2.23 | 46.90 t/s | 1.74× |

Speculative numbers depend on the workload. They are reported apart from pure
decode and never mixed into the table above. Full sweeps, context-depth curves and
per-operator profiles are in [BENCHMARKS.md](BENCHMARKS.md); parity tables are in
[QUALITY.md](QUALITY.md).

## What I found on RDNA 4 and Windows

**One allocation, or the driver demotes the rest.** Under WDDM, splitting weights
and KV cache across several `hipMalloc` calls silently demotes the secondary
allocations. On the 27B model: 10 allocations ran at 12.68 t/s, 3 at 30.76 t/s,
one arena at 42.93 t/s. The GDN kernel alone went from 12.22 ms to 0.31 ms.
`lm_head` then reads at 611–613 GB/s, 97.6 % of measured bandwidth.

**A 12.4 GiB cliff under an active desktop.** DXGI reports 13.67 GiB available,
but beyond about 12.4 GiB WDDM evicts the tail of the arena over PCIe. A 12.33 GiB
model runs its first and last layers in 0.045 ms and 0.044 ms; a 12.95 GiB model
runs its last layer 10.1× slower.

**Graph launches that actually reach the GPU.** `hipGraphLaunch` on Windows sits in
the user-mode command buffer until something flushes it. Calling `hipStreamQuery`
right after launch and polling a mapped pinned ring instead of
`hipStreamSynchronize` holds 5.717 ms per token, p95 5.746 ms.

**State rollback inside the Infinity Cache.** The MoE model's recurrent GDN state
is 30 MiB, which fits in the 64 MiB L3. Rolling it back after a rejected draft
takes about 0.85 ms, which is what makes prompt-lookup speculation pay off.

**No register spills.** `build_all.ps1 -CheckIsa` compiles every kernel unit to
ISA and fails the build if any kernel uses scratch memory.

Experiments that lost are kept in [EXPERIMENTS.md](EXPERIMENTS.md) and
[ledger.jsonl](ledger.jsonl): caching the IQ3_S grid in LDS (−11 %, bank
conflicts), non-temporal weight loads (−9.6 %, lost L1 reuse), and two occupancy
regressions in the MoE path.

## Upstream

Two of the kernel changes are general enough for `llama.cpp` and live in
[patches/](patches/), rebased on `b11829`:

- Register-only sign negation for the IQ2 and IQ3 quant formats: −22.4 % VALU on
  RDNA 4, +22.6 % IQ3_S GEMV bandwidth, bit-exact over all 2,228,224 grid and sign
  combinations. Open as
  [ggml-org/llama.cpp#33207](https://github.com/ggml-org/llama.cpp/pull/33207).
- 128-bit coalesced loads in the gated delta net kernel: 51 to 3 load
  instructions, +14 % to +32 % prefill.

Both compile cleanly for `gfx1201`, `gfx1200`, `gfx1151`, `gfx1100`, `gfx1030`
and `gfx942`.

## Supported models

- `qwen3`: dense transformer, Q8_0 weights repacked for coalesced reads, rocBLAS
  FP16 prefill.
- `qwen35`: hybrid gated delta net and full attention; 12 quant formats; built-in
  MTP speculative head; FP16, Q8_0 or Q4_0 KV cache up to 128K context.
- `qwen35moe`: 256 experts, top-8 routing plus shared expert; fused router and
  quantization; batched draft verification for prompt lookup.

An OpenAI-compatible HTTP server (`/v1/chat/completions` with SSE,
`/v1/completions`, `/v1/models`) is built in, on Winsock with no extra dependency.

## Usage

```powershell
# Decode benchmark
.\bin\squid9070.exe bench -m model.gguf -c 8192 --kv-type q8_0 --pp 512 --tg 128 --reps 6

# Generation with prompt-lookup speculation
.\bin\squid9070.exe generate -m model.gguf -c 8192 --kv-type q8_0 --lookup --draft-k 7 -f benchmarks\prompt_bugfix.txt -n 220 --temp 0

# Generation with the model's MTP head
.\bin\squid9070.exe generate -m model.gguf -c 4096 --chat --no-think --mtp --draft-k 3 --draft-vocab 32768 --lookup -p "Write a binary search in Python." -n 256 --temp 0

# Local server
.\bin\squid9070.exe serve -m model.gguf -c 8192 --kv-type q8_0 --port 8080

# Full regression suite (see BENCHMARKS.md for required probes and weights)
python tests\run_all_tests.py --full
```

For the three decode presets, model names, reference checks and JSON reports,
see [Reproduce a run](BENCHMARKS.md#reproduce-a-run).

## Repository

| Path | Contents |
|---|---|
| [src/](src/) | Runtime: GGUF loader, tokenizer, VRAM arena, HTTP server, one engine per architecture |
| [kernels/hip/](kernels/hip/) | `gfx1201` kernels and the GEMV lab used to find them |
| [patches/](patches/) | `llama.cpp` patches and how to apply them |
| [HARDWARE.md](HARDWARE.md) | Measured bandwidth, cache and WMMA ceilings for the RX 9070 XT |
| [THEORY.md](THEORY.md) | Roofline: bytes per token and decode ceiling per model |
| [BENCHMARKS.md](BENCHMARKS.md) | Every benchmark table and how it was run |
| [QUALITY.md](QUALITY.md) | Tokenizer, logit and speculative-decoding parity |
| [EXPERIMENTS.md](EXPERIMENTS.md) | Every experiment, kept or reverted |

## License

MIT.
