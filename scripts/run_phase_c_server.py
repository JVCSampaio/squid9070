#!/usr/bin/env python3
"""Phase C Part 2: End-to-End OpenAI HTTP/SSE Server Baselines (HIP vs Vulkan + MTP probe)
Measures >=6 real-world prompts (code, reasoning, prose, systems, script, agent_replay),
cold prefill, warm prefix cache, needle retrieval, median & p95 ITL, TTFT, and dedicated VRAM peak.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HARNESS = os.path.join(ROOT, "scripts", "bench_harness.py")
HIP_SRV = os.environ.get("LLAMA_HIP_SERVER", "llama-server")
VK_SRV  = os.environ.get("LLAMA_VK_SERVER", "llama-server")
M_PRI   = os.environ.get("SQUID9070_MODEL_27B", "")
M_DEV   = os.environ.get("SQUID9070_MODEL_8B", "")


def run_cfg(args):
    cmd = [sys.executable, HARNESS] + args
    print(f"\n=== Running: {' '.join(args[:4])} ===", flush=True)
    subprocess.run(cmd, check=False)


def main():
    # 1. Primary Qwen3.8-27B IQ3_S-mtp — HIP stock (graphs ON)
    run_cfg([
        "--name", "phase_c_hip_qwen38_27b_f16_8k",
        "--backend", "llama-rocm-stock-b10975",
        "--server", HIP_SRV, "--model", M_PRI,
        "--ctx", "8192", "--reps", "6", "--max-tokens", "192",
        "--prefill-lengths", "2048", "4096", "--no-think",
    ])
    # 2. Primary Qwen3.8-27B IQ3_S-mtp — HIP (graphs OFF — Phase A/C lever!)
    run_cfg([
        "--name", "phase_c_hip_qwen38_27b_nographs_8k",
        "--backend", "llama-rocm-stock-b10975-nographs",
        "--server", HIP_SRV, "--model", M_PRI,
        "--ctx", "8192", "--reps", "6", "--max-tokens", "192",
        "--prefill-lengths", "2048", "4096", "--no-think", "--no-graphs",
    ])
    # 3. Primary Qwen3.8-27B IQ3_S-mtp — Vulkan b12110
    run_cfg([
        "--name", "phase_c_vk_qwen38_27b_f16_8k",
        "--backend", "llama-vulkan-b12110",
        "--server", VK_SRV, "--model", M_PRI,
        "--ctx", "8192", "--reps", "6", "--max-tokens", "192",
        "--prefill-lengths", "2048", "4096", "--no-think",
    ])
    # 4. Primary Qwen3.8-27B IQ3_S-mtp — HIP + built-in MTP (--mtp)
    run_cfg([
        "--name", "phase_c_hip_qwen38_27b_mtp_8k",
        "--backend", "llama-rocm-stock-b10975-mtp",
        "--server", HIP_SRV, "--model", M_PRI,
        "--ctx", "8192", "--reps", "6", "--max-tokens", "192",
        "--prefill-lengths", "2048", "--no-think", "--no-graphs",
        "--extra-args", "--mtp", "--draft-max", "3",
    ])
    # 5. Rapid Dev RedSage-Qwen3-8B Q8_0 — HIP vs Vulkan
    run_cfg([
        "--name", "phase_c_hip_qwen3_8b_8k",
        "--backend", "llama-rocm-stock-b10975-nographs",
        "--server", HIP_SRV, "--model", M_DEV,
        "--ctx", "8192", "--reps", "6", "--max-tokens", "192",
        "--prefill-lengths", "2048", "4096", "--no-think", "--no-graphs",
    ])
    run_cfg([
        "--name", "phase_c_vk_qwen3_8b_8k",
        "--backend", "llama-vulkan-b12110",
        "--server", VK_SRV, "--model", M_DEV,
        "--ctx", "8192", "--reps", "6", "--max-tokens", "192",
        "--prefill-lengths", "2048", "4096", "--no-think",
    ])


if __name__ == "__main__":
    main()
