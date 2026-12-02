#!/usr/bin/env python3
"""Phase C Part 1: Serialized llama-bench HIP (gfx1201 b10975) vs Vulkan (b12110) baseline suite."""
import json
import os
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HIP_BENCH = os.environ.get("LLAMA_HIP_BENCH", "llama-bench")
VK_BENCH  = os.environ.get("LLAMA_VK_BENCH", "llama-bench")

MODELS = {
    "qwen38_27b_iq3s_mtp": os.environ.get("SQUID9070_MODEL_27B", ""),
    "kat_35b_a3b_moe":     os.environ.get("SQUID9070_MODEL_KAT", ""),
    "redsage_qwen3_8b_q8": os.environ.get("SQUID9070_MODEL_8B", ""),
}


def run_one(label, exe, args, env_extra=None):
    cmd = [exe] + args + ["-o", "json"]
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    t0 = time.perf_counter()
    print(f"\n>>> [{label}] {' '.join(cmd)}", flush=True)
    p = subprocess.run(cmd, cwd=os.path.dirname(exe), env=env, capture_output=True, text=True, timeout=600)
    dt = time.perf_counter() - t0
    if p.returncode != 0:
        print(f"  FAILED rc={p.returncode} ({dt:.1f}s)\n  STDERR: {p.stderr[-500:]}", flush=True)
        return {"label": label, "ok": False, "rc": p.returncode, "stderr": p.stderr[-1000:]}
    try:
        rows = json.loads(p.stdout)
    except Exception as e:
        print(f"  JSON parse err: {e}\n  STDOUT: {p.stdout[-500:]}", flush=True)
        return {"label": label, "ok": False, "error": str(e), "stdout": p.stdout[-500:]}
    for r in rows:
        test = f"pp{r['n_prompt']}" if r["n_prompt"] > 0 and r["n_gen"] == 0 else f"tg{r['n_gen']}"
        print(f"  {test:6s} d={r['n_depth']:5d} fa={r['flash_attn']} ctk={r['type_k']:4s} ctv={r['type_v']:4s} -> {r['avg_ts']:8.2f} +- {r['stddev_ts']:5.2f} t/s (samples={r.get('samples_ts', [])})", flush=True)
    return {"label": label, "ok": True, "elapsed_s": round(dt, 2), "rows": rows}


def main():
    results = []
    m_pri = MODELS["qwen38_27b_iq3s_mtp"]
    m_moe = MODELS["kat_35b_a3b_moe"]
    m_dev = MODELS["redsage_qwen3_8b_q8"]

    # 1. Primary model: Qwen3.8-27B IQ3_S-mtp — HIP vs Vulkan (fa=1, r=6, pp512, pp2048, tg128)
    results.append(run_one("hip_qwen38_27b_fa1", HIP_BENCH, ["-m", m_pri, "-ngl", "999", "-fa", "1", "-p", "512,2048", "-n", "128", "-r", "6"]))
    results.append(run_one("vk_qwen38_27b_fa1",  VK_BENCH,  ["-m", m_pri, "-ngl", "999", "-fa", "1", "-p", "512,2048", "-n", "128", "-r", "6"]))

    # 2. Primary model: HIP Graphs OFF vs ON ablation & FlashAttn OFF vs ON
    results.append(run_one("hip_qwen38_27b_fa1_nographs", HIP_BENCH, ["-m", m_pri, "-ngl", "999", "-fa", "1", "-p", "512", "-n", "128", "-r", "6"],
                           env_extra={"GGML_CUDA_DISABLE_GRAPHS": "1", "GGML_HIP_DISABLE_GRAPHS": "1"}))
    results.append(run_one("hip_qwen38_27b_fa0", HIP_BENCH, ["-m", m_pri, "-ngl", "999", "-fa", "0", "-p", "512", "-n", "128", "-r", "6"]))

    # 3. Primary model: Context depth scaling (4K, 16K, 32K) + KV quant (f16 vs q8_0 vs q4_0) on HIP
    results.append(run_one("hip_qwen38_27b_depth_f16",  HIP_BENCH, ["-m", m_pri, "-ngl", "999", "-fa", "1", "-p", "0", "-n", "64", "-d", "4096,16384", "-r", "4"]))
    results.append(run_one("hip_qwen38_27b_depth_q8",   HIP_BENCH, ["-m", m_pri, "-ngl", "999", "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0", "-p", "0", "-n", "64", "-d", "4096,16384,32768", "-r", "4"]))
    results.append(run_one("hip_qwen38_27b_depth_q4",   HIP_BENCH, ["-m", m_pri, "-ngl", "999", "-fa", "1", "-ctk", "q4_0", "-ctv", "q4_0", "-p", "0", "-n", "64", "-d", "4096,16384,32768,65536", "-r", "4"]))

    # 4. Secondary MoE: KAT-Coder 35B-A3B — HIP vs Vulkan (r=6)
    results.append(run_one("hip_kat_35b_moe_fa1", HIP_BENCH, ["-m", m_moe, "-ngl", "999", "-fa", "1", "-p", "512", "-n", "128", "-r", "6"]))
    results.append(run_one("vk_kat_35b_moe_fa1",  VK_BENCH,  ["-m", m_moe, "-ngl", "999", "-fa", "1", "-p", "512", "-n", "128", "-r", "6"]))

    # 5. Rapid Dev / Parity: RedSage-Qwen3-8B Q8_0 — HIP vs Vulkan (r=6)
    results.append(run_one("hip_qwen3_8b_q8_fa1", HIP_BENCH, ["-m", m_dev, "-ngl", "999", "-fa", "1", "-p", "512", "-n", "128", "-r", "6"]))
    results.append(run_one("vk_qwen3_8b_q8_fa1",  VK_BENCH,  ["-m", m_dev, "-ngl", "999", "-fa", "1", "-p", "512", "-n", "128", "-r", "6"]))

    out_path = os.path.join(ROOT, "benchmarks", "phase_c_llamabench.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_path}", flush=True)


if __name__ == "__main__":
    main()
