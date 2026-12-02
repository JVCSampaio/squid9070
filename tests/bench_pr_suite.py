#!/usr/bin/env python3
"""Multi-model, multi-quantization A/B benchmark suite for llama.cpp HIP PR #1 (D1+D3) & PR #2 (WDDM Arena + Graph Kick).

Evaluates:
  - Stock llama.cpp HIP (graphs ON / OFF)
  - PR #1 (D1 SWAR + L0 Sign LUT + D3 float4 GDN)
  - PR #2A (Windows WDDM Single-hipMalloc Arena)
  - PR #2B (Windows WDDM hipStreamQuery Graph Kick)

Pass model paths via environment variables:
  SQUID9070_MODEL_27B  (Qwen3.8-27B IQ3_S-mtp — IQ3_S/IQ2_*/IQ4_XS + GDN)
  SQUID9070_MODEL_KAT  (KAT-Coder 35B-A3B dynamic-v2 — MoE Q2_K/Q3_K/Q4_K/Q6_K + GDN)
  SQUID9070_MODEL_8B   (RedSage-Qwen3-8B Q8_0 — Dense Q8_0, zero-regression check)
  SQUID9070_MODEL_4B   (Kev-4B Q8_0 — Dense Q8_0 + GDN, isolates D3)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def win_short(p: Path) -> str:
    if os.name == "nt":
        try:
            import ctypes
            buf = ctypes.create_unicode_buffer(512)
            if ctypes.windll.kernel32.GetShortPathNameW(str(p), buf, 512):
                return buf.value
        except Exception:
            pass
    return str(p)


def run_bench(label: str, exe: str, mpath: str, env_extra: dict[str, str], reps: int) -> dict | None:
    env = os.environ.copy()
    for k in [
        "GGML_HIP_DISABLE_GRAPHS",
        "GGML_CUDA_DISABLE_GRAPHS",
        "GGML_HIP_WIN_ARENA_MB",
        "GGML_HIP_GRAPH_KICK",
        "GGML_HIP_TRACE_ALLOC",
    ]:
        env.pop(k, None)
    env.update(env_extra)
    cmd = [exe, "-m", mpath, "-ngl", "999", "-fa", "1", "-p", "512", "-n", "128", "-r", str(reps), "-o", "json"]
    p = subprocess.run(cmd, cwd=os.path.dirname(exe), env=env, capture_output=True, text=True, timeout=360)
    if p.returncode != 0:
        print(f"  [{label:36s}] FAILED rc={p.returncode}: {p.stderr[-250:].strip()}", flush=True)
        return None
    rows = json.loads(p.stdout)
    pp = next((r for r in rows if r["n_prompt"] > 0 and r["n_gen"] == 0), None)
    tg = next((r for r in rows if r["n_gen"] > 0 and r["n_prompt"] == 0), None)
    pp_s = f"{pp['avg_ts']:7.2f} +- {pp['stddev_ts']:5.2f}" if pp else "N/A"
    tg_s = f"{tg['avg_ts']:7.2f} +- {tg['stddev_ts']:5.2f}" if tg else "N/A"
    print(f"  [{label:36s}] pp512={pp_s}  tg128={tg_s}", flush=True)
    return {
        "label": label,
        "pp512": round(pp["avg_ts"], 2) if pp else None,
        "pp512_std": round(pp["stddev_ts"], 2) if pp else None,
        "tg128": round(tg["avg_ts"], 2) if tg else None,
        "tg128_std": round(tg["stddev_ts"], 2) if tg else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--trace", action="store_true")
    args = ap.parse_args()

    root = Path(win_short(Path(__file__).resolve().parent.parent))
    exe_opt = str(root / "bin-llama-hip-opt" / "llama-bench.exe")
    exe_stk = str(root / "bin-llama-hip-stk" / "llama-bench.exe")

    specs = [
        ("qwen38_27b_iq3s", "SQUID9070_MODEL_27B", "12300"),
        ("kat_35b_moe",     "SQUID9070_MODEL_KAT", "12300"),
        ("qwen3_8b_q8",     "SQUID9070_MODEL_8B",  "10500"),
        ("kev_4b_q8_gdn",   "SQUID9070_MODEL_4B",  "6500"),
    ]

    models = [(tag, os.environ.get(ek, ""), mb) for tag, ek, mb in specs if os.environ.get(ek, "") and os.path.isfile(os.environ.get(ek, ""))]
    if not models:
        print("No models found. Set SQUID9070_MODEL_27B / _KAT / _8B / _4B.", file=sys.stderr)
        return 1

    if args.trace:
        print(f"=== ALLOC TRACE ({models[0][0]}, raw hipMalloc) ===", flush=True)
        env_t = os.environ.copy()
        env_t["GGML_HIP_TRACE_ALLOC"] = "1"
        env_t["GGML_HIP_DISABLE_GRAPHS"] = "1"
        env_t["GGML_CUDA_DISABLE_GRAPHS"] = "1"
        p = subprocess.run(
            [exe_opt, "-m", models[0][1], "-ngl", "999", "-fa", "1", "-p", "0", "-n", "8", "-r", "1"],
            cwd=os.path.dirname(exe_opt), env=env_t, capture_output=True, text=True, timeout=180,
        )
        for line in (p.stderr + "\n" + p.stdout).splitlines():
            if "hipMalloc" in line or "win_arena" in line:
                print("  TRACE:", line, flush=True)

    all_results = {}
    for tag, mpath, arena_mb in models:
        print(f"\n=== MODEL: {tag} (arena={arena_mb} MiB, reps={args.reps}) ===", flush=True)
        rows = []
        configs = [
            ("Stock HIP (graphs ON)",             exe_stk, {}),
            ("Stock HIP (graphs OFF)",            exe_stk, {"GGML_HIP_DISABLE_GRAPHS": "1", "GGML_CUDA_DISABLE_GRAPHS": "1"}),
            ("PR1 D1+D3 (graphs OFF)",            exe_opt, {"GGML_HIP_DISABLE_GRAPHS": "1", "GGML_CUDA_DISABLE_GRAPHS": "1"}),
            ("PR1 D1+D3 (graphs ON)",             exe_opt, {}),
            ("PR1 + GraphKick (graphs ON)",       exe_opt, {"GGML_HIP_GRAPH_KICK": "1"}),
            ("PR1 + WinArena (graphs OFF)",       exe_opt, {"GGML_HIP_DISABLE_GRAPHS": "1", "GGML_CUDA_DISABLE_GRAPHS": "1", "GGML_HIP_WIN_ARENA_MB": arena_mb}),
            ("PR1 + WinArena + Kick (graphs ON)", exe_opt, {"GGML_HIP_GRAPH_KICK": "1", "GGML_HIP_WIN_ARENA_MB": arena_mb}),
        ]
        for label, exe, env_extra in configs:
            r = run_bench(label, exe, mpath, env_extra, args.reps)
            if r:
                rows.append(r)
        all_results[tag] = rows

    out_p = root / "benchmarks" / "pr1_pr2_ab_results.json"
    out_p.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
