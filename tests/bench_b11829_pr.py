#!/usr/bin/env python3
"""Multi-model Control-Candidate-Control benchmark suite against llama.cpp b11829 (184f65360).

Evaluates stock b11829 ggml-hip.dll vs candidate ggml-hip.dll across up to 5 distinct models
spanning 4 model architectures (qwen35, qwen35moe, gemma4, qwen3) and multiple quant formats
(IQ3_S/IQ2_*/IQ4_XS, Q2_K/Q3_K/Q4_K/Q6_K, Q8_0) to verify both real speedups and zero regressions.

Usage:
  python tests/bench_b11829_pr.py --cand-dll PATH --tag pr1 [--reps 6] [--graphs-off]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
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


def run_one(exe: str, mpath: str, reps: int, graphs_off: bool) -> dict | None:
    env = os.environ.copy()
    if graphs_off:
        env["GGML_HIP_DISABLE_GRAPHS"] = "1"
        env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
    else:
        env.pop("GGML_HIP_DISABLE_GRAPHS", None)
        env.pop("GGML_CUDA_DISABLE_GRAPHS", None)
    cmd = [exe, "-m", mpath, "-ngl", "999", "-fa", "1", "-p", "512", "-n", "128", "-r", str(reps), "-o", "json"]
    p = subprocess.run(cmd, cwd=os.path.dirname(exe), env=env, capture_output=True, text=True, timeout=360)
    if p.returncode != 0:
        print(f"    FAILED rc={p.returncode}: {p.stderr[-250:].strip()}", flush=True)
        return None
    rows = json.loads(p.stdout)
    pp = next((r for r in rows if r["n_prompt"] > 0 and r["n_gen"] == 0), None)
    tg = next((r for r in rows if r["n_gen"] > 0 and r["n_prompt"] == 0), None)
    return {
        "pp512": round(pp["avg_ts"], 2) if pp else None,
        "pp512_std": round(pp["stddev_ts"], 2) if pp else None,
        "tg128": round(tg["avg_ts"], 2) if tg else None,
        "tg128_std": round(tg["stddev_ts"], 2) if tg else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand-dll", required=True, help="Path to candidate ggml-hip.dll")
    ap.add_argument("--tag", required=True, help="Experiment tag (e.g., pr1, pr2, pr1_pr2)")
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--graphs-off", action="store_true", help="Disable HIP graphs (Windows WDDM clean baseline)")
    args = ap.parse_args()

    root = Path(win_short(Path(__file__).resolve().parent.parent))
    stk_dir = root / "bin-b11829-stk"
    cand_dir = root / f"bin-b11829-{args.tag}"
    if not cand_dir.exists():
        shutil.copytree(stk_dir, cand_dir)
    shutil.copy2(args.cand_dll, cand_dir / "ggml-hip.dll")

    exe_stk = str(stk_dir / "llama-bench.exe")
    exe_cnd = str(cand_dir / "llama-bench.exe")

    specs = [
        ("qwen38_27b_iq3s",   "SQUID9070_MODEL_27B"),
        ("kat_35b_moe",       "SQUID9070_MODEL_KAT"),
        ("air_26b_gemma4",    "SQUID9070_MODEL_GEMMA4"),
        ("qwen3_8b_q8",       "SQUID9070_MODEL_8B"),
        ("kev_4b_q8_gdn",     "SQUID9070_MODEL_4B"),
    ]
    models = [(t, os.environ.get(ek, "")) for t, ek in specs if os.environ.get(ek, "") and os.path.isfile(os.environ.get(ek, ""))]
    if not models:
        print("No models set via SQUID9070_MODEL_* env vars.", file=sys.stderr)
        return 1

    out = {"tag": args.tag, "reps": args.reps, "graphs_off": args.graphs_off, "models": {}}
    print(f"=== b11829 CCC Benchmark [{args.tag}] (reps={args.reps}, graphs_off={args.graphs_off}) ===", flush=True)
    for mtag, mpath in models:
        print(f"\n--- {mtag} ---", flush=True)
        c1 = run_one(exe_stk, mpath, args.reps, args.graphs_off)
        cand = run_one(exe_cnd, mpath, args.reps, args.graphs_off)
        c2 = run_one(exe_stk, mpath, args.reps, args.graphs_off)
        if c1 and cand and c2:
            ctrl_tg = 0.5 * (c1["tg128"] + c2["tg128"])
            ctrl_pp = 0.5 * (c1["pp512"] + c2["pp512"])
            dtg = (cand["tg128"] / ctrl_tg - 1.0) * 100.0
            dpp = (cand["pp512"] / ctrl_pp - 1.0) * 100.0
            print(f"  C1   Stock: pp512={c1['pp512']:7.2f} +- {c1['pp512_std']:5.2f} | tg128={c1['tg128']:7.2f} +- {c1['tg128_std']:5.2f}", flush=True)
            print(f"  Cand {args.tag:5s}: pp512={cand['pp512']:7.2f} +- {cand['pp512_std']:5.2f} ({dpp:+5.2f}%) | tg128={cand['tg128']:7.2f} +- {cand['tg128_std']:5.2f} ({dtg:+5.2f}%)", flush=True)
            print(f"  C2   Stock: pp512={c2['pp512']:7.2f} +- {c2['pp512_std']:5.2f} | tg128={c2['tg128']:7.2f} +- {c2['tg128_std']:5.2f}", flush=True)
            out["models"][mtag] = {"c1": c1, "cand": cand, "c2": c2, "delta_pp512_pct": round(dpp, 2), "delta_tg128_pct": round(dtg, 2)}

    out_p = root / "benchmarks" / f"b11829_ccc_{args.tag}.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
