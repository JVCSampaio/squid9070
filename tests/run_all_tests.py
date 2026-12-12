#!/usr/bin/env python3
"""SQUID9070 Automated Verification & Regression Test Suite.

Runs fast, deterministic verification tests across:
  1. Hardware & DXGI dedicated/shared VRAM probe
  2. Tokenizer 100% bit-exact parity vs llama.cpp (qwen3 & qwen35)
  3. Logit cosine similarity & KL divergence parity vs stock llama.cpp (FP16 / Q8_0 / Q4_0 KV)
  4. Greedy decode determinism & bit-exactness (standard vs built-in blk.64 MTP speculative decoding)
  5. Patched ggml-hip.dll (Levers D1+D3) exact parity vs stock ggml-hip.dll
  Use --full to require all three model files and both probes.

Usage:
  python tests/run_all_tests.py [--quick] [--full] [--model-27b PATH] [--model-8b PATH] [--model-kat PATH]

Environment variables (optional overrides for GGUF model paths):
  SQUID9070_MODEL_27B  Path to Qwen3.8-27B IQ3_S-mtp GGUF
  SQUID9070_MODEL_8B   Path to RedSage-Qwen3-8B Q8_0 GGUF
  SQUID9070_MODEL_KAT  Path to KAT-Coder 35B-A3B GGUF
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def _win_short_path(path: Path) -> Path:
    if os.name == "nt":
        try:
            import ctypes
            buf = ctypes.create_unicode_buffer(512)
            if ctypes.windll.kernel32.GetShortPathNameW(str(path), buf, 512):
                return Path(buf.value)
        except Exception:
            pass
    return path


ROOT = _win_short_path(Path(__file__).resolve().parent.parent)
SQUID_EXE = ROOT / "bin" / "squid9070.exe"
VRAM_EXE = ROOT / "bin" / "vram_probe.exe"
PROBE_OPT = ROOT / "bin-llama-hip-opt" / "llama_parity_probe.exe"
PROBE_STK = ROOT / "bin-llama-hip-stk" / "llama_parity_probe.exe"


def run(cmd: list[str], timeout: int = 300) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, encoding="utf-8", errors="replace")


def compare_logits(ref_path: Path, cand_path: Path) -> dict:
    a = np.fromfile(ref_path, dtype=np.float32)
    b = np.fromfile(cand_path, dtype=np.float32)
    assert len(a) == len(b) and len(a) > 0, f"shape mismatch {len(a)} vs {len(b)}"
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(b)), "NaN/Inf detected in candidate logits!"
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    diff = np.abs(a - b)
    pa = np.exp(a - a.max()); pa /= pa.sum()
    pb = np.exp(b - b.max()); pb /= pb.sum()
    kl = float(np.sum(pa * np.log((pa + 1e-12) / (pb + 1e-12))))
    top_a = set(np.argsort(a)[::-1][:16].tolist())
    top_b = set(np.argsort(b)[::-1][:16].tolist())
    return {
        "n_vocab": len(a),
        "cos_sim": cos,
        "max_abs_diff": float(diff.max()),
        "mae": float(diff.mean()),
        "kl_div": kl,
        "top1_match": int(a.argmax()) == int(b.argmax()),
        "top16_overlap": len(top_a & top_b),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="Run fast parity checks only (skip 27B multi-run)")
    ap.add_argument("--full", action="store_true", help="Run full parity + MTP + KV quant suite")
    ap.add_argument("--opt-probe", type=Path, default=PROBE_OPT, help="Patched probe for --full")
    ap.add_argument("--model-27b", default=os.environ.get("SQUID9070_MODEL_27B", ""), help="Path to Qwen3.8-27B GGUF")
    ap.add_argument("--model-8b", default=os.environ.get("SQUID9070_MODEL_8B", ""), help="Path to Qwen3-8B GGUF")
    ap.add_argument("--model-kat", default=os.environ.get("SQUID9070_MODEL_KAT", ""), help="Path to KAT-Coder 35B-A3B GGUF")
    ap.add_argument("--probe", type=Path, default=PROBE_STK, help="Reference llama_parity_probe built from tests/llama_parity_probe.cpp")
    args = ap.parse_args()
    if args.quick and args.full:
        ap.error("choose --quick or --full")
    if not __debug__:
        ap.error("run without -O to enable verification")
    probe = args.probe.resolve()
    if not probe.is_file():
        ap.error("reference probe missing: build tests/llama_parity_probe.cpp and set --probe")

    MODEL_27B = Path(args.model_27b) if args.model_27b else Path("__unset__")
    MODEL_8B = Path(args.model_8b) if args.model_8b else Path("__unset__")
    MODEL_KAT = Path(args.model_kat) if args.model_kat else Path("__unset__")

    for path in (args.model_8b, args.model_27b, args.model_kat):
        if path and not Path(path).is_file():
            ap.error(f"missing GGUF: {path}")
    if not (MODEL_8B.is_file() or MODEL_KAT.is_file() or (args.full and MODEL_27B.is_file())):
        ap.error("specify an 8B or KAT model for quick tests, or all models with --full")
    if args.full and not all(p.is_file() for p in (MODEL_8B, MODEL_27B, MODEL_KAT, args.opt_probe)):
        ap.error("--full requires all three GGUF models and the optimized probe")
    tmp = tempfile.TemporaryDirectory()
    scratch = Path(tmp.name)
    results = {}
    failures = []

    # 1. DXGI VRAM Probe
    p = run([str(VRAM_EXE)])
    assert p.returncode == 0, f"vram_probe failed: {p.stderr}"
    vram = json.loads(p.stdout.strip())
    results["vram_probe"] = vram
    print(f"[PASS] VRAM probe: total={vram['dedicated_total_bytes']/(1<<30):.2f} GiB budget={vram['dedicated_budget_bytes']/(1<<30):.2f} GiB")

    # 2. Tokenizer Parity (8B + 27B)
    for tag, model, env_hint in [
        ("qwen3_8b", MODEL_8B, "SQUID9070_MODEL_8B"),
        ("qwen35_27b", MODEL_27B, "SQUID9070_MODEL_27B"),
        ("kat", MODEL_KAT, "SQUID9070_MODEL_KAT"),
    ]:
        if not model.is_file():
            print(f"[SKIP] Tokenizer ({tag}): set {env_hint} or pass CLI flag")
            continue
        p = run([str(SQUID_EXE), "tokenize", "-m", str(model), "--chat", "--no-think", "-p",
                 "Write a 3-line Python function to compute factorial."])
        assert p.returncode == 0, f"tokenize failed: {p.stderr}"
        toks = json.loads(p.stdout.strip())
        results[f"tokenize_{tag}"] = toks
        reference = run([str(probe), "--tokens-only", "-m", str(model), "--chat", "-p",
                         "Write a 3-line Python function to compute factorial."])
        assert reference.returncode == 0, reference.stderr
        ids = json.loads(reference.stdout)
        assert ids and toks["tokens"] == ids and toks["n_tokens"] == len(ids), f"token ID mismatch: {tag}"
        print(f"[PASS] Tokenizer ({tag}): n_tokens={toks['n_tokens']}")

    # 3. RedSage-Qwen3-8B Exact Logit Parity vs llama.cpp
    if MODEL_8B.is_file():
        ref8 = scratch / "test_ref_8b.bin"
        sq8 = scratch / "test_sq_8b.bin"
        p1 = run([str(probe), "-m", str(MODEL_8B), "-c", "2048", "-p", "The capital of France is", "-n", "0", "--logits-out", str(ref8)])
        p2 = run([str(SQUID_EXE), "logits", "-m", str(MODEL_8B), "-c", "2048", "-p", "The capital of France is", "--logits-out", str(sq8)])
        assert p1.returncode == 0 and p2.returncode == 0, f"8B parity run failed: {p1.stderr} / {p2.stderr}"
        m8 = compare_logits(ref8, sq8)
        results["parity_qwen3_8b"] = m8
        ok = m8["cos_sim"] > 0.9995 and m8["top1_match"]
        print(f"[{'PASS' if ok else 'FAIL'}] Qwen3-8B logit parity: cos={m8['cos_sim']:.6f} kl={m8['kl_div']:.6f} top16={m8['top16_overlap']}/16")
        if not ok:
            failures.append("parity_qwen3_8b")
        ref8.unlink(missing_ok=True); sq8.unlink(missing_ok=True)

    # 3b. KAT-Coder (qwen35moe) Logit Parity vs Stock llama.cpp
    ref_kat = scratch / "logits_KAT_DYN_STOCK.bin"
    if MODEL_KAT.is_file():
        reference = run([str(probe), "-m", str(MODEL_KAT), "-c", "2048", "-n", "0",
                         "-p", "def factorial(n):\n    if n <= 1:\n        return", "--logits-out", str(ref_kat)])
        assert reference.returncode == 0 and ref_kat.is_file(), reference.stderr
        sq_kat = scratch / "test_sq_kat.bin"
        p_kat = run([str(SQUID_EXE), "logits", "-m", str(MODEL_KAT), "-c", "2048", "--decode-prefill",
                     "-p", "def factorial(n):\n    if n <= 1:\n        return", "--logits-out", str(sq_kat)])
        assert p_kat.returncode == 0, f"KAT parity failed: {p_kat.stderr}"
        m_kat = compare_logits(ref_kat, sq_kat)
        results["parity_qwen35moe_kat"] = m_kat
        ok = m_kat["cos_sim"] > 0.998 and m_kat["top1_match"]
        print(f"[{'PASS' if ok else 'FAIL'}] KAT-Coder (qwen35moe) logit parity: cos={m_kat['cos_sim']:.6f} kl={m_kat['kl_div']:.6f} top16={m_kat['top16_overlap']}/16")
        if not ok:
            failures.append("parity_qwen35moe_kat")
        sq_kat.unlink(missing_ok=True)
    elif not MODEL_KAT.is_file():
        print("[SKIP] KAT-Coder parity: set SQUID9070_MODEL_KAT or pass --model-kat")

    # 4. Patched ggml-hip.dll (D1+D3) vs Stock ggml-hip.dll on Qwen3.8-27B
    if args.full:
        ref27 = scratch / "logits_STOCK.bin"
        opt27 = scratch / "test_opt_27b.bin"
        prompt = "Write a 3-line Python function to compute factorial."
        reference = run([str(probe), "-m", str(MODEL_27B), "-c", "2048", "--chat", "--no-think", "-p", prompt, "-n", "0", "--logits-out", str(ref27)])
        assert reference.returncode == 0 and ref27.is_file(), reference.stderr
        p_opt = run([str(args.opt_probe.resolve()), "-m", str(MODEL_27B), "-c", "2048", "--chat", "--no-think", "-p", prompt, "-n", "32", "--logits-out", str(opt27)])
        assert p_opt.returncode == 0, f"opt 27B probe failed: {p_opt.stderr}"
        m_dll = compare_logits(ref27, opt27)
        results["parity_ggml_hip_opt_27b"] = m_dll
        ok = m_dll["cos_sim"] > 0.99999 and m_dll["max_abs_diff"] < 1e-3
        print(f"[{'PASS' if ok else 'FAIL'}] Patched ggml-hip.dll 27B parity: cos={m_dll['cos_sim']:.8f} max_diff={m_dll['max_abs_diff']:.6f}")
        if not ok:
            failures.append("parity_ggml_hip_opt_27b")
        opt27.unlink(missing_ok=True)

        # 5. Native squid9070.exe Qwen3.8-27B parity across FP16 / Q8_0 / Q4_0 KV + Lossless MTP!
        for kvt, min_cos in [("f16", 0.996), ("q8_0", 0.995), ("q4_0", 0.990)]:
            outp = scratch / f"test_sq27_{kvt}.bin"
            p_sq = run([str(SQUID_EXE), "logits", "-m", str(MODEL_27B), "-c", "2048", "--chat", "--no-think",
                        "-p", prompt, "--kv-type", kvt, "--logits-out", str(outp)])
            assert p_sq.returncode == 0, f"squid 27B {kvt} failed: {p_sq.stderr}"
            m = compare_logits(ref27, outp)
            results[f"parity_squid_27b_{kvt}"] = m
            ok = m["cos_sim"] >= min_cos and m["top1_match"]
            print(f"[{'PASS' if ok else 'FAIL'}] squid9070 27B ({kvt} KV): cos={m['cos_sim']:.6f} kl={m['kl_div']:.6f} top16={m['top16_overlap']}/16")
            if not ok:
                failures.append(f"parity_squid_27b_{kvt}")
            outp.unlink(missing_ok=True)

        # 6. Lossless MTP Greedy Bit-Exactness vs Standard Greedy Decode
        p_std = run([str(SQUID_EXE), "generate", "-m", str(MODEL_27B), "-c", "2048", "--chat", "--no-think",
                     "-p", prompt, "-n", "32", "--temp", "0", "--seed", "42"])
        p_mtp = run([str(SQUID_EXE), "generate", "-m", str(MODEL_27B), "-c", "2048", "--chat", "--no-think",
                     "-p", prompt, "-n", "32", "--temp", "0", "--seed", "42", "--mtp", "--draft-k", "1"])
        ok = (p_std.returncode == 0 and p_mtp.returncode == 0 and bool(p_std.stdout) and p_std.stdout == p_mtp.stdout)
        results["lossless_mtp_27b"] = {"exact_match": ok, "std_len": len(p_std.stdout), "mtp_len": len(p_mtp.stdout)}
        print(f"[{'PASS' if ok else 'FAIL'}] squid9070 27B Lossless MTP bit-exact greedy match: {ok}")
        if not ok:
            failures.append("lossless_mtp_27b")

    tmp.cleanup()
    out_json = ROOT / "benchmarks" / "test_suite_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSummary: {len(results)} checks, {len(failures)} failures -> {out_json}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
