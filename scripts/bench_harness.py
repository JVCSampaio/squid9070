#!/usr/bin/env python3
"""Phase C: Trustworthy llama.cpp HIP (gfx1201) vs Vulkan baseline runner + real HTTP/SSE server harness.
Runs one GPU job at a time, samples DXGI dedicated & shared VRAM every 1s, measures >=6 samples,
cold vs warm prefill, median & p95 ITL, and logs to squid9070/ledger.jsonl.
"""
import argparse
import json
import os
import random
import statistics
import string
import subprocess
import sys
import threading
import time
import urllib.request

def _win_short_path(path: str) -> str:
    if os.name == "nt":
        try:
            import ctypes
            buf = ctypes.create_unicode_buffer(512)
            if ctypes.windll.kernel32.GetShortPathNameW(path, buf, 512):
                return buf.value
        except Exception:
            pass
    return path

ROOT = _win_short_path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VRAM_PROBE = os.path.join(ROOT, "bin", "vram_probe.exe")
LEDGER = os.path.join(ROOT, "ledger.jsonl")

# Fixed multi-domain prompt panel (6+ workloads: code, reasoning, prose, systems, bash, agentic-debug)
PANEL = [
    ("code", "Write a Python implementation of an LRU cache with O(1) get and put using a doubly linked list, with type hints and unit tests."),
    ("reasoning", "A train leaves City A at 60 km/h and another leaves City B 300 km away at 90 km/h one hour later toward City A. Show every step to compute when and where they meet, then verify by checking both distances."),
    ("prose", "Write a 450-word technical essay explaining why single-user LLM decoding is memory-bandwidth bound while prompt prefill is compute bound, using concrete arithmetic."),
    ("systems", "Compare B-trees and LSM-trees for a write-heavy NVMe key-value store. Include a compact comparison table and justify a production recommendation."),
    ("script", "Write a clean PowerShell script that hashes every .gguf file in a directory with SHA256, compares against a JSON manifest, and reports mismatches."),
    ("agent_replay", "You are a coding agent. Given this buggy C++ snippet:\n```cpp\nfloat dot(const float* a, const float* b, int n) {\n  float s = 0;\n  for (int i = 0; i <= n; ++i) s += a[i] * b[i];\n  return s;\n}\n```\n1) Diagnose the memory bug, 2) write a fixed SIMD-friendly version with Kahan or pairwise accumulation, and 3) write a small test main() that verifies edge cases n=0, n=1, n=1025."),
]

FILLER_WORDS = (
    "river stone paper cloud engine garden silver market winter orange signal harbor violet "
    "candle forest mirror thunder copper meadow lantern quartz basalt prism vector matrix kernel"
).split()


def probe_vram():
    try:
        out = subprocess.check_output([VRAM_PROBE], text=True, timeout=5).strip()
        return json.loads(out)
    except Exception:
        return None


class VramMonitor(threading.Thread):
    def __init__(self, cap_gib=14.8, interval_s=1.0, on_trip=None):
        super().__init__(daemon=True)
        self.cap_bytes = int(cap_gib * (1024**3))
        self.interval_s = interval_s
        self.on_trip = on_trip
        self.stop_ev = threading.Event()
        self.peak_ded = 0
        self.peak_shr = 0
        self.baseline_ded = 0
        self.baseline_shr = 0
        self.samples = 0
        self.tripped = False

    def run(self):
        v0 = probe_vram()
        if v0:
            self.baseline_ded = v0["dedicated_used_bytes"]
            self.baseline_shr = v0["shared_used_bytes"]
        while not self.stop_ev.wait(self.interval_s):
            v = probe_vram()
            if not v:
                continue
            self.samples += 1
            self.peak_ded = max(self.peak_ded, v["dedicated_used_bytes"])
            self.peak_shr = max(self.peak_shr, v["shared_used_bytes"])
            if v["dedicated_used_bytes"] > self.cap_bytes and not self.tripped:
                self.tripped = True
                if self.on_trip:
                    self.on_trip()


def is_looping(text, n=8, thresh=0.45):
    w = text.split()
    if len(w) < 80:
        return False
    grams = [tuple(w[i : i + n]) for i in range(len(w) - n)]
    return (1.0 - len(set(grams)) / max(len(grams), 1)) > thresh


def make_cold_doc(approx_tokens, seed, needles=3):
    rng = random.Random(seed)
    n_words = max(50, int(approx_tokens / 1.35))
    words = [rng.choice(FILLER_WORDS) for _ in range(n_words)]
    codes = ["".join(rng.choices(string.ascii_uppercase + string.digits, k=8)) for _ in range(needles)]
    for i, c in enumerate(codes):
        pos = int(n_words * (i + 1) / (needles + 1))
        words.insert(pos, f". RECORD_{i+1}: SECRET_CODE_{i+1}={c} .")
    nonce = f"[cold-{seed}-{time.time_ns()}] "
    q = "\n\nList all SECRET_CODE values from the text above verbatim."
    return nonce + " ".join(words) + q, codes


def stream_chat(base_url, prompt, max_tokens, temperature=0.0, extra_body=None, timeout=600):
    body = {
        "model": "local",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if extra_body:
        body.update(extra_body)
    req = urllib.request.Request(
        base_url + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    t_prev = None
    itls_ms = []
    chunks = []
    usage = {}
    timings = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            ev = json.loads(payload)
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    else:
                        itls_ms.append((now - t_prev) * 1000.0)
                    t_prev = now
                    chunks.append(piece)
    t_end = time.perf_counter()
    if t_first is None:
        t_first = t_end
    pt = usage.get("prompt_tokens") or timings.get("prompt_n")
    ct = usage.get("completion_tokens") or timings.get("predicted_n")
    ttft_s = t_first - t0
    gen_s = max(t_end - t_first, 1e-6)
    dec_tps = ((ct - 1) / gen_s) if (ct and ct > 1) else None
    srv_dec = timings.get("predicted_per_second")
    srv_pp = timings.get("prompt_per_second")
    itl_med = statistics.median(itls_ms) if itls_ms else None
    itl_p95 = sorted(itls_ms)[int(0.95 * (len(itls_ms) - 1))] if len(itls_ms) >= 5 else itl_med
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "decode_tps": round(dec_tps, 2) if dec_tps else None,
        "server_decode_tps": round(srv_dec, 2) if srv_dec else None,
        "server_prefill_tps": round(srv_pp, 2) if srv_pp else None,
        "itl_p50_ms": round(itl_med, 2) if itl_med else None,
        "itl_p95_ms": round(itl_p95, 2) if itl_p95 else None,
        "text": "".join(chunks),
        "cached_tokens": timings.get("cache_n", 0),
    }


def wait_healthy(base_url, proc, timeout_s=180):
    deadline = time.perf_counter() + timeout_s
    last_err = None
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            return False, f"exited rc={proc.poll()}"
        try:
            with urllib.request.urlopen(base_url + "/health", timeout=2) as r:
                if r.status == 200:
                    return True, ""
        except Exception as e:
            last_err = repr(e)
            if "10013" in last_err:
                return False, f"loopback socket blocked ({last_err})"
        time.sleep(0.5)
    return False, f"timeout after {timeout_s}s (last_err={last_err})"


def run_server_bench(args):
    port = args.port
    base_url = f"http://127.0.0.1:{port}"
    cmd = [
        args.server,
        "-m", args.model,
        "--host", "127.0.0.1",
        "--port", str(port),
        "-ngl", "999",
        "-c", str(args.ctx),
        "-np", "1",
        "-b", str(args.batch),
        "-ub", str(args.ubatch),
        "--no-warmup",
    ]
    if args.fa:
        cmd += ["-fa", "on"]
    else:
        cmd += ["-fa", "off"]
    if args.cache_type_k:
        cmd += ["-ctk", args.cache_type_k]
    if args.cache_type_v:
        cmd += ["-ctv", args.cache_type_v]
    if args.no_cache_prompt:
        cmd += ["--no-cache-prompt"]
    if args.extra_args:
        cmd += args.extra_args

    env = os.environ.copy()
    if args.no_graphs:
        env["GGML_CUDA_DISABLE_GRAPHS"] = "1"
        env["GGML_HIP_DISABLE_GRAPHS"] = "1"

    log_path = os.path.join(ROOT, "benchmarks", f"srv_{args.name}.log")
    log_f = open(log_path, "w", encoding="utf-8")
    proc = None
    mon = VramMonitor(cap_gib=args.vram_cap, interval_s=0.5)
    res = {
        "run": args.name,
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "backend": args.backend,
        "model": os.path.basename(args.model),
        "ctx": args.ctx,
        "fa": args.fa,
        "ctk": args.cache_type_k or "f16",
        "ctv": args.cache_type_v or "f16",
        "cmd": cmd,
        "flags": [],
    }
    try:
        t_start = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env, cwd=os.path.dirname(args.server))
        mon.on_trip = lambda: proc.terminate()
        mon.start()
        ok_h, err_h = wait_healthy(base_url, proc, timeout_s=180)
        if not ok_h:
            res["ok"] = False
            res["error"] = f"server failed to become healthy: {err_h}"
            res["flags"].append("STARTUP_FAIL")
            raise RuntimeError(res["error"])
        res["startup_s"] = round(time.perf_counter() - t_start, 2)

        # Warm-up (not timed)
        extra_body = {"chat_template_kwargs": {"enable_thinking": False}} if args.no_think else None
        _ = stream_chat(base_url, "Reply with the single word: ready", 8, temperature=0.0, extra_body=extra_body)

        # 6-sample decode panel (unique nonce per prompt to avoid cache hits)
        c1_rates, srv_rates, ttfts, itl_p50s, itl_p95s, details = [], [], [], [], [], []
        for idx in range(args.reps):
            tag, base_p = PANEL[idx % len(PANEL)]
            p = f"[run-{args.name}-{idx}-{time.time_ns()}] " + base_p
            r = stream_chat(base_url, p, args.max_tokens, temperature=0.0, extra_body=extra_body)
            if r["decode_tps"]:
                c1_rates.append(r["decode_tps"])
            if r["server_decode_tps"]:
                srv_rates.append(r["server_decode_tps"])
            ttfts.append(r["ttft_ms"])
            if r["itl_p50_ms"]:
                itl_p50s.append(r["itl_p50_ms"])
            if r["itl_p95_ms"]:
                itl_p95s.append(r["itl_p95_ms"])
            if is_looping(r["text"]):
                res["flags"].append(f"LOOP:{tag}")
            details.append({
                "tag": tag,
                "pt": r["prompt_tokens"],
                "ct": r["completion_tokens"],
                "ttft_ms": r["ttft_ms"],
                "decode_tps": r["decode_tps"],
                "srv_dec_tps": r["server_decode_tps"],
                "itl_p50_ms": r["itl_p50_ms"],
                "itl_p95_ms": r["itl_p95_ms"],
            })

        res["c1_decode_med"] = round(statistics.median(c1_rates), 2) if c1_rates else None
        res["c1_decode_min"] = round(min(c1_rates), 2) if c1_rates else None
        res["c1_decode_max"] = round(max(c1_rates), 2) if c1_rates else None
        res["c1_srv_med"] = round(statistics.median(srv_rates), 2) if srv_rates else None
        res["ttft_short_med_ms"] = round(statistics.median(ttfts), 2) if ttfts else None
        res["itl_p50_med_ms"] = round(statistics.median(itl_p50s), 2) if itl_p50s else None
        res["itl_p95_med_ms"] = round(statistics.median(itl_p95s), 2) if itl_p95s else None
        res["samples"] = details

        # Cold prefill sweep (unique docs) + Warm prefill test (same doc twice)
        for L in args.prefill_lengths:
            if L >= args.ctx - 256:
                continue
            doc, codes = make_cold_doc(L, seed=L + 7, needles=3)
            r_cold = stream_chat(base_url, doc, 32 if L >= 4096 else 16, temperature=0.0, extra_body=extra_body)
            pt = r_cold["prompt_tokens"] or L
            cold_pp = round(pt / (r_cold["ttft_ms"] / 1000.0), 1)
            found = sum(1 for c in codes if c in r_cold["text"])
            res[f"cold_pp_{L}"] = {
                "prompt_tokens": pt,
                "ttft_ms": r_cold["ttft_ms"],
                "prefill_tps": cold_pp,
                "srv_pp_tps": r_cold["server_prefill_tps"],
                "decode_tps": r_cold["decode_tps"],
                "needle_hits": f"{found}/{len(codes)}",
            }
            if L == args.prefill_lengths[0] and not args.no_cache_prompt:
                # Warm cache replay of identical prompt
                r_warm = stream_chat(base_url, doc, 16, temperature=0.0, extra_body=extra_body)
                res[f"warm_pp_{L}"] = {
                    "prompt_tokens": r_warm["prompt_tokens"],
                    "cached_tokens": r_warm["cached_tokens"],
                    "ttft_ms": r_warm["ttft_ms"],
                }

        res["ok"] = True
    except Exception as e:
        res["ok"] = False
        res["error"] = repr(e)
        res["flags"].append("REQ_FAIL")
    finally:
        mon.stop_ev.set()
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        log_f.close()
        res["peak_vram_ded_gib"] = round(mon.peak_ded / (1024**3), 3)
        res["peak_vram_shr_gib"] = round(mon.peak_shr / (1024**3), 3)
        res["delta_vram_ded_gib"] = round(max(0, mon.peak_ded - mon.baseline_ded) / (1024**3), 3)
        res["delta_vram_shr_gib"] = round(max(0, mon.peak_shr - mon.baseline_shr) / (1024**3), 3)
        if mon.tripped:
            res["flags"].append("MEM_CAP")
            res["ok"] = False

    with open(LEDGER, "a", encoding="utf-8") as lf:
        lf.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=2))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--backend", required=True)
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--port", type=int, default=18081)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--ubatch", type=int, default=512)
    ap.add_argument("--fa", action="store_true", default=True)
    ap.add_argument("--no-fa", dest="fa", action="store_false")
    ap.add_argument("--cache-type-k", default="f16")
    ap.add_argument("--cache-type-v", default="f16")
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=192)
    ap.add_argument("--prefill-lengths", type=int, nargs="*", default=[2048, 4096])
    ap.add_argument("--no-cache-prompt", action="store_true")
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--no-graphs", action="store_true")
    ap.add_argument("--vram-cap", type=float, default=14.8)
    ap.add_argument("--extra-args", nargs="*", default=[])
    args = ap.parse_args()
    run_server_bench(args)


if __name__ == "__main__":
    main()
