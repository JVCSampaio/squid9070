"""Re-run the resident, batch-one Squid9070 benchmarks. Standard library only."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "kat": ("qwen35moe", "KAT-Coder-V2.5-Dev-APEX-dynamic-v2.gguf"),
    "27b": ("qwen35", "Huihui-Qwen3.8-27B-abliterated-GSQ-RCO-IQ3_S-mtp.gguf"),
    "8b": ("qwen3", "RedSage-Qwen3-8B-Ins.Q8_0.gguf"),
}
KAT_SHA256 = "a21c2549d1771460f37efb9265b4d402a1594d08012d588ea5ce3d8a0fcd248e"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def command(exe, model, reps):
    return [str(exe), "bench", "-m", str(model), "-c", "2048", "--kv-type",
            "f16", "--pp", "512", "--tg", "128", "--reps", str(reps)]


def validate(result, arch, reps):
    expected = dict(engine="squid9070", arch=arch, ctx=2048, kv_type="f16",
                    pp_len=512, tg_len=128, reps=reps)
    for key, value in expected.items():
        if result.get(key) != value:
            raise ValueError(f"Expected {key}={value}, received {result.get(key)}")
    for key in ("pp_med_tps", "tg_med_tps", "tg_min_tps", "tg_max_tps"):
        val = result[key]
        if not math.isfinite(val) or val <= 0:
            raise ValueError(f"Invalid {key}={val}")
    if not result["tg_min_tps"] <= result["tg_med_tps"] <= result["tg_max_tps"]:
        raise ValueError("Inconsistent decode timings")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preset", choices=MODELS)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--exe", type=Path, default=ROOT / "bin/squid9070.exe")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--reps", type=int, default=6)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-other-weights", action="store_true")
    opts = parser.parse_args()
    if opts.reps < 1:
        parser.error("--reps must be positive")
    arch, name = MODELS[opts.preset]
    env_name = "SQUID9070_MODEL_" + opts.preset.upper()
    model = opts.model or Path(os.environ.get(env_name) or name)
    exe = opts.exe.resolve()
    argv = command(exe, model.resolve(), opts.reps)
    print(subprocess.list2cmdline(argv), flush=True)
    if opts.dry_run:
        return
    if not model.is_file() or not exe.is_file():
        parser.error(f"Build the executable and supply --model or set {env_name}")
    now = datetime.now(timezone.utc)
    dest = opts.out or ROOT / "benchmarks/runs" / f"{opts.preset}-{now:%Y%m%dT%H%M%SZ}.json"
    if dest.exists():
        parser.error(f"Refusing to overwrite {dest}")
    with model.open("rb") as f:
        if f.read(4) != b"GGUF":
            parser.error("Missing GGUF header")
    print("Hashing weights...", flush=True)
    sha = digest(model)
    identity = "filename only" if model.name == name else "custom"
    if opts.preset == "kat":
        identity = "sha256" if sha == KAT_SHA256 else "custom"
    if identity == "custom" and not opts.allow_other_weights:
        parser.error("Unexpected weights. Check the file or pass --allow-other-weights for a custom run.")
    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                      text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        rev = None
    result = json.loads(subprocess.check_output(argv, timeout=900))
    validate(result, arch, opts.reps)
    report = {"schema": 1, "started_utc": now.isoformat(), "preset": opts.preset,
              "checkout": rev, "os": platform.platform(), "processor": platform.processor(),
              "model": model.name, "bytes": model.stat().st_size, "sha256": sha,
              "identity": identity, "binary_sha256": digest(exe),
              "args": command(exe.name, model.name, opts.reps), "metrics": result}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"pp512 {result['pp_med_tps']} tok/s | tg128 {result['tg_med_tps']} tok/s | {identity}")
    print(dest)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as e:
        sys.exit(f"Benchmark failed: {e}")
