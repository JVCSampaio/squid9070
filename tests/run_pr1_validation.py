#!/usr/bin/env python3
"""Exhaustive GPU bit-exactness & 6-architecture AMDGPU ISA validator for PR #1 (D1 + D3).

Proves:
  1. SWAR __vsub4, __vcmpne4, __vcmpeq4 are 100% bit-exact against scalar byte-wise reference.
  2. ggml_hip_unpack_ksigns_byte(v) is 100% bit-exact across ALL 256 byte values (0..255).
  3. ggml_hip_apply_signs_nz(word, nib) is 100% bit-exact across ALL 5 GGML IQ2/IQ3 grids x ALL 16 sign nibbles.
  4. Gated Delta Net (S_v=128) float4 coalesced recurrence error bounds (max_abs, NMSE) vs stock scalar.
  5. Clean compilation & 0 VGPR scratch spills across 6 AMD GPU architectures:
     gfx1201 (RDNA 4 / RX 9070 XT), gfx1200 (RDNA 4), gfx1151 (RDNA 3.5 / Strix Halo),
     gfx1100 (RDNA 3), gfx1030 (RDNA 2), gfx942 (CDNA 3 / MI300X).
"""
from __future__ import annotations

import os
import re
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


def extract_ggml_grids(root: Path) -> Path:
    """Extract exact IQ2/IQ3 grid tables from external/ggml or kernels/hip/quant_tables.cuh."""
    targets = ["iq2xxs_grid", "iq2xs_grid", "iq2s_grid", "iq3xxs_grid", "iq3s_grid"]
    search_dirs = [
        root / "external" / "ggml" / "src",
        root / "kernels" / "hip",
    ]
    found: dict[str, tuple[str, str, str, str]] = {}
    for sdir in search_dirs:
        if not sdir.is_dir():
            continue
        for fp in sorted(sdir.rglob("*")):
            if fp.suffix not in (".cuh", ".cu", ".h", ".c", ".cpp"):
                continue
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            for name in targets:
                if name in found:
                    continue
                m = re.search(
                    rf"(uint64_t|uint32_t)\s+(?:c_|h_)?{name}\s*\[\s*(\d*)\s*\]\s*=\s*\{{([^}}]+)\}};",
                    txt,
                )
                if m:
                    found[name] = (m.group(1), m.group(2), m.group(3), fp.name)
    missing = set(targets) - set(found)
    if missing:
        raise RuntimeError(f"Could not locate GGML grid tables: {missing}")

    out_hdr = root / "tests" / "iq_tables_ref.cuh"
    lines = ["#pragma once\n#include <cstdint>\n"]
    for name in targets:
        typ, cnt, body, src = found[name]
        lines.append(f"// Extracted from {src}\nstatic const {typ} h_{name}[{cnt}] = {{{body}}};\n")
    out_hdr.write_text("".join(lines), encoding="utf-8")
    print("[INFO] Extracted all 5 GGML IQ grids:", {k: (v[0], v[1], v[3]) for k, v in found.items()})
    return out_hdr


def main() -> int:
    root = Path(win_short(Path(__file__).resolve().parent.parent))
    rocm = Path(win_short(Path(os.environ.get("ROCM_PATH", r"C:\Program Files\AMD\ROCm\7.2"))))
    hipcc = str(rocm / "bin" / "hipcc.exe")
    env = os.environ.copy()
    env["PATH"] = str(rocm / "bin") + os.pathsep + env.get("PATH", "")

    extract_ggml_grids(root)

    src = str(root / "tests" / "verify_pr1_exhaustive.hip")
    inc = f"-I{root / 'tests'}"
    exe = str(root / "bin" / "verify_pr1.exe")

    print("\n=== 1. Compiling & Running Exhaustive GPU Bit-Exactness Suite (gfx1201) ===")
    subprocess.run([hipcc, "--offload-arch=gfx1201", "-O3", "-std=c++20", inc, src, "-o", exe], check=True, env=env)
    res = subprocess.run([exe], check=True, text=True, capture_output=True, env=env)
    print(res.stdout)

    print("=== 2. Multi-Architecture Compilation & ISA Zero-Spill Audit (6 AMD GPU Targets) ===")
    archs = [
        ("gfx1201", "RDNA 4 (RX 9070 XT)"),
        ("gfx1200", "RDNA 4 (Navi 44 / RX 9060)"),
        ("gfx1151", "RDNA 3.5 (Strix Halo APU)"),
        ("gfx1100", "RDNA 3 (RX 7900 XTX)"),
        ("gfx1030", "RDNA 2 (RX 6900 XT)"),
        ("gfx942",  "CDNA 3 (Instinct MI300X)"),
    ]
    for arch, desc in archs:
        out_s = root / f"tmp_pr1_{arch}.s"
        subprocess.run(
            [hipcc, f"--offload-arch={arch}", "-O3", "-std=c++20", "-S", inc, src, "-o", str(out_s)],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        asm = out_s.read_text(encoding="utf-8", errors="ignore")
        spills = [
            l.strip()
            for l in asm.splitlines()
            if "private_segment_fixed_size" in l and not l.strip().endswith(" 0")
        ]
        print(f"  [PASS] {arch:8s} ({desc:26s}) -> compiled cleanly, VGPR scratch spills: {len(spills)}")
        out_s.unlink(missing_ok=True)
        if spills:
            print("    SPILLS:", spills[:5])
            return 1

    print("\n[ALL CHECKS PASSED] Exhaustive GPU bit-exactness + 6-arch ISA validation succeeded!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
