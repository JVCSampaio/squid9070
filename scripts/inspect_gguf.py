#!/usr/bin/env python3
"""Read-only GGUF v2/v3 metadata and tensor inventory inspector for SQUID9070."""
import json
import os
import struct
import sys
from collections import defaultdict

GGUF_MAGIC = b"GGUF"

# ggml_type -> (name, block_size, type_size_bytes)
GGML_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
}

VAL_FMTS = {
    0: "<B",  # UINT8
    1: "<b",  # INT8
    2: "<H",  # UINT16
    3: "<h",  # INT16
    4: "<I",  # UINT32
    5: "<i",  # INT32
    6: "<f",  # FLOAT32
    7: "<?",  # BOOL
    10: "<Q", # UINT64
    11: "<q", # INT64
    12: "<d", # FLOAT64
}


def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def skip_or_read_val(f, vtype, read_arrays=False):
    if vtype in VAL_FMTS:
        fmt = VAL_FMTS[vtype]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if vtype == 8:  # STRING
        return read_str(f)
    if vtype == 9:  # ARRAY
        etype, count = struct.unpack("<IQ", f.read(12))
        if etype in VAL_FMTS:
            sz = struct.calcsize(VAL_FMTS[etype])
            if read_arrays and count <= 64:
                return list(struct.unpack("<" + VAL_FMTS[etype][1:] * count, f.read(sz * count)))
            f.seek(sz * count, os.SEEK_CUR)
            return f"<array[{count}] type={etype}>"
        if etype == 8:
            if read_arrays and count <= 32:
                return [read_str(f) for _ in range(count)]
            for _ in range(count):
                n = struct.unpack("<Q", f.read(8))[0]
                f.seek(n, os.SEEK_CUR)
            return f"<str_array[{count}]>"
        raise ValueError(f"Unsupported array elem type {etype}")
    raise ValueError(f"Unsupported GGUF val type {vtype}")


def classify_tensor(name: str) -> str:
    if name.startswith("mtp.") or ".mtp." in name or "nextn" in name:
        return "mtp"
    if name in ("token_embd.weight", "tok_embeddings.weight"):
        return "embed"
    if name in ("output.weight", "lm_head.weight"):
        return "lm_head"
    if "ffn_gate_inp" in name or "router" in name:
        return "router"
    if "ffn_gate_shexp" in name or "ffn_up_shexp" in name or "ffn_down_shexp" in name or "shexp" in name:
        return "shared_expert"
    if "_exps" in name or "experts" in name:
        return "routed_experts"
    if "ssm_" in name or "gdn" in name or "shortconv" in name or "conv1d" in name:
        return "recurrent_ssm_gdn"
    if "attn_" in name:
        return "full_attn"
    if "ffn_" in name:
        return "dense_ffn"
    if "norm" in name:
        return "norms"
    return "other"


def inspect_gguf(path: str):
    file_size = os.path.getsize(path)
    meta = {}
    tensors = []
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path}: invalid magic {magic!r}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        for _ in range(n_kv):
            k = read_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            want_arr = any(s in k for s in ("head_count", "block_count", "expert", "layer", "ssm", "recurrent", "full_attention", "sliding", "rope"))
            val = skip_or_read_val(f, vtype, read_arrays=want_arr)
            if not k.startswith("tokenizer.ggml.tokens") and not k.startswith("tokenizer.ggml.merges") and not k.startswith("tokenizer.ggml.scores") and not k.startswith("tokenizer.ggml.token_type"):
                meta[k] = val
            else:
                meta[k] = val if isinstance(val, str) else f"<len={len(val)}>"

        for _ in range(n_tensors):
            tname = read_str(f)
            ndims = struct.unpack("<I", f.read(4))[0]
            dims = list(struct.unpack("<" + "Q" * ndims, f.read(8 * ndims)))
            ttype, offset = struct.unpack("<IQ", f.read(12))
            tinfo = GGML_TYPES.get(ttype, (f"TYPE_{ttype}", 1, 1))
            ne = 1
            for d in dims:
                ne *= d
            tbytes = (ne // tinfo[1]) * tinfo[2] if ne % tinfo[1] == 0 else int(ne * tinfo[2] / tinfo[1])
            tensors.append({
                "name": tname,
                "dims": dims,
                "type": tinfo[0],
                "type_id": ttype,
                "ne": ne,
                "bytes": tbytes,
                "offset": offset,
                "cat": classify_tensor(tname),
            })

    by_type = defaultdict(lambda: {"count": 0, "ne": 0, "bytes": 0})
    by_cat = defaultdict(lambda: {"count": 0, "ne": 0, "bytes": 0, "types": defaultdict(int)})
    layer_types = defaultdict(set)
    sample_tensors = {}
    for t in tensors:
        by_type[t["type"]]["count"] += 1
        by_type[t["type"]]["ne"] += t["ne"]
        by_type[t["type"]]["bytes"] += t["bytes"]
        c = by_cat[t["cat"]]
        c["count"] += 1
        c["ne"] += t["ne"]
        c["bytes"] += t["bytes"]
        c["types"][t["type"]] += t["bytes"]
        if t["name"].startswith("blk."):
            parts = t["name"].split(".")
            if len(parts) >= 3 and parts[1].isdigit():
                layer_types[int(parts[1])].add(parts[2])
        if t["cat"] not in sample_tensors:
            sample_tensors[t["cat"]] = []
        if len(sample_tensors[t["cat"]]) < 6:
            sample_tensors[t["cat"]].append((t["name"], t["dims"], t["type"], t["bytes"]))

    full_attn_layers = sorted(l for l, s in layer_types.items() if "attn_k" in s or "attn_v" in s or "attn_q" in s)
    ssm_layers = sorted(l for l, s in layer_types.items() if any(x.startswith("ssm_") for x in s))

    return {
        "path": path,
        "file_size_bytes": file_size,
        "file_size_gib": round(file_size / (1024**3), 4),
        "gguf_version": version,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "arch": meta.get("general.architecture"),
        "name": meta.get("general.name"),
        "meta_filtered": {k: v for k, v in meta.items() if k != "tokenizer.chat_template"},
        "has_chat_template": "tokenizer.chat_template" in meta,
        "total_params": sum(t["ne"] for t in tensors),
        "total_tensor_bytes": sum(t["bytes"] for t in tensors),
        "by_type": dict(by_type),
        "by_cat": {k: {"count": v["count"], "ne": v["ne"], "bytes": v["bytes"], "types": dict(v["types"])} for k, v in by_cat.items()},
        "n_layers_detected": len(layer_types),
        "full_attn_layers": full_attn_layers,
        "ssm_layers": ssm_layers,
        "sample_tensors": sample_tensors,
        "layer0_tensors": [(t["name"], t["dims"], t["type"], t["bytes"]) for t in tensors if t["name"].startswith("blk.0.")],
        "layer3_tensors": [(t["name"], t["dims"], t["type"], t["bytes"]) for t in tensors if t["name"].startswith("blk.3.")],
        "mtp_tensors": [(t["name"], t["dims"], t["type"], t["bytes"]) for t in tensors if t["cat"] == "mtp"][:25],
    }


def main():
    paths = sys.argv[1:]
    out = []
    for p in paths:
        if not os.path.exists(p):
            print(f"MISSING: {p}", file=sys.stderr)
            continue
        info = inspect_gguf(p)
        out.append(info)
        print(f"=== {os.path.basename(p)} ({info['file_size_gib']:.3f} GiB) ===")
        print(f"  arch={info['arch']}  name={info['name']}  params={info['total_params']/1e9:.3f}B  tensors={info['n_tensors']}")
        print(f"  layers={info['n_layers_detected']}  full_attn={len(info['full_attn_layers'])}  ssm/gdn={len(info['ssm_layers'])}")
        for k in sorted(info["meta_filtered"]):
            if any(k.startswith(pref) for pref in (f"{info['arch']}.", "general.file_type", "general.quantization", "tokenizer.ggml.model", "tokenizer.ggml.bos", "tokenizer.ggml.eos")):
                v = info["meta_filtered"][k]
                if isinstance(v, str) and len(v) > 80:
                    v = v[:77] + "..."
                print(f"  {k} = {v}")
        print("  By quant type:")
        for qt, st in sorted(info["by_type"].items(), key=lambda kv: -kv[1]["bytes"]):
            print(f"    {qt:10s}: {st['count']:4d} tensors  {st['ne']/1e9:7.3f}B params  {st['bytes']/1e9:7.3f} GB ({st['bytes']/info['total_tensor_bytes']*100:5.1f}%)")
        print("  By category:")
        for cat, st in sorted(info["by_cat"].items(), key=lambda kv: -kv[1]["bytes"]):
            tbreak = ", ".join(f"{k}:{v/1e6:.0f}MB" for k, v in sorted(st["types"].items(), key=lambda kv: -kv[1]))
            print(f"    {cat:18s}: {st['count']:4d} tensors  {st['ne']/1e9:7.3f}B  {st['bytes']/1e9:7.3f} GB  [{tbreak}]")
        if info["mtp_tensors"]:
            print(f"  MTP tensors ({len(info['mtp_tensors'])} shown):")
            for nm, dm, tp, b in info["mtp_tensors"][:10]:
                print(f"    {nm:40s} {str(dm):24s} {tp:8s} {b/1e6:7.2f} MB")
        print()

    if "--json" in sys.argv:
        pass
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks", "models_inventory.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved full JSON inventory to {out_path}")


if __name__ == "__main__":
    main()
