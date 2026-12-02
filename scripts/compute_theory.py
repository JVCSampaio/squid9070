#!/usr/bin/env python3
"""Phase B: Compute exact theoretical performance ceilings and VRAM budgets for all candidate models."""
import json
import os

HW_READ_BW = 627.85   # GB/s measured 1 GiB streaming read on RX 9070 XT (gfx1201)
HW_COPY_BW = 550.80   # GB/s measured 1 GiB D2D copy
HW_FP16_GEMM_TFLOPS = 136.14  # TFLOPS measured rocBLAS FP16->FP32 on pp512 FFN shape (4096^3: 80.53)
HW_FP16_WMMA_PEAK = 144.26    # TFLOPS FP16->FP32 (198.88 FP16->FP16)
HW_FP8_WMMA_PEAK  = 371.86    # TFLOPS FP8->FP32
DXGI_BUDGET_GIB   = 15.058    # Measured DXGI Local VRAM Budget on Windows 11
CONSERVATIVE_CAP_GIB = 14.0   # Initial conservative application VRAM cap


def analyze_model(m):
    arch = m["arch"]
    meta = m["meta_filtered"]
    cats = m["by_cat"]
    n_layers = int(meta.get(f"{arch}.block_count", m["n_layers_detected"]))
    nextn = int(meta.get(f"{arch}.nextn_predict_layers", 0))
    main_layers = n_layers - nextn

    # Count full-attn and ssm layers excluding MTP layer
    full_layers = [l for l in m["full_attn_layers"] if l < main_layers]
    ssm_layers = [l for l in m["ssm_layers"] if l < main_layers]
    n_full = len(full_layers)
    n_ssm = len(ssm_layers)

    d_model = int(meta.get(f"{arch}.embedding_length", 0))
    n_heads = int(meta.get(f"{arch}.attention.head_count", 0))
    kv_heads_raw = meta.get(f"{arch}.attention.head_count_kv", 0)
    head_dim = int(meta.get(f"{arch}.attention.key_length", 0))
    head_dim_swa = int(meta.get(f"{arch}.attention.key_length_swa", head_dim))
    n_exp = int(meta.get(f"{arch}.expert_count", 0))
    top_k = int(meta.get(f"{arch}.expert_used_count", 0))
    ctx_max = int(meta.get(f"{arch}.context_length", 0))

    # Weight bytes breakdown
    tot_b = m["total_tensor_bytes"]
    embed_b = cats.get("embed", {}).get("bytes", 0)
    lmh_b = cats.get("lm_head", {}).get("bytes", 0)
    mtp_extra_b = cats.get("mtp", {}).get("bytes", 0)
    exps_b = cats.get("routed_experts", {}).get("bytes", 0)
    shexp_b = cats.get("shared_expert", {}).get("bytes", 0)
    dense_ffn_b = cats.get("dense_ffn", {}).get("bytes", 0)
    full_attn_b = cats.get("full_attn", {}).get("bytes", 0)
    ssm_b = cats.get("recurrent_ssm_gdn", {}).get("bytes", 0)
    router_b = cats.get("router", {}).get("bytes", 0)
    norms_b = cats.get("norms", {}).get("bytes", 0)

    # If model has MTP layer (blk.64), separate blk.64 layer weights from main 64 layers
    mtp_layer_b = 0
    if nextn > 0 and n_layers > 0:
        # blk.64 has 1 full_attn block + 1 dense_ffn block + mtp_extra_b
        mtp_attn_b = full_attn_b / max(len(m["full_attn_layers"]), 1)
        mtp_ffn_b = dense_ffn_b / n_layers
        mtp_layer_b = mtp_attn_b + mtp_ffn_b + mtp_extra_b
        main_dense_ffn_b = dense_ffn_b - mtp_ffn_b
        main_full_attn_b = full_attn_b - mtp_attn_b
    else:
        main_dense_ffn_b = dense_ffn_b
        main_full_attn_b = full_attn_b

    # Active weight bytes per token (B=1 decode, excluding embed lookup which reads 1 row ~10KB)
    active_exp_b = exps_b * (top_k / n_exp) if n_exp else 0.0
    active_b = main_dense_ffn_b + main_full_attn_b + ssm_b + shexp_b + router_b + norms_b + lmh_b + active_exp_b

    # Active linear params per token (for prefill FLOPs)
    tot_params = m["total_params"]
    embed_params = cats.get("embed", {}).get("ne", 0)
    exps_params = cats.get("routed_experts", {}).get("ne", 0)
    mtp_params = cats.get("mtp", {}).get("ne", 0)
    active_params = (tot_params - embed_params - mtp_params - exps_params) + (exps_params * top_k / n_exp if n_exp else 0)
    if nextn > 0:
        active_params *= (main_layers / n_layers)

    # KV cache bytes per token (FP16 = 2B, Q8_0 = 1.0625B, Q4_0 = 0.5625B)
    if arch == "gemma4" and isinstance(kv_heads_raw, list):
        # Gemma4 has 5 global layers (kv=2, dim=512) and 25 SWA layers (kv=8, dim=256, window=1024)
        global_layers = sum(1 for h in kv_heads_raw if h == 2)
        swa_layers = len(kv_heads_raw) - global_layers
        kv_elems_global = global_layers * 2 * 2 * head_dim
        kv_elems_swa_fixed = swa_layers * 2 * 8 * head_dim_swa * 1024  # constant for ctx >= 1024
        kv_fp16_per_tok = kv_elems_global * 2
        kv_q8_per_tok = kv_elems_global * (34.0 / 32.0)
        kv_q4_per_tok = kv_elems_global * (18.0 / 32.0)
        fixed_swa_fp16_b = kv_elems_swa_fixed * 2
        n_global_kv_layers = global_layers
        eff_attn_heads_for_prefill = n_heads * head_dim * global_layers + n_heads * head_dim_swa * swa_layers * 0.1
    else:
        n_kv_heads = int(kv_heads_raw) if not isinstance(kv_heads_raw, list) else int(kv_heads_raw[0])
        kv_elems_per_tok = n_full * 2 * n_kv_heads * head_dim
        kv_fp16_per_tok = kv_elems_per_tok * 2
        kv_q8_per_tok = kv_elems_per_tok * (34.0 / 32.0)
        kv_q4_per_tok = kv_elems_per_tok * (18.0 / 32.0)
        fixed_swa_fp16_b = 0
        n_global_kv_layers = n_full
        eff_attn_heads_for_prefill = n_full * n_heads * head_dim

    # Recurrent GDN/SSM state size (FP32 state + conv1d state)
    ssm_state_b = 0
    if n_ssm > 0:
        state_sz = int(meta.get(f"{arch}.ssm.state_size", 128))
        ts_rank = int(meta.get(f"{arch}.ssm.time_step_rank", 48))
        inner_sz = int(meta.get(f"{arch}.ssm.inner_size", 6144))
        conv_k = int(meta.get(f"{arch}.ssm.conv_kernel", 4))
        group_cnt = int(meta.get(f"{arch}.ssm.group_count", 16))
        # GDN recurrent matrix per layer: ts_rank heads x state_sz x (inner_sz / ts_rank) in FP32
        head_v = inner_sz // ts_rank
        mat_bytes_per_layer = ts_rank * state_sz * head_v * 4  # FP32 recurrent state
        # conv1d state: (conv_k - 1) * (q + k + v) = 3 * (2 * group_cnt * state_sz + inner_sz) * 4
        conv_dim = 2 * group_cnt * state_sz + inner_sz
        conv_bytes_per_layer = (conv_k - 1) * conv_dim * 4
        ssm_state_b = n_ssm * (mat_bytes_per_layer + conv_bytes_per_layer)

    # Decode ceilings (tok/s) at ctx = 0, 4K, 16K, 32K, 64K
    def dec_tps(ctx, kv_bpt, bw=HW_READ_BW, drafts=0, accept=1.0, pruned_draft_head_gb=None):
        kv_read = kv_bpt * ctx
        ssm_rw = ssm_state_b * 2  # read + write recurrent state
        if n_exp > 0:
            union_frac = 1.0 - (1.0 - top_k / n_exp) ** (drafts + 1)
            verify_b = (main_dense_ffn_b + main_full_attn_b + ssm_b + shexp_b + router_b + norms_b + lmh_b
                        + exps_b * union_frac + kv_read + ssm_rw)
        else:
            verify_b = active_b + kv_read + ssm_rw
        if drafts > 0 and mtp_layer_b > 0:
            d_head = (pruned_draft_head_gb * 1e9) if pruned_draft_head_gb is not None else lmh_b
            draft_b = drafts * (mtp_layer_b + d_head)
        else:
            draft_b = 0.0
        bytes_per_tok = (verify_b + draft_b) / accept
        return bw / (bytes_per_tok / 1e9)

    # Prefill ceiling (tok/s) at L=512, 4096, 16384 using 50% of measured peak (practical) and 85% (optimized)
    def pref_tps(L, eff_tflops=HW_FP16_GEMM_TFLOPS * 0.65):
        flops_tok = 2.0 * active_params + 4.0 * eff_attn_heads_for_prefill * (L / 2.0)
        return (eff_tflops * 1e12) / flops_tok

    # Max context fitting under 14.0 GiB conservative cap (and 14.8 GiB tight cap)
    runtime_scratch_gib = 0.55  # activations + compute buffers + hipBLAS workspace
    weight_gib = tot_b / (1024**3)
    fixed_gib = weight_gib + (ssm_state_b + fixed_swa_fp16_b) / (1024**3) + runtime_scratch_gib

    def max_ctx(cap_gib, kv_bpt):
        avail_b = max(0.0, (cap_gib - fixed_gib) * (1024**3))
        return int(avail_b / kv_bpt) if kv_bpt > 0 else ctx_max

    return {
        "name": m["name"],
        "file": os.path.basename(m["path"]),
        "arch": arch,
        "weight_gib": round(weight_gib, 3),
        "active_gb_b1": round(active_b / 1e9, 3),
        "active_params_b": round(active_params / 1e9, 3),
        "main_layers": main_layers,
        "full_attn_layers": n_full,
        "global_kv_layers": n_global_kv_layers,
        "ssm_layers": n_ssm,
        "nextn_mtp": nextn,
        "mtp_layer_mb": round(mtp_layer_b / 1e6, 1),
        "lm_head_mb": round(lmh_b / 1e6, 1),
        "ssm_state_mb": round(ssm_state_b / 1e6, 1),
        "fixed_swa_mb": round(fixed_swa_fp16_b / 1e6, 1),
        "fixed_vram_gib": round(fixed_gib, 3),
        "kv_fp16_kb_per_tok": round(kv_fp16_per_tok / 1024.0, 2),
        "kv_q8_kb_per_tok": round(kv_q8_per_tok / 1024.0, 2),
        "kv_q4_kb_per_tok": round(kv_q4_per_tok / 1024.0, 2),
        "max_ctx_14g_fp16": max_ctx(14.0, kv_fp16_per_tok),
        "max_ctx_14g_q8": max_ctx(14.0, kv_q8_per_tok),
        "max_ctx_14g_q4": max_ctx(14.0, kv_q4_per_tok),
        "max_ctx_14p7g_q4": max_ctx(14.7, kv_q4_per_tok),
        "decode_ceil_628_ctx0": round(dec_tps(0, kv_fp16_per_tok, HW_READ_BW), 1),
        "decode_ceil_628_ctx4k_fp16": round(dec_tps(4096, kv_fp16_per_tok, HW_READ_BW), 1),
        "decode_ceil_628_ctx32k_q8": round(dec_tps(32768, kv_q8_per_tok, HW_READ_BW), 1),
        "decode_ceil_628_ctx64k_q4": round(dec_tps(65536, kv_q4_per_tok, HW_READ_BW), 1),
        "decode_ceil_mtp1_a1p7": round(dec_tps(4096, kv_fp16_per_tok, HW_READ_BW, drafts=1, accept=1.7), 1) if nextn else None,
        "decode_ceil_mtp3_pruned_a2p5": round(dec_tps(4096, kv_fp16_per_tok, HW_READ_BW, drafts=3, accept=2.5, pruned_draft_head_gb=0.092), 1) if nextn else None,
        "prefill_ceil_pp512": round(pref_tps(512), 0),
        "prefill_ceil_pp4096": round(pref_tps(4096), 0),
        "prefill_ceil_pp32768": round(pref_tps(32768), 0),
    }


def main():
    inv = json.load(open("squid9070/benchmarks/models_inventory.json"))
    results = [analyze_model(m) for m in inv if m["name"] != "Kev-4B"]
    with open("squid9070/benchmarks/theory_ceilings.json", "w") as f:
        json.dump(results, f, indent=2)
    for r in results:
        print(f"=== {r['file']} ({r['arch']}) ===")
        print(f"  Weights: {r['weight_gib']:.3f} GiB | Active/tok: {r['active_gb_b1']:.3f} GB ({r['active_params_b']:.2f}B active) | LM_head: {r['lm_head_mb']} MB | MTP: {r['mtp_layer_mb']} MB")
        print(f"  Layers: {r['main_layers']} main ({r['full_attn_layers']} full, {r['ssm_layers']} GDN/SSM, {r['global_kv_layers']} global KV) | SSM state: {r['ssm_state_mb']} MB | Fixed SWA: {r['fixed_swa_mb']} MB")
        print(f"  KV/tok: FP16={r['kv_fp16_kb_per_tok']} KiB | Q8={r['kv_q8_kb_per_tok']} KiB | Q4={r['kv_q4_kb_per_tok']} KiB")
        print(f"  Max Ctx @14.0 GiB (fixed={r['fixed_vram_gib']} GiB): FP16={r['max_ctx_14g_fp16']:,} | Q8={r['max_ctx_14g_q8']:,} | Q4={r['max_ctx_14g_q4']:,} (@14.7 GiB Q4={r['max_ctx_14p7g_q4']:,})")
        print(f"  Decode Ceiling (627.85 GB/s): ctx0={r['decode_ceil_628_ctx0']} | 4K(FP16)={r['decode_ceil_628_ctx4k_fp16']} | 32K(Q8)={r['decode_ceil_628_ctx32k_q8']} | 64K(Q4)={r['decode_ceil_628_ctx64k_q4']} tok/s")
        if r["decode_ceil_mtp1_a1p7"]:
            print(f"  Speculative MTP Ceiling: k=1(a=1.7)={r['decode_ceil_mtp1_a1p7']} | k=3 pruned32K(a=2.5)={r['decode_ceil_mtp3_pruned_a2p5']} tok/s")
        print(f"  Prefill Practical Ceiling (88.5 TFLOPS eff): pp512={r['prefill_ceil_pp512']:.0f} | pp4K={r['prefill_ceil_pp4096']:.0f} | pp32K={r['prefill_ceil_pp32768']:.0f} tok/s\n")


if __name__ == "__main__":
    main()
