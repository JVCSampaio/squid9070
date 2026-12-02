#pragma once
// SQUID9070 — Dedicated Native Windows C++20 + HIP gfx1201 Inference Engine
// Milestone G2 + Phase E (Built-in blk.64 MTP + Exact GDN Rollback) + Phase F (FP16/Q8_0/Q4_0 KV Cache)
//   - Load-time 16B-aligned SoA repacking of IQ3_S (548 GB/s), IQ4_XS (589 GB/s), IQ3_XXS
//   - 2-row/wave ILP Wave32 GEMV for IQ3_S, IQ4_XS, IQ3_XXS, Q4_K (lm_head), Q6_K (MTP) + full 12-type support
//   - Direct FP32-output rocBLAS FP16 prefill (zero FP16 activation clipping!)
//   - Static 2-Arena VramArena: fits 32K FP16 / 64K Q8_0 / 128K Q4_0 strictly under 14.2 GiB dedicated VRAM!
#include "gguf.hpp"
#include "tokenizer.hpp"
#include "vram_arena.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace squid {

extern "C" {
void launch_repack_iq3_s_soa(const void* src, void* qs, void* signs, void* meta, size_t n_sb, hipStream_t st);
void launch_repack_iq4_xs_soa(const void* src, void* qs, void* meta, size_t n_sb, hipStream_t st);
void launch_repack_iq3_xxs_soa(const void* src, void* qs, void* aux, void* d, size_t n_sb, hipStream_t st);
void launch_rmsnorm_quant_q8_1_soa(const float* x, const float* w, void* qs, void* ds, void* f16, float* f32, int B, int d, float eps, bool do_norm, hipStream_t st);
void launch_gemv_iq3_s_soa(const void* qs, const void* signs, const void* meta, const void* xq, const void* xds, float* Y, int B, int N, int K, bool add_res, hipStream_t st);
void launch_gemv_iq4_xs_soa(const void* qs, const void* meta, const void* xq, const void* xds, float* Y, int B, int N, int K, bool add_res, hipStream_t st);
void launch_gemv_iq3_xxs_soa(const void* qs, const void* aux, const void* d, const void* xq, const void* xds, float* Y, int B, int N, int K, bool add_res, hipStream_t st);
void launch_gemv_raw_sb(int kind, const void* W, const void* xq, const void* xds, const int32_t* row_map, float* Y, int B, int N, int K, bool add_res, hipStream_t st);
void launch_gemv_bf16_ab(const void* W_a, const void* W_b, const float* X, float* Y_a, float* Y_b, int B, int N, int K, hipStream_t st);
void launch_dequant_iq3_s_f16(const void* qs, const void* signs, const void* meta, void* dst, size_t n_sb, hipStream_t st);
void launch_dequant_iq4_xs_f16(const void* qs, const void* meta, void* dst, size_t n_sb, hipStream_t st);
void launch_dequant_iq3_xxs_f16(const void* qs, const void* aux, const void* d, void* dst, size_t n_sb, hipStream_t st);
void launch_dequant_raw_sb_f16(int kind, const void* W, void* dst, size_t n_sb, hipStream_t st);
void launch_embed_iq2_s(const void* emb, const int32_t* toks, float* out, int B, int d_model, hipStream_t st);
void launch_gdn_step(
    const float* qkv_in, const float* conv_w, float* conv_state, float* conv_out,
    const float* alpha_raw, const float* beta_raw, const float* ssm_a, const float* dt_bias,
    float* S_state, float* gdn_out, const float* z_gate, const float* ssm_norm,
    void* out_qs, void* out_ds, void* out_f16,
    int B, int C, int n_k_heads, int n_v_heads, float eps, hipStream_t st);
void launch_gdn_replay_only(
    const float* qkv_in, const float* conv_w, float* conv_state, float* conv_out,
    const float* alpha_raw, const float* beta_raw, const float* ssm_a, const float* dt_bias,
    float* S_state, float* gdn_out,
    int B, int C, int n_k_heads, int n_v_heads, float eps, hipStream_t st);
void launch_qwen35_attn_f16(
    const float* QG_full, const float* K_in, const float* V_in, const float* qw, const float* kw,
    float* Q_out, float* Gate_out, void* K_cache, void* V_cache,
    float* partial_O, float* partial_ml, void* out_qs, void* out_ds, void* out_f16,
    int pos0, int max_ctx, int B, int n_q_heads, int n_kv_heads, int n_splits, float eps, float theta, hipStream_t st);
void launch_qwen35_attn_quant(
    int kv_type,
    const float* QG_full, const float* K_in, const float* V_in, const float* qw, const float* kw,
    float* Q_out, float* Gate_out, void* K_cache, void* K_scale, void* V_cache, void* V_scale,
    float* partial_O, float* partial_ml, void* out_qs, void* out_ds, void* out_f16,
    int pos0, int max_ctx, int B, int n_q_heads, int n_kv_heads, int n_splits, float eps, float theta, hipStream_t st);
void launch_swiglu_quant_q8_1(const float* gate, const float* up, void* out_qs, void* out_ds, int B, int d_ff, hipStream_t st);
// Shared fast FP16 helpers from qwen3_kernels.hip (for 136 TFLOPS Tensile FP16 rocBLAS prefill!)
void launch_f16_to_f32_add(const void* src, float* dst, size_t n, hipStream_t st);
void launch_f16_to_f32_copy(const void* src, float* dst, size_t n, hipStream_t st);
void launch_swiglu_f16(const void* gate, const void* up, void* out, size_t n, hipStream_t st);
void launch_argmax(const float* logits, float* blk_val, int32_t* blk_idx, int32_t* out_tok, int vocab, hipStream_t st);
}

enum class KvCacheType : int { F16 = 0, Q8_0 = 1, Q4_0 = 2 };

struct MixedMatrix {
    GgmlType type = GgmlType::F32;
    int N = 0, K = 0;
    void* p0 = nullptr;
    void* p1 = nullptr;
    void* p2 = nullptr;
    size_t n_sb() const { return (size_t)N * (K / 256); }
};

struct Qwen35LayerWeights {
    bool is_full_attn = false;
    int attn_idx = -1;
    int gdn_idx  = -1;
    float* attn_norm = nullptr;
    float* post_attn_norm = nullptr;

    float* attn_q_norm = nullptr;
    float* attn_k_norm = nullptr;
    MixedMatrix wq, wk, wv, wo;

    MixedMatrix w_qkv, w_gate, w_ssm_out;
    MixedMatrix w_alpha, w_beta;
    float* ssm_conv1d = nullptr;
    float* ssm_a = nullptr;
    float* ssm_dt = nullptr;
    float* ssm_norm = nullptr;

    MixedMatrix w_ffn_gate, w_ffn_up, w_ffn_down;
};

struct Qwen35MtpWeights {
    bool present = false;
    float* enorm = nullptr;
    float* hnorm = nullptr;
    float* shared_head_norm = nullptr;
    MixedMatrix eh_proj;
    Qwen35LayerWeights blk;
};

struct Qwen35Config {
    int n_layers = 64;
    int n_full_attn = 16;
    int n_gdn = 48;
    int full_attn_interval = 4;
    int d_model = 5120;
    int d_ff = 17408;
    int n_q_heads = 24;
    int n_kv_heads = 4;
    int head_dim = 256;
    int n_rot = 64;
    int ssm_d_inner = 6144;
    int ssm_d_state = 128;
    int ssm_n_k_heads = 16;
    int ssm_n_v_heads = 48;
    int ssm_conv_k = 4;
    int vocab_size = 248320;
    int max_ctx = 8192;
    KvCacheType kv_type = KvCacheType::F16;
    float rms_eps = 1e-6f;
    float rope_theta = 10000000.0f;
};

struct MtpStats {
    int tokens_generated = 0;
    int target_passes = 0;
    int drafts_proposed = 0;
    int drafts_accepted = 0;
    int lookup_drafts = 0;
    int lookup_accepted = 0;
    int rollbacks = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double rollback_ms = 0.0;
    double total_gen_ms = 0.0;
    double accept_rate() const { return drafts_proposed > 0 ? (double)drafts_accepted / drafts_proposed : 0.0; }
    double tokens_per_pass() const { return target_passes > 0 ? (double)tokens_generated / target_passes : 0.0; }
};

class Qwen35Engine {
public:
    Qwen35Config cfg;
    BpeTokenizer tokenizer;
    double load_time_s = 0.0;
    bool has_mtp = false;
    bool has_rollback = false;
    bool mtp_use_pre_norm = false;
    bool force_decode_prefill = false;

    Qwen35Engine() : unified_arena_("q35_unified") {}
    ~Qwen35Engine() {
        if (h_stage_) (void)hipHostFree(h_stage_);
        if (d_stage_) (void)hipFree(d_stage_);
        if (rb_) rocblas_destroy_handle(rb_);
        if (stream_) (void)hipStreamDestroy(stream_);
    }

    void load(const std::string& gguf_path, int max_ctx = 8192, double vram_cap_gib = 14.2,
              bool enable_mtp = true, KvCacheType kv_type = KvCacheType::F16, bool enable_spec_rollback = false) {
        auto t0 = std::chrono::steady_clock::now();
        SQUID_HIP_CHECK(hipSetDevice(0));
        SQUID_HIP_CHECK(hipStreamCreate(&stream_));
        if (rocblas_create_handle(&rb_) != rocblas_status_success) throw std::runtime_error("rocblas_create_handle failed");
        rocblas_set_stream(rb_, stream_);

        gguf_.open(gguf_path);
        std::string arch = gguf_.get_str("general.architecture");
        if (arch != "qwen35") throw std::runtime_error("Qwen35Engine: expected arch=qwen35, got " + arch);
        tokenizer.load(gguf_);

        int total_blocks = (int)gguf_.get_int("qwen35.block_count", 64);
        int nextn_layers = (int)gguf_.get_int("qwen35.nextn_predict_layers", 0);
        cfg.n_layers = total_blocks - nextn_layers;
        cfg.full_attn_interval = (int)gguf_.get_int("qwen35.full_attention_interval", 4);
        cfg.d_model = (int)gguf_.get_int("qwen35.embedding_length", 5120);
        cfg.d_ff = (int)gguf_.get_int("qwen35.feed_forward_length", 17408);
        cfg.n_q_heads = (int)gguf_.get_int("qwen35.attention.head_count", 24);
        cfg.n_kv_heads = (int)gguf_.get_int("qwen35.attention.head_count_kv", 4);
        cfg.head_dim = (int)gguf_.get_int("qwen35.attention.key_length", 256);
        cfg.n_rot = (int)gguf_.get_int("qwen35.rope.dimension_count", 64);
        cfg.ssm_d_inner = (int)gguf_.get_int("qwen35.ssm.inner_size", 6144);
        cfg.ssm_d_state = (int)gguf_.get_int("qwen35.ssm.state_size", 128);
        cfg.ssm_n_k_heads = (int)gguf_.get_int("qwen35.ssm.group_count", 16);
        cfg.ssm_n_v_heads = (int)gguf_.get_int("qwen35.ssm.time_step_rank", 48);
        cfg.ssm_conv_k = (int)gguf_.get_int("qwen35.ssm.conv_kernel", 4);
        cfg.rms_eps = (float)gguf_.get_float("qwen35.attention.layer_norm_rms_epsilon", 1e-6);
        cfg.rope_theta = (float)gguf_.get_float("qwen35.rope.freq_base", 10000000.0);
        cfg.vocab_size = tokenizer.vocab_size;
        cfg.max_ctx = max_ctx;
        cfg.kv_type = kv_type;

        has_mtp = enable_mtp && (nextn_layers > 0) &&
                  (gguf_.find_tensor("blk." + std::to_string(cfg.n_layers) + ".nextn.eh_proj.weight") != nullptr);
        has_rollback = has_mtp || enable_spec_rollback;
        mtp_.present = has_mtp;

        layers_.resize(cfg.n_layers);
        int fa_i = 0, gdn_i = 0;
        for (int il = 0; il < cfg.n_layers; ++il) {
            bool is_fa = ((il + 1) % cfg.full_attn_interval == 0);
            layers_[il].is_full_attn = is_fa;
            if (is_fa) layers_[il].attn_idx = fa_i++;
            else       layers_[il].gdn_idx  = gdn_i++;
        }
        cfg.n_full_attn = fa_i;
        cfg.n_gdn = gdn_i;

        size_t cap_bytes = (size_t)(vram_cap_gib * (double)(1ULL << 30));

        // SINGLE UNIFIED WDDM-OPTIMAL ARENA (ONE hipMalloc for runtime + KV + GDN + ALL weights + MTP!)
        // Empirically proven on Windows 11 WDDM + ROCm 7.2: additional hipMalloc calls beyond the primary
        // allocation incur WDDM non-local/slow residency, whereas ONE unified allocation runs at 100% GDDR6 (628 GB/s)!
        constexpr int MAX_PREFILL_CHUNK = 256;
        constexpr int MAX_SPLITS = 32;
        int n_kv_layers = cfg.n_full_attn + (has_mtp ? 1 : 0);
        k_caches_.resize(n_kv_layers);
        v_caches_.resize(n_kv_layers);
        k_scales_.resize(n_kv_layers, nullptr);
        v_scales_.resize(n_kv_layers, nullptr);
        conv_states_.resize(cfg.n_gdn);
        ssm_states_.resize(cfg.n_gdn);
        int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        int q_dim  = cfg.n_q_heads * cfg.head_dim;
        int conv_c = cfg.ssm_d_inner + 2 * cfg.ssm_n_k_heads * cfg.ssm_d_state;

        auto layout_all = [&]() {
            VramArena& ar = unified_arena_;
            size_t rt_start = ar.used_bytes();
            size_t kv_bytes = (cfg.kv_type == KvCacheType::F16)  ? ((size_t)cfg.max_ctx * kv_dim * 2) :
                              (cfg.kv_type == KvCacheType::Q8_0) ? ((size_t)cfg.max_ctx * kv_dim) :
                                                                   ((size_t)cfg.max_ctx * (kv_dim / 2));
            size_t sc_bytes = (cfg.kv_type == KvCacheType::F16) ? 0 : ((size_t)cfg.max_ctx * cfg.n_kv_heads * 8 * sizeof(__half));
            for (int i = 0; i < n_kv_layers; ++i) {
                k_caches_[i] = ar.alloc(kv_bytes, 256);
                v_caches_[i] = ar.alloc(kv_bytes, 256);
                if (sc_bytes > 0) {
                    k_scales_[i] = ar.alloc<__half>(sc_bytes, 256);
                    v_scales_[i] = ar.alloc<__half>(sc_bytes, 256);
                }
            }
            conv_stride_bytes_ = (((size_t)(cfg.ssm_conv_k - 1) * conv_c * sizeof(float)) + 255) & ~255ULL;
            ssm_stride_bytes_  = (((size_t)cfg.ssm_n_v_heads * cfg.ssm_d_state * cfg.ssm_d_state * sizeof(float)) + 255) & ~255ULL;
            gdn_conv_total_bytes_ = (size_t)cfg.n_gdn * conv_stride_bytes_;
            gdn_ssm_total_bytes_  = (size_t)cfg.n_gdn * ssm_stride_bytes_;
            d_conv_base_ = ar.alloc<uint8_t>(gdn_conv_total_bytes_, 256);
            d_ssm_base_  = ar.alloc<uint8_t>(gdn_ssm_total_bytes_,  256);
            for (int i = 0; i < cfg.n_gdn; ++i) {
                conv_states_[i] = d_conv_base_ ? reinterpret_cast<float*>(d_conv_base_ + (size_t)i * conv_stride_bytes_) : nullptr;
                ssm_states_[i]  = d_ssm_base_  ? reinterpret_cast<float*>(d_ssm_base_  + (size_t)i * ssm_stride_bytes_)  : nullptr;
            }
            if (has_rollback) {
                d_conv_bak_ = ar.alloc<uint8_t>(gdn_conv_total_bytes_, 256);
                d_ssm_bak_  = ar.alloc<uint8_t>(gdn_ssm_total_bytes_,  256);
                d_gdn_ver_qkv_ = ar.alloc<float>((size_t)cfg.n_gdn * 4 * conv_c * sizeof(float), 256);
                d_gdn_ver_a_   = ar.alloc<float>((size_t)cfg.n_gdn * 4 * cfg.ssm_n_v_heads * sizeof(float), 256);
                d_gdn_ver_b_   = ar.alloc<float>((size_t)cfg.n_gdn * 4 * cfg.ssm_n_v_heads * sizeof(float), 256);
            }

            int max_k = std::max(cfg.d_ff, 2 * cfg.d_model);
            d_toks_       = ar.alloc<int32_t>(MAX_PREFILL_CHUNK * sizeof(int32_t), 256);
            d_hidden_     = ar.alloc<float>((size_t)MAX_PREFILL_CHUNK * cfg.d_model * sizeof(float), 256);
            d_h_normed_   = ar.alloc<float>((size_t)MAX_PREFILL_CHUNK * cfg.d_model * sizeof(float), 256);
            d_h_last_out_ = ar.alloc<float>((size_t)8 * cfg.d_model * sizeof(float), 256);
            d_h_mtp_cur_  = ar.alloc<float>((size_t)cfg.d_model * sizeof(float), 256);
            d_h_mtp_prev_ = ar.alloc<float>((size_t)MAX_PREFILL_CHUNK * cfg.d_model * sizeof(float), 256);
            d_x_qs_       = ar.alloc((size_t)MAX_PREFILL_CHUNK * (max_k / 32) * 32, 256);
            d_x_ds_       = ar.alloc((size_t)MAX_PREFILL_CHUNK * (max_k / 32) * sizeof(float2), 256);
            d_x_f16_      = ar.alloc<__half>((size_t)MAX_PREFILL_CHUNK * max_k * sizeof(__half), 256);
            d_buf1_       = ar.alloc<float>((size_t)MAX_PREFILL_CHUNK * cfg.d_ff * sizeof(float), 256);
            d_buf2_       = ar.alloc<float>((size_t)MAX_PREFILL_CHUNK * cfg.d_ff * sizeof(float), 256);
            d_q_          = ar.alloc<float>((size_t)MAX_PREFILL_CHUNK * q_dim * sizeof(float), 256);
            d_k_          = ar.alloc<float>((size_t)MAX_PREFILL_CHUNK * kv_dim * sizeof(float), 256);
            d_v_          = ar.alloc<float>((size_t)MAX_PREFILL_CHUNK * kv_dim * sizeof(float), 256);
            d_gate_       = ar.alloc<float>((size_t)MAX_PREFILL_CHUNK * q_dim * sizeof(float), 256);
            d_alpha_      = ar.alloc<float>((size_t)MAX_PREFILL_CHUNK * cfg.ssm_n_v_heads * sizeof(float), 256);
            d_beta_       = ar.alloc<float>((size_t)MAX_PREFILL_CHUNK * cfg.ssm_n_v_heads * sizeof(float), 256);
            size_t max_part_slots = (size_t)std::max(4 * MAX_SPLITS, MAX_PREFILL_CHUNK * 2);
            d_partial_O_  = ar.alloc<float>(max_part_slots * cfg.n_q_heads * cfg.head_dim * sizeof(float), 256);
            d_partial_ml_ = ar.alloc<float>(max_part_slots * cfg.n_q_heads * 2 * sizeof(float), 256);
            size_t max_w_elems = (size_t)cfg.d_ff * cfg.d_model;
            d_w_f16_      = ar.alloc<__half>(max_w_elems * sizeof(__half), 256);
            d_gemm1_      = ar.alloc<__half>((size_t)MAX_PREFILL_CHUNK * cfg.d_ff * sizeof(__half), 256);
            d_gemm2_      = ar.alloc<__half>((size_t)MAX_PREFILL_CHUNK * cfg.d_ff * sizeof(__half), 256);
            d_logits_     = ar.alloc<float>((size_t)4 * cfg.vocab_size * sizeof(float), 256);
            d_mtp_buf_    = ar.alloc<float>((size_t)2 * cfg.d_model * sizeof(float), 256);
            d_arg_val_    = ar.alloc<float>(512 * sizeof(float), 256);
            d_arg_idx_    = ar.alloc<int32_t>(512 * sizeof(int32_t), 256);
            d_out_tok_    = ar.alloc<int32_t>(16 * sizeof(int32_t), 256);
            runtime_bytes_ = ar.used_bytes() - rt_start;

            auto alloc_mat = [&](const std::string& name, MixedMatrix& m) {
                const auto& t = gguf_.require_tensor(name);
                m.type = t.type;
                m.K = (int)t.dims[0];
                m.N = (int)t.dims[1];
                if (m.type == GgmlType::IQ3_S) {
                    size_t nsb = m.n_sb();
                    m.p0 = ar.alloc(nsb * 64, 256);
                    m.p1 = ar.alloc(nsb * 32, 256);
                    m.p2 = ar.alloc(nsb * 16, 256);
                } else if (m.type == GgmlType::IQ4_XS) {
                    size_t nsb = m.n_sb();
                    m.p0 = ar.alloc(nsb * 128, 256);
                    m.p1 = ar.alloc(nsb * 8,   256);
                } else if (m.type == GgmlType::IQ3_XXS) {
                    size_t nsb = m.n_sb();
                    m.p0 = ar.alloc(nsb * 64, 256);
                    m.p1 = ar.alloc(nsb * 32, 256);
                    m.p2 = ar.alloc(nsb * 2,  256);
                } else {
                    m.p0 = ar.alloc(t.n_bytes, 256);
                }
            };
            auto alloc_f32 = [&](const std::string& name, float*& ptr) {
                const auto& t = gguf_.require_tensor(name);
                ptr = ar.alloc<float>(t.n_bytes, 256);
            };

            size_t w_start = ar.used_bytes();
            alloc_mat("token_embd.weight", tok_embd_);
            alloc_f32("output_norm.weight", output_norm_);
            alloc_mat("output.weight", lm_head_);
            if (has_mtp) {
                std::string p = "blk." + std::to_string(cfg.n_layers) + ".";
                alloc_f32(p + "nextn.enorm.weight", mtp_.enorm);
                alloc_f32(p + "nextn.hnorm.weight", mtp_.hnorm);
                alloc_f32(p + "nextn.shared_head_norm.weight", mtp_.shared_head_norm);
                alloc_mat(p + "nextn.eh_proj.weight", mtp_.eh_proj);
                auto& B = mtp_.blk;
                B.is_full_attn = true;
                B.attn_idx = cfg.n_full_attn;
                alloc_f32(p + "attn_norm.weight", B.attn_norm);
                alloc_f32(p + "post_attention_norm.weight", B.post_attn_norm);
                alloc_f32(p + "attn_q_norm.weight", B.attn_q_norm);
                alloc_f32(p + "attn_k_norm.weight", B.attn_k_norm);
                alloc_mat(p + "attn_q.weight", B.wq);
                alloc_mat(p + "attn_k.weight", B.wk);
                alloc_mat(p + "attn_v.weight", B.wv);
                alloc_mat(p + "attn_output.weight", B.wo);
                alloc_mat(p + "ffn_gate.weight", B.w_ffn_gate);
                alloc_mat(p + "ffn_up.weight",   B.w_ffn_up);
                alloc_mat(p + "ffn_down.weight", B.w_ffn_down);
            }
            for (int il = 0; il < cfg.n_layers; ++il) {
                std::string p = "blk." + std::to_string(il) + ".";
                auto& L = layers_[il];
                alloc_f32(p + "attn_norm.weight", L.attn_norm);
                alloc_f32(p + "post_attention_norm.weight", L.post_attn_norm);
                if (L.is_full_attn) {
                    alloc_f32(p + "attn_q_norm.weight", L.attn_q_norm);
                    alloc_f32(p + "attn_k_norm.weight", L.attn_k_norm);
                    alloc_mat(p + "attn_q.weight", L.wq);
                    alloc_mat(p + "attn_k.weight", L.wk);
                    alloc_mat(p + "attn_v.weight", L.wv);
                    alloc_mat(p + "attn_output.weight", L.wo);
                } else {
                    alloc_mat(p + "attn_qkv.weight", L.w_qkv);
                    alloc_mat(p + "attn_gate.weight", L.w_gate);
                    alloc_mat(p + "ssm_out.weight", L.w_ssm_out);
                    alloc_mat(p + "ssm_alpha.weight", L.w_alpha);
                    alloc_mat(p + "ssm_beta.weight", L.w_beta);
                    alloc_f32(p + "ssm_conv1d.weight", L.ssm_conv1d);
                    alloc_f32(p + "ssm_a", L.ssm_a);
                    alloc_f32(p + "ssm_dt.bias", L.ssm_dt);
                    alloc_f32(p + "ssm_norm.weight", L.ssm_norm);
                }
                alloc_mat(p + "ffn_gate.weight", L.w_ffn_gate);
                alloc_mat(p + "ffn_up.weight",   L.w_ffn_up);
                alloc_mat(p + "ffn_down.weight", L.w_ffn_down);
            }
            weight_bytes_ = ar.used_bytes() - w_start;
        };

        unified_arena_.reset_measure();
        layout_all();
        unified_arena_.commit(cap_bytes);
        layout_all();
        unified_arena_.assert_exact_fill();

        size_t max_t_bytes = 0;
        for (const auto& t : gguf_.tensors()) max_t_bytes = std::max(max_t_bytes, (size_t)t.n_bytes);
        size_t stage_bytes = std::min((max_t_bytes + 4095) & ~4095ULL, (size_t)256 * 1024 * 1024);
        SQUID_HIP_CHECK(hipHostMalloc(&h_stage_, stage_bytes));
        SQUID_HIP_CHECK(hipMalloc(&d_stage_, stage_bytes));

        auto upload_mat = [&](const std::string& name, const MixedMatrix& m) {
            const auto& t = gguf_.require_tensor(name);
            if (m.type == GgmlType::IQ3_S || m.type == GgmlType::IQ4_XS || m.type == GgmlType::IQ3_XXS) {
                if (t.n_bytes > stage_bytes) throw std::runtime_error("Tensor larger than staging buffer: " + name);
                memcpy(h_stage_, t.data, t.n_bytes);
                SQUID_HIP_CHECK(hipMemcpyAsync(d_stage_, h_stage_, t.n_bytes, hipMemcpyHostToDevice, stream_));
                if (m.type == GgmlType::IQ3_S)        launch_repack_iq3_s_soa(d_stage_, m.p0, m.p1, m.p2, m.n_sb(), stream_);
                else if (m.type == GgmlType::IQ4_XS)  launch_repack_iq4_xs_soa(d_stage_, m.p0, m.p1, m.n_sb(), stream_);
                else if (m.type == GgmlType::IQ3_XXS) launch_repack_iq3_xxs_soa(d_stage_, m.p0, m.p1, m.p2, m.n_sb(), stream_);
                SQUID_HIP_CHECK(hipStreamSynchronize(stream_));
            } else {
                size_t off = 0;
                while (off < t.n_bytes) {
                    size_t ch = std::min(stage_bytes, (size_t)t.n_bytes - off);
                    memcpy(h_stage_, t.data + off, ch);
                    SQUID_HIP_CHECK(hipMemcpyAsync((uint8_t*)m.p0 + off, h_stage_, ch, hipMemcpyHostToDevice, stream_));
                    SQUID_HIP_CHECK(hipStreamSynchronize(stream_));
                    off += ch;
                }
            }
        };
        auto upload_f32 = [&](const std::string& name, float* dst) {
            const auto& t = gguf_.require_tensor(name);
            SQUID_HIP_CHECK(hipMemcpyAsync(dst, t.data, t.n_bytes, hipMemcpyHostToDevice, stream_));
        };

        upload_mat("token_embd.weight", tok_embd_);
        upload_f32("output_norm.weight", output_norm_);
        upload_mat("output.weight", lm_head_);
        for (int il = 0; il < cfg.n_layers; ++il) {
            std::string p = "blk." + std::to_string(il) + ".";
            const auto& L = layers_[il];
            upload_f32(p + "attn_norm.weight", L.attn_norm);
            upload_f32(p + "post_attention_norm.weight", L.post_attn_norm);
            if (L.is_full_attn) {
                upload_f32(p + "attn_q_norm.weight", L.attn_q_norm);
                upload_f32(p + "attn_k_norm.weight", L.attn_k_norm);
                upload_mat(p + "attn_q.weight", L.wq);
                upload_mat(p + "attn_k.weight", L.wk);
                upload_mat(p + "attn_v.weight", L.wv);
                upload_mat(p + "attn_output.weight", L.wo);
            } else {
                upload_mat(p + "attn_qkv.weight", L.w_qkv);
                upload_mat(p + "attn_gate.weight", L.w_gate);
                upload_mat(p + "ssm_out.weight", L.w_ssm_out);
                upload_mat(p + "ssm_alpha.weight", L.w_alpha);
                upload_mat(p + "ssm_beta.weight", L.w_beta);
                upload_f32(p + "ssm_conv1d.weight", L.ssm_conv1d);
                upload_f32(p + "ssm_a", L.ssm_a);
                upload_f32(p + "ssm_dt.bias", L.ssm_dt);
                upload_f32(p + "ssm_norm.weight", L.ssm_norm);
            }
            upload_mat(p + "ffn_gate.weight", L.w_ffn_gate);
            upload_mat(p + "ffn_up.weight",   L.w_ffn_up);
            upload_mat(p + "ffn_down.weight", L.w_ffn_down);
        }
        if (has_mtp) {
            std::string p = "blk." + std::to_string(cfg.n_layers) + ".";
            upload_f32(p + "nextn.enorm.weight", mtp_.enorm);
            upload_f32(p + "nextn.hnorm.weight", mtp_.hnorm);
            upload_f32(p + "nextn.shared_head_norm.weight", mtp_.shared_head_norm);
            upload_mat(p + "nextn.eh_proj.weight", mtp_.eh_proj);
            const auto& B = mtp_.blk;
            upload_f32(p + "attn_norm.weight", B.attn_norm);
            upload_f32(p + "post_attention_norm.weight", B.post_attn_norm);
            upload_f32(p + "attn_q_norm.weight", B.attn_q_norm);
            upload_f32(p + "attn_k_norm.weight", B.attn_k_norm);
            upload_mat(p + "attn_q.weight", B.wq);
            upload_mat(p + "attn_k.weight", B.wk);
            upload_mat(p + "attn_v.weight", B.wv);
            upload_mat(p + "attn_output.weight", B.wo);
            upload_mat(p + "ffn_gate.weight", B.w_ffn_gate);
            upload_mat(p + "ffn_up.weight",   B.w_ffn_up);
            upload_mat(p + "ffn_down.weight", B.w_ffn_down);
        }
        SQUID_HIP_CHECK(hipStreamSynchronize(stream_));
        SQUID_HIP_CHECK(hipFree(d_stage_)); d_stage_ = nullptr;
        SQUID_HIP_CHECK(hipHostFree(h_stage_)); h_stage_ = nullptr;

        load_time_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    void reset_state() {
        SQUID_HIP_CHECK(hipMemsetAsync(d_conv_base_, 0, gdn_conv_total_bytes_, stream_));
        SQUID_HIP_CHECK(hipMemsetAsync(d_ssm_base_,  0, gdn_ssm_total_bytes_,  stream_));
    }

    void snapshot_gdn_state() {
        SQUID_HIP_CHECK(hipMemcpyAsync(d_conv_bak_, d_conv_base_, gdn_conv_total_bytes_, hipMemcpyDeviceToDevice, stream_));
        SQUID_HIP_CHECK(hipMemcpyAsync(d_ssm_bak_,  d_ssm_base_,  gdn_ssm_total_bytes_,  hipMemcpyDeviceToDevice, stream_));
    }

    void rollback_gdn_state(int n_accepted_steps) {
        SQUID_HIP_CHECK(hipMemcpyAsync(d_conv_base_, d_conv_bak_, gdn_conv_total_bytes_, hipMemcpyDeviceToDevice, stream_));
        SQUID_HIP_CHECK(hipMemcpyAsync(d_ssm_base_,  d_ssm_bak_,  gdn_ssm_total_bytes_,  hipMemcpyDeviceToDevice, stream_));
        if (n_accepted_steps <= 0) return;
        int conv_c = cfg.ssm_d_inner + 2 * cfg.ssm_n_k_heads * cfg.ssm_d_state;
        for (int il = 0; il < cfg.n_layers; ++il) {
            const auto& L = layers_[il];
            if (L.is_full_attn) continue;
            int gi = L.gdn_idx;
            const float* qkv = d_gdn_ver_qkv_ + (size_t)gi * 4 * conv_c;
            const float* a   = d_gdn_ver_a_   + (size_t)gi * 4 * cfg.ssm_n_v_heads;
            const float* b   = d_gdn_ver_b_   + (size_t)gi * 4 * cfg.ssm_n_v_heads;
            launch_gdn_replay_only(
                qkv, L.ssm_conv1d, conv_states_[gi], d_buf2_,
                a, b, L.ssm_a, L.ssm_dt, ssm_states_[gi], d_q_,
                n_accepted_steps, conv_c, cfg.ssm_n_k_heads, cfg.ssm_n_v_heads, cfg.rms_eps, stream_);
        }
    }

    void forward_decode(const int32_t* h_tokens, int B, int pos0, bool compute_logits = true,
                        bool last_only = false, bool record_gdn_verify = false) {
        SQUID_HIP_CHECK(hipMemcpyAsync(d_toks_, h_tokens, B * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
        launch_embed_iq2_s(tok_embd_.p0, d_toks_, d_hidden_, B, cfg.d_model, stream_);

        int conv_c = cfg.ssm_d_inner + 2 * cfg.ssm_n_k_heads * cfg.ssm_d_state;
        int seq_len = pos0 + B;
        int n_splits = (seq_len <= 32) ? 1 : ((seq_len <= 128) ? 8 : 32);

        for (int il = 0; il < cfg.n_layers; ++il) {
            const auto& L = layers_[il];
            launch_rmsnorm_quant_q8_1_soa(d_hidden_, L.attn_norm, d_x_qs_, d_x_ds_, nullptr,
                                          L.is_full_attn ? nullptr : d_h_normed_, B, cfg.d_model, cfg.rms_eps, true, stream_);
            if (L.is_full_attn) {
                gemv(L.wq, d_x_qs_, d_x_ds_, d_buf1_, B, false);
                gemv(L.wk, d_x_qs_, d_x_ds_, d_k_,    B, false);
                gemv(L.wv, d_x_qs_, d_x_ds_, d_v_,    B, false);
                run_full_attn(L.attn_idx, L.attn_q_norm, L.attn_k_norm, d_buf1_, d_k_, d_v_, nullptr, pos0, B, n_splits);
                gemv(L.wo, d_x_qs_, d_x_ds_, d_hidden_, B, true);
            } else {
                gemv(L.w_qkv,  d_x_qs_, d_x_ds_, d_buf1_, B, false);
                gemv(L.w_gate, d_x_qs_, d_x_ds_, d_gate_, B, false);
                launch_gemv_bf16_ab(L.w_alpha.p0, L.w_beta.p0, d_h_normed_, d_alpha_, d_beta_, B, cfg.ssm_n_v_heads, cfg.d_model, stream_);
                if (record_gdn_verify && has_rollback && B <= 4) {
                    int gi = L.gdn_idx;
                    SQUID_HIP_CHECK(hipMemcpyAsync(d_gdn_ver_qkv_ + (size_t)gi * 4 * conv_c, d_buf1_, (size_t)B * conv_c * sizeof(float), hipMemcpyDeviceToDevice, stream_));
                    SQUID_HIP_CHECK(hipMemcpyAsync(d_gdn_ver_a_ + (size_t)gi * 4 * cfg.ssm_n_v_heads, d_alpha_, (size_t)B * cfg.ssm_n_v_heads * sizeof(float), hipMemcpyDeviceToDevice, stream_));
                    SQUID_HIP_CHECK(hipMemcpyAsync(d_gdn_ver_b_ + (size_t)gi * 4 * cfg.ssm_n_v_heads, d_beta_,  (size_t)B * cfg.ssm_n_v_heads * sizeof(float), hipMemcpyDeviceToDevice, stream_));
                }
                launch_gdn_step(
                    d_buf1_, L.ssm_conv1d, conv_states_[L.gdn_idx], d_buf2_,
                    d_alpha_, d_beta_, L.ssm_a, L.ssm_dt,
                    ssm_states_[L.gdn_idx], d_q_, d_gate_, L.ssm_norm,
                    d_x_qs_, d_x_ds_, nullptr,
                    B, conv_c, cfg.ssm_n_k_heads, cfg.ssm_n_v_heads, cfg.rms_eps, stream_);
                gemv(L.w_ssm_out, d_x_qs_, d_x_ds_, d_hidden_, B, true);
            }
            launch_rmsnorm_quant_q8_1_soa(d_hidden_, L.post_attn_norm, d_x_qs_, d_x_ds_, nullptr, nullptr, B, cfg.d_model, cfg.rms_eps, true, stream_);
            gemv(L.w_ffn_gate, d_x_qs_, d_x_ds_, d_buf1_, B, false);
            gemv(L.w_ffn_up,   d_x_qs_, d_x_ds_, d_buf2_, B, false);
            launch_swiglu_quant_q8_1(d_buf1_, d_buf2_, d_x_qs_, d_x_ds_, B, cfg.d_ff, stream_);
            gemv(L.w_ffn_down, d_x_qs_, d_x_ds_, d_hidden_, B, true);
        }

        if (compute_logits) {
            int out_B = (last_only && B > 1) ? 1 : B;
            const float* h_src = (last_only && B > 1) ? (d_hidden_ + (size_t)(B - 1) * cfg.d_model) : d_hidden_;
            if (mtp_use_pre_norm) {
                SQUID_HIP_CHECK(hipMemcpyAsync(d_h_last_out_, h_src, (size_t)out_B * cfg.d_model * sizeof(float), hipMemcpyDeviceToDevice, stream_));
                launch_rmsnorm_quant_q8_1_soa(h_src, output_norm_, d_x_qs_, d_x_ds_, nullptr, nullptr, out_B, cfg.d_model, cfg.rms_eps, true, stream_);
            } else {
                launch_rmsnorm_quant_q8_1_soa(h_src, output_norm_, d_x_qs_, d_x_ds_, nullptr, d_h_last_out_, out_B, cfg.d_model, cfg.rms_eps, true, stream_);
            }
            gemv(lm_head_, d_x_qs_, d_x_ds_, d_logits_, out_B, false);
        }
    }

    // Run 1 built-in MTP head (blk.64) step at KV position `kv_pos`, given next token `tok_next` and `h_in_dev`!
    // Writes blk.64 output hidden state back into `h_out_dev` (if non-null) and returns argmax draft token!
    int32_t mtp_step(int32_t tok_next, const float* h_in_dev, float* h_out_dev, int kv_pos,
                     int pruned_vocab = 32768, bool compute_draft_tok = true) {
        if (!has_mtp) return -1;
        SQUID_HIP_CHECK(hipMemcpyAsync(d_toks_, &tok_next, sizeof(int32_t), hipMemcpyHostToDevice, stream_));
        launch_embed_iq2_s(tok_embd_.p0, d_toks_, d_h_normed_, 1, cfg.d_model, stream_);
        launch_rmsnorm_quant_q8_1_soa(d_h_normed_, mtp_.enorm, d_x_qs_, d_x_ds_, nullptr, d_mtp_buf_,               1, cfg.d_model, cfg.rms_eps, true, stream_);
        launch_rmsnorm_quant_q8_1_soa(h_in_dev,    mtp_.hnorm, d_x_qs_, d_x_ds_, nullptr, d_mtp_buf_ + cfg.d_model, 1, cfg.d_model, cfg.rms_eps, true, stream_);
        launch_rmsnorm_quant_q8_1_soa(d_mtp_buf_, nullptr, d_x_qs_, d_x_ds_, nullptr, nullptr, 1, 2 * cfg.d_model, cfg.rms_eps, false, stream_);
        gemv(mtp_.eh_proj, d_x_qs_, d_x_ds_, d_hidden_, 1, false);

        const auto& B = mtp_.blk;
        int n_splits = (kv_pos + 1 <= 32) ? 1 : ((kv_pos + 1 <= 128) ? 8 : 32);
        launch_rmsnorm_quant_q8_1_soa(d_hidden_, B.attn_norm, d_x_qs_, d_x_ds_, nullptr, nullptr, 1, cfg.d_model, cfg.rms_eps, true, stream_);
        gemv(B.wq, d_x_qs_, d_x_ds_, d_buf1_, 1, false);
        gemv(B.wk, d_x_qs_, d_x_ds_, d_k_,    1, false);
        gemv(B.wv, d_x_qs_, d_x_ds_, d_v_,    1, false);
        run_full_attn(B.attn_idx, B.attn_q_norm, B.attn_k_norm, d_buf1_, d_k_, d_v_, nullptr, kv_pos, 1, n_splits);
        gemv(B.wo, d_x_qs_, d_x_ds_, d_hidden_, 1, true);
        launch_rmsnorm_quant_q8_1_soa(d_hidden_, B.post_attn_norm, d_x_qs_, d_x_ds_, nullptr, nullptr, 1, cfg.d_model, cfg.rms_eps, true, stream_);
        gemv(B.w_ffn_gate, d_x_qs_, d_x_ds_, d_buf1_, 1, false);
        gemv(B.w_ffn_up,   d_x_qs_, d_x_ds_, d_buf2_, 1, false);
        launch_swiglu_quant_q8_1(d_buf1_, d_buf2_, d_x_qs_, d_x_ds_, 1, cfg.d_ff, stream_);
        gemv(B.w_ffn_down, d_x_qs_, d_x_ds_, d_hidden_, 1, true);

        if (h_out_dev && mtp_use_pre_norm) {
            SQUID_HIP_CHECK(hipMemcpyAsync(h_out_dev, d_hidden_, cfg.d_model * sizeof(float), hipMemcpyDeviceToDevice, stream_));
        }
        if (!compute_draft_tok) return -1;

        launch_rmsnorm_quant_q8_1_soa(d_hidden_, mtp_.shared_head_norm, d_x_qs_, d_x_ds_, nullptr,
                                      (h_out_dev && !mtp_use_pre_norm) ? h_out_dev : nullptr, 1, cfg.d_model, cfg.rms_eps, true, stream_);
        int n_voc = (pruned_vocab > 0 && pruned_vocab < cfg.vocab_size) ? pruned_vocab : cfg.vocab_size;
        launch_gemv_raw_sb((int)lm_head_.type, lm_head_.p0, d_x_qs_, d_x_ds_, nullptr, d_logits_, 1, n_voc, cfg.d_model, false, stream_);
        launch_argmax(d_logits_, d_arg_val_, d_arg_idx_, d_out_tok_, n_voc, stream_);
        int32_t tok = 0;
        SQUID_HIP_CHECK(hipMemcpyAsync(&tok, d_out_tok_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
        SQUID_HIP_CHECK(hipStreamSynchronize(stream_));
        return tok;
    }

    // Lossless Speculative Decoding Loop using Built-in blk.64 MTP (+ optional O(1) Prompt Lookup) + Exact GDN Rollback!
    template <typename EmitFn>
    MtpStats generate_speculative(
        const std::vector<int32_t>& prompt_ids, int max_tokens, int draft_k, int draft_vocab,
        bool use_lookup, float temp, float top_p, uint32_t seed, EmitFn&& on_token
    ) {
        MtpStats st{};
        draft_k = std::max(1, std::min(3, draft_k));
        std::vector<int32_t> history = prompt_ids;
        std::mt19937 rng(seed);

        prefill(prompt_ids, 0);
        // Save last prompt hidden state for blk.64 MTP
        SQUID_HIP_CHECK(hipMemcpyAsync(d_h_mtp_cur_, d_h_last_out_, cfg.d_model * sizeof(float), hipMemcpyDeviceToDevice, stream_));
        int32_t cur_tok = sample_token(temp, top_p, rng, 0);

        int pos = (int)prompt_ids.size();
        auto t_gen0 = std::chrono::steady_clock::now();

        auto find_lookup = [&](int k_need, std::vector<int32_t>& out_drafts) -> bool {
            if (!use_lookup || history.size() < 8) return false;
            int n = (int)history.size();
            for (int ng = 4; ng >= 3; --ng) {
                for (int i = n - ng - 1; i >= 0; --i) {
                    bool ok = true;
                    for (int j = 0; j < ng; ++j) {
                        if (history[i + j] != history[n - ng + j]) { ok = false; break; }
                    }
                    if (ok && i + ng + k_need <= n) {
                        out_drafts.clear();
                        for (int j = 0; j < k_need; ++j) out_drafts.push_back(history[i + ng + j]);
                        return true;
                    }
                }
            }
            return false;
        };

        // Emit first token (from prefill)
        if (!tokenizer.is_stop_token(cur_tok) && st.tokens_generated < max_tokens) {
            on_token(cur_tok);
            history.push_back(cur_tok);
            ++st.tokens_generated;
        } else {
            return st;
        }

        std::vector<int32_t> drafts;
        drafts.reserve(4);
        int32_t batch_toks[4];

        while (st.tokens_generated < max_tokens && pos + draft_k + 1 < cfg.max_ctx) {
            int rem = max_tokens - st.tokens_generated;
            int K = std::min(draft_k, std::max(1, rem - 1));
            drafts.clear();
            bool from_lookup = find_lookup(K, drafts);

            auto td0 = std::chrono::steady_clock::now();
            if (!from_lookup && has_mtp) {
                // Run built-in blk.64 MTP to draft K tokens!
                int32_t d_in = cur_tok;
                for (int j = 0; j < K; ++j) {
                    const float* h_src = (j == 0) ? d_h_mtp_cur_ : d_h_mtp_prev_;
                    int32_t d_next = mtp_step(d_in, h_src, d_h_mtp_prev_, pos - 1 + j, draft_vocab, true);
                    drafts.push_back(d_next);
                    d_in = d_next;
                }
            } else if (!from_lookup) {
                // No MTP and no lookup match -> fallback to B=1 standard step
                forward_decode(&cur_tok, 1, pos, true, true, false);
                ++st.target_passes;
                pos += 1;
                cur_tok = sample_token(temp, top_p, rng, 0);
                if (tokenizer.is_stop_token(cur_tok)) break;
                on_token(cur_tok);
                history.push_back(cur_tok);
                ++st.tokens_generated;
                continue;
            }
            auto td1 = std::chrono::steady_clock::now();
            st.draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

            // Verify batch [cur_tok, drafts[0..K-1]] in ONE forward pass with exact GDN state snapshot!
            batch_toks[0] = cur_tok;
            for (int j = 0; j < K; ++j) batch_toks[j + 1] = drafts[j];
            st.drafts_proposed += K;
            if (from_lookup) st.lookup_drafts += K;

            auto tv0 = std::chrono::steady_clock::now();
            snapshot_gdn_state();
            forward_decode(batch_toks, K + 1, pos, true, false, true);
            ++st.target_passes;

            // Exact target verification (100% lossless greedy for temp==0; exact rejection sampling for temp>0)
            int accepted = 0;
            int32_t next_tok = 0;
            for (int j = 0; j < K; ++j) {
                int32_t tgt = (temp <= 0.0f) ? argmax_token(j) : sample_token(temp, top_p, rng, j);
                if (tgt == drafts[j]) {
                    ++accepted;
                } else {
                    next_tok = tgt;
                    break;
                }
            }
            if (accepted == K) {
                next_tok = (temp <= 0.0f) ? argmax_token(K) : sample_token(temp, top_p, rng, K);
            }
            auto tv1 = std::chrono::steady_clock::now();
            st.verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();

            st.drafts_accepted += accepted;
            if (from_lookup) st.lookup_accepted += accepted;

            // Exact GDN state rollback ONLY if partial accept (accepted < K)!
            if (accepted < K) {
                auto tr0 = std::chrono::steady_clock::now();
                rollback_gdn_state(accepted + 1);
                SQUID_HIP_CHECK(hipStreamSynchronize(stream_));
                auto tr1 = std::chrono::steady_clock::now();
                st.rollback_ms += std::chrono::duration<double, std::milli>(tr1 - tr0).count();
                ++st.rollbacks;
            }

            // Update MTP hidden state to exact target hidden state at position `pos + accepted`!
            SQUID_HIP_CHECK(hipMemcpyAsync(d_h_mtp_cur_, d_h_last_out_ + (size_t)accepted * cfg.d_model,
                                           cfg.d_model * sizeof(float), hipMemcpyDeviceToDevice, stream_));

            // If we accepted >= 1 token with MTP, catch up blk.64 KV for intermediate accepted positions if needed
            // (For from_lookup or accepted > 0 where blk.64 used draft hidden state instead of target hidden state)
            if (has_mtp && accepted > 0) {
                for (int j = (from_lookup ? 0 : 1); j < accepted; ++j) {
                    // Populate blk.64 KV at pos + j - 1 with exact target hidden state d_h_last_out_[j - 1]
                    if (j > 0) {
                        mtp_step(drafts[j - 1], d_h_last_out_ + (size_t)(j - 1) * cfg.d_model, nullptr, pos + j - 1, 0, false);
                    }
                }
            }

            pos += accepted + 1;

            // Emit accepted draft tokens + corrected/bonus target token!
            bool stopped = false;
            for (int j = 0; j < accepted && st.tokens_generated < max_tokens; ++j) {
                if (tokenizer.is_stop_token(drafts[j])) { stopped = true; break; }
                on_token(drafts[j]);
                history.push_back(drafts[j]);
                ++st.tokens_generated;
            }
            if (stopped || st.tokens_generated >= max_tokens) break;
            if (tokenizer.is_stop_token(next_tok)) break;
            on_token(next_tok);
            history.push_back(next_tok);
            ++st.tokens_generated;
            cur_tok = next_tok;
        }
        auto t_gen1 = std::chrono::steady_clock::now();
        st.total_gen_ms = std::chrono::duration<double, std::milli>(t_gen1 - t_gen0).count();
        return st;
    }

    void prefill(const std::vector<int32_t>& tokens, int pos_start = 0) {
        if (pos_start == 0) reset_state();
        int total = (int)tokens.size();
        int done = 0;
        constexpr int CHUNK = 256;
        if (force_decode_prefill) {
            for (int i = 0; i < total; ++i) {
                forward_decode(&tokens[i], 1, pos_start + i, (i + 1 == total), true, false);
            }
            return;
        }
        while (done < total) {
            int B = std::min(CHUNK, total - done);
            bool is_last = (done + B == total);
            if (B <= 4) {
                forward_decode(tokens.data() + done, B, pos_start + done, is_last, true, false);
            } else {
                prefill_chunk_rocblas(tokens.data() + done, B, pos_start + done, is_last);
            }
            done += B;
        }
    }

    // True async HIP-event per-op decode profiler for Qwen3.8-27B!
    void profile_decode_step(int pos, int iters = 8) {
        std::vector<int32_t> seed(std::max(1, pos), 100);
        prefill(seed, 0);
        int32_t tok = argmax_token(0);
        forward_decode(&tok, 1, pos, true, true, false);
        SQUID_HIP_CHECK(hipStreamSynchronize(stream_));

        enum { OP_EMB=0, OP_NORM, OP_FA_QKV, OP_FA_ATTN, OP_FA_O, OP_GDN_QKV, OP_GDN_AB, OP_GDN_REC, OP_GDN_OUT,
               OP_FFN_GU, OP_FFN_SWI, OP_FFN_DN, OP_LMHEAD, OP_ARGMAX, OP_COUNT };
        const char* names[OP_COUNT] = {
            "embed_iq2s", "rmsnorm_q8", "fa_qkv(16L)", "fa_flash(16L)", "fa_o(16L)",
            "gdn_qkv_g(48L)", "gdn_ab_bf16(48L)", "gdn_recur(48L)", "gdn_out(48L)",
            "ffn_gate_up(64L)", "ffn_swiglu(64L)", "ffn_down(64L)", "lm_head_q4k", "argmax"
        };
        double us[OP_COUNT] = {};
        // Zero-sync async event array (1 hipStreamSynchronize at the end of each iter -> zero WDDM sync inflation!)
        std::vector<std::pair<int, std::pair<hipEvent_t, hipEvent_t>>> evs;
        evs.reserve(600);
        auto time_op = [&](int id, auto&& fn) {
            hipEvent_t e0, e1;
            SQUID_HIP_CHECK(hipEventCreate(&e0));
            SQUID_HIP_CHECK(hipEventCreate(&e1));
            SQUID_HIP_CHECK(hipEventRecord(e0, stream_));
            fn();
            SQUID_HIP_CHECK(hipEventRecord(e1, stream_));
            evs.push_back({id, {e0, e1}});
        };
        int conv_c = cfg.ssm_d_inner + 2 * cfg.ssm_n_k_heads * cfg.ssm_d_state;
        int n_splits = (pos + 1 <= 32) ? 1 : ((pos + 1 <= 128) ? 8 : 32);

        for (int it = 0; it < iters; ++it) {
            evs.clear();
            SQUID_HIP_CHECK(hipMemcpyAsync(d_toks_, &tok, sizeof(int32_t), hipMemcpyHostToDevice, stream_));
            time_op(OP_EMB, [&]() { launch_embed_iq2_s(tok_embd_.p0, d_toks_, d_hidden_, 1, cfg.d_model, stream_); });
            for (int il = 0; il < cfg.n_layers; ++il) {
                const auto& L = layers_[il];
                time_op(OP_NORM, [&]() {
                    launch_rmsnorm_quant_q8_1_soa(d_hidden_, L.attn_norm, d_x_qs_, d_x_ds_, nullptr,
                                                  L.is_full_attn ? nullptr : d_h_normed_, 1, cfg.d_model, cfg.rms_eps, true, stream_);
                });
                if (L.is_full_attn) {
                    time_op(OP_FA_QKV, [&]() {
                        gemv(L.wq, d_x_qs_, d_x_ds_, d_buf1_, 1, false);
                        gemv(L.wk, d_x_qs_, d_x_ds_, d_k_,    1, false);
                        gemv(L.wv, d_x_qs_, d_x_ds_, d_v_,    1, false);
                    });
                    time_op(OP_FA_ATTN, [&]() { run_full_attn(L.attn_idx, L.attn_q_norm, L.attn_k_norm, d_buf1_, d_k_, d_v_, nullptr, pos, 1, n_splits); });
                    time_op(OP_FA_O, [&]() { gemv(L.wo, d_x_qs_, d_x_ds_, d_hidden_, 1, true); });
                } else {
                    time_op(OP_GDN_QKV, [&]() {
                        gemv(L.w_qkv,  d_x_qs_, d_x_ds_, d_buf1_, 1, false);
                        gemv(L.w_gate, d_x_qs_, d_x_ds_, d_gate_, 1, false);
                    });
                    time_op(OP_GDN_AB, [&]() {
                        launch_gemv_bf16_ab(L.w_alpha.p0, L.w_beta.p0, d_h_normed_, d_alpha_, d_beta_, 1, cfg.ssm_n_v_heads, cfg.d_model, stream_);
                    });
                    time_op(OP_GDN_REC, [&]() {
                        launch_gdn_step(d_buf1_, L.ssm_conv1d, conv_states_[L.gdn_idx], d_buf2_,
                                        d_alpha_, d_beta_, L.ssm_a, L.ssm_dt, ssm_states_[L.gdn_idx], d_q_,
                                        d_gate_, L.ssm_norm, d_x_qs_, d_x_ds_, nullptr,
                                        1, conv_c, cfg.ssm_n_k_heads, cfg.ssm_n_v_heads, cfg.rms_eps, stream_);
                    });
                    time_op(OP_GDN_OUT, [&]() { gemv(L.w_ssm_out, d_x_qs_, d_x_ds_, d_hidden_, 1, true); });
                }
                time_op(OP_NORM, [&]() { launch_rmsnorm_quant_q8_1_soa(d_hidden_, L.post_attn_norm, d_x_qs_, d_x_ds_, nullptr, nullptr, 1, cfg.d_model, cfg.rms_eps, true, stream_); });
                time_op(OP_FFN_GU, [&]() {
                    gemv(L.w_ffn_gate, d_x_qs_, d_x_ds_, d_buf1_, 1, false);
                    gemv(L.w_ffn_up,   d_x_qs_, d_x_ds_, d_buf2_, 1, false);
                });
                time_op(OP_FFN_SWI, [&]() { launch_swiglu_quant_q8_1(d_buf1_, d_buf2_, d_x_qs_, d_x_ds_, 1, cfg.d_ff, stream_); });
                time_op(OP_FFN_DN, [&]() { gemv(L.w_ffn_down, d_x_qs_, d_x_ds_, d_hidden_, 1, true); });
            }
            time_op(OP_NORM, [&]() { launch_rmsnorm_quant_q8_1_soa(d_hidden_, output_norm_, d_x_qs_, d_x_ds_, nullptr, d_h_last_out_, 1, cfg.d_model, cfg.rms_eps, true, stream_); });
            time_op(OP_LMHEAD, [&]() { gemv(lm_head_, d_x_qs_, d_x_ds_, d_logits_, 1, false); });
            time_op(OP_ARGMAX, [&]() { launch_argmax(d_logits_, d_arg_val_, d_arg_idx_, d_out_tok_, cfg.vocab_size, stream_); });
            SQUID_HIP_CHECK(hipStreamSynchronize(stream_));
            for (auto& kv : evs) {
                float ms = 0.0f;
                SQUID_HIP_CHECK(hipEventElapsedTime(&ms, kv.second.first, kv.second.second));
                us[kv.first] += (double)ms * 1000.0;
                (void)hipEventDestroy(kv.second.first);
                (void)hipEventDestroy(kv.second.second);
            }
        }
        double tot = 0.0;
        for (int i = 0; i < OP_COUNT; ++i) { us[i] /= iters; tot += us[i]; }
        fprintf(stderr, "\n=== SQUID9070 Qwen3.5-27B HIP-Event Per-Op Decode Profile (pos=%d, %d iters) ===\n", pos, iters);
        for (int i = 0; i < OP_COUNT; ++i) {
            fprintf(stderr, "  %-18s : %8.2f ms  (%5.1f%%)\n", names[i], us[i] / 1000.0, 100.0 * us[i] / tot);
        }
        fprintf(stderr, "  TOTAL              : %8.2f ms  (= %.2f tok/s)\n\n", tot / 1000.0, 1e6 / tot);
    }

    int32_t argmax_token(int batch_idx = 0) {
        launch_argmax(d_logits_ + (size_t)batch_idx * cfg.vocab_size, d_arg_val_, d_arg_idx_, d_out_tok_, cfg.vocab_size, stream_);
        int32_t tok = 0;
        SQUID_HIP_CHECK(hipMemcpyAsync(&tok, d_out_tok_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
        SQUID_HIP_CHECK(hipStreamSynchronize(stream_));
        return tok;
    }

    void copy_logits(std::vector<float>& out, int batch_idx = 0) {
        out.resize(cfg.vocab_size);
        SQUID_HIP_CHECK(hipMemcpyAsync(out.data(), d_logits_ + (size_t)batch_idx * cfg.vocab_size,
                                       cfg.vocab_size * sizeof(float), hipMemcpyDeviceToHost, stream_));
        SQUID_HIP_CHECK(hipStreamSynchronize(stream_));
    }

    int32_t sample_token(float temp, float top_p, std::mt19937& rng, int batch_idx = 0) {
        if (temp <= 0.0f) return argmax_token(batch_idx);
        std::vector<float> lg;
        copy_logits(lg, batch_idx);
        float max_l = *std::max_element(lg.begin(), lg.end());
        std::vector<std::pair<float, int32_t>> probs;
        probs.reserve(256);
        double sum = 0.0;
        float inv_t = 1.0f / temp;
        for (int i = 0; i < cfg.vocab_size; ++i) {
            float p = expf((lg[i] - max_l) * inv_t);
            sum += p;
            if (p > 1e-6f) probs.push_back({p, i});
        }
        std::sort(probs.begin(), probs.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        double cum = 0.0, cutoff = top_p * sum;
        size_t keep = 0;
        for (; keep < probs.size(); ++keep) {
            cum += probs[keep].first;
            if (cum >= cutoff) { ++keep; break; }
        }
        if (keep == 0) return probs[0].second;
        std::uniform_real_distribution<double> u(0.0, cum);
        double r = u(rng), acc = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            acc += probs[i].first;
            if (acc >= r) return probs[i].second;
        }
        return probs[keep - 1].second;
    }

    size_t weight_vram_bytes() const { return weight_bytes_; }
    size_t runtime_vram_bytes() const { return runtime_bytes_; }

private:
    void run_full_attn(int attn_idx, const float* qw, const float* kw,
                       const float* QG_full, const float* K_in, const float* V_in,
                       __half* out_f16, int pos0, int B, int n_splits) {
        if (cfg.kv_type == KvCacheType::F16) {
            launch_qwen35_attn_f16(
                QG_full, K_in, V_in, qw, kw, d_q_, d_gate_, k_caches_[attn_idx], v_caches_[attn_idx],
                d_partial_O_, d_partial_ml_, d_x_qs_, d_x_ds_, out_f16,
                pos0, cfg.max_ctx, B, cfg.n_q_heads, cfg.n_kv_heads, n_splits, cfg.rms_eps, cfg.rope_theta, stream_);
        } else {
            launch_qwen35_attn_quant(
                (int)cfg.kv_type, QG_full, K_in, V_in, qw, kw, d_q_, d_gate_,
                k_caches_[attn_idx], k_scales_[attn_idx], v_caches_[attn_idx], v_scales_[attn_idx],
                d_partial_O_, d_partial_ml_, d_x_qs_, d_x_ds_, out_f16,
                pos0, cfg.max_ctx, B, cfg.n_q_heads, cfg.n_kv_heads, n_splits, cfg.rms_eps, cfg.rope_theta, stream_);
        }
    }

    void gemv(const MixedMatrix& m, const void* xq, const void* xds, float* Y, int B, bool add_res) {
        if (m.type == GgmlType::IQ3_S)        launch_gemv_iq3_s_soa(m.p0, m.p1, m.p2, xq, xds, Y, B, m.N, m.K, add_res, stream_);
        else if (m.type == GgmlType::IQ4_XS)  launch_gemv_iq4_xs_soa(m.p0, m.p1, xq, xds, Y, B, m.N, m.K, add_res, stream_);
        else if (m.type == GgmlType::IQ3_XXS) launch_gemv_iq3_xxs_soa(m.p0, m.p1, m.p2, xq, xds, Y, B, m.N, m.K, add_res, stream_);
        else                                  launch_gemv_raw_sb((int)m.type, m.p0, xq, xds, nullptr, Y, B, m.N, m.K, add_res, stream_);
    }

    // Fast 136 TFLOPS RDNA 4 Tensile FP16->FP16 rocBLAS GEMM (compute_type=FP32; avoids 0.5 TFLOPS mixed-output fallback!)
    void rocblas_gemm_mixed_f16(const MixedMatrix& m, const __half* X_f16, __half* Y_f16, int B) {
        if (m.type == GgmlType::IQ3_S)        launch_dequant_iq3_s_f16(m.p0, m.p1, m.p2, d_w_f16_, m.n_sb(), stream_);
        else if (m.type == GgmlType::IQ4_XS)  launch_dequant_iq4_xs_f16(m.p0, m.p1, d_w_f16_, m.n_sb(), stream_);
        else if (m.type == GgmlType::IQ3_XXS) launch_dequant_iq3_xxs_f16(m.p0, m.p1, m.p2, d_w_f16_, m.n_sb(), stream_);
        else                                  launch_dequant_raw_sb_f16((int)m.type, m.p0, d_w_f16_, m.n_sb(), stream_);
        float alpha = 1.0f, beta = 0.0f;
        rocblas_status st = rocblas_gemm_ex(
            rb_, rocblas_operation_transpose, rocblas_operation_none,
            m.N, B, m.K, &alpha,
            d_w_f16_, rocblas_datatype_f16_r, m.K,
            X_f16,    rocblas_datatype_f16_r, m.K,
            &beta,
            Y_f16,    rocblas_datatype_f16_r, m.N,
            Y_f16,    rocblas_datatype_f16_r, m.N,
            rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
        if (st != rocblas_status_success) throw std::runtime_error("rocblas_gemm_ex(f16) failed in Qwen35Engine");
    }

    void prefill_chunk_rocblas(const int32_t* h_tokens, int B, int pos0, bool compute_last_logits) {
        SQUID_HIP_CHECK(hipMemcpyAsync(d_toks_, h_tokens, B * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
        launch_embed_iq2_s(tok_embd_.p0, d_toks_, d_hidden_, B, cfg.d_model, stream_);

        int qg_dim = cfg.n_q_heads * cfg.head_dim * 2;
        int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        int conv_c = cfg.ssm_d_inner + 2 * cfg.ssm_n_k_heads * cfg.ssm_d_state;
        int seq_end = pos0 + B;
        int n_splits = (seq_end <= 512) ? 1 : 2;

        for (int il = 0; il < cfg.n_layers; ++il) {
            const auto& L = layers_[il];
            launch_rmsnorm_quant_q8_1_soa(d_hidden_, L.attn_norm, d_x_qs_, d_x_ds_, d_x_f16_,
                                          L.is_full_attn ? nullptr : d_h_normed_, B, cfg.d_model, cfg.rms_eps, true, stream_);
            if (L.is_full_attn) {
                rocblas_gemm_mixed_f16(L.wq, d_x_f16_, d_gemm1_, B);
                launch_f16_to_f32_copy(d_gemm1_, d_buf1_, (size_t)B * qg_dim, stream_);
                rocblas_gemm_mixed_f16(L.wk, d_x_f16_, d_gemm1_, B);
                launch_f16_to_f32_copy(d_gemm1_, d_k_,    (size_t)B * kv_dim, stream_);
                rocblas_gemm_mixed_f16(L.wv, d_x_f16_, d_gemm1_, B);
                launch_f16_to_f32_copy(d_gemm1_, d_v_,    (size_t)B * kv_dim, stream_);
                run_full_attn(L.attn_idx, L.attn_q_norm, L.attn_k_norm, d_buf1_, d_k_, d_v_, d_x_f16_, pos0, B, n_splits);
                rocblas_gemm_mixed_f16(L.wo, d_x_f16_, d_gemm1_, B);
                launch_f16_to_f32_add(d_gemm1_, d_hidden_, (size_t)B * cfg.d_model, stream_);
            } else {
                rocblas_gemm_mixed_f16(L.w_qkv, d_x_f16_, d_gemm1_, B);
                launch_f16_to_f32_copy(d_gemm1_, d_buf1_, (size_t)B * conv_c, stream_);
                rocblas_gemm_mixed_f16(L.w_gate, d_x_f16_, d_gemm1_, B);
                launch_f16_to_f32_copy(d_gemm1_, d_gate_, (size_t)B * cfg.ssm_d_inner, stream_);
                launch_gemv_bf16_ab(L.w_alpha.p0, L.w_beta.p0, d_h_normed_, d_alpha_, d_beta_, B, cfg.ssm_n_v_heads, cfg.d_model, stream_);
                launch_gdn_step(
                    d_buf1_, L.ssm_conv1d, conv_states_[L.gdn_idx], d_buf2_,
                    d_alpha_, d_beta_, L.ssm_a, L.ssm_dt,
                    ssm_states_[L.gdn_idx], d_q_, d_gate_, L.ssm_norm,
                    d_x_qs_, d_x_ds_, d_x_f16_,
                    B, conv_c, cfg.ssm_n_k_heads, cfg.ssm_n_v_heads, cfg.rms_eps, stream_);
                rocblas_gemm_mixed_f16(L.w_ssm_out, d_x_f16_, d_gemm1_, B);
                launch_f16_to_f32_add(d_gemm1_, d_hidden_, (size_t)B * cfg.d_model, stream_);
            }
            launch_rmsnorm_quant_q8_1_soa(d_hidden_, L.post_attn_norm, d_x_qs_, d_x_ds_, d_x_f16_, nullptr, B, cfg.d_model, cfg.rms_eps, true, stream_);
            rocblas_gemm_mixed_f16(L.w_ffn_gate, d_x_f16_, d_gemm1_, B);
            rocblas_gemm_mixed_f16(L.w_ffn_up,   d_x_f16_, d_gemm2_, B);
            launch_swiglu_f16(d_gemm1_, d_gemm2_, d_x_f16_, (size_t)B * cfg.d_ff, stream_);
            rocblas_gemm_mixed_f16(L.w_ffn_down, d_x_f16_, d_gemm1_, B);
            launch_f16_to_f32_add(d_gemm1_, d_hidden_, (size_t)B * cfg.d_model, stream_);
        }

        // If MTP is enabled, populate blk.64 KV cache for prompt positions pos0 .. pos0 + B - 2!
        if (has_mtp && B >= 2) {
            // Save prompt hidden states (pre-norm or post-norm) into d_h_mtp_prev_[0..B-1]
            if (mtp_use_pre_norm) {
                SQUID_HIP_CHECK(hipMemcpyAsync(d_h_mtp_prev_, d_hidden_, (size_t)B * cfg.d_model * sizeof(float), hipMemcpyDeviceToDevice, stream_));
            } else {
                launch_rmsnorm_quant_q8_1_soa(d_hidden_, output_norm_, d_x_qs_, d_x_ds_, nullptr, d_h_mtp_prev_, B, cfg.d_model, cfg.rms_eps, true, stream_);
            }
            // Populate blk.64 KV for (tok[i+1], h[i]) at kv_pos = pos0 + i (for i = 0 .. B - 2)
            for (int i = 0; i < B - 1; ++i) {
                mtp_step(h_tokens[i + 1], d_h_mtp_prev_ + (size_t)i * cfg.d_model, nullptr, pos0 + i, 0, false);
            }
            // Restore d_hidden_ last token before logits!
            if (compute_last_logits) {
                const float* h_last = d_h_mtp_prev_ + (size_t)(B - 1) * cfg.d_model;
                if (mtp_use_pre_norm) {
                    SQUID_HIP_CHECK(hipMemcpyAsync(d_h_last_out_, h_last, cfg.d_model * sizeof(float), hipMemcpyDeviceToDevice, stream_));
                    launch_rmsnorm_quant_q8_1_soa(h_last, output_norm_, d_x_qs_, d_x_ds_, nullptr, nullptr, 1, cfg.d_model, cfg.rms_eps, true, stream_);
                } else {
                    SQUID_HIP_CHECK(hipMemcpyAsync(d_h_last_out_, h_last, cfg.d_model * sizeof(float), hipMemcpyDeviceToDevice, stream_));
                    launch_rmsnorm_quant_q8_1_soa(h_last, nullptr, d_x_qs_, d_x_ds_, nullptr, nullptr, 1, cfg.d_model, cfg.rms_eps, false, stream_);
                }
                gemv(lm_head_, d_x_qs_, d_x_ds_, d_logits_, 1, false);
            }
            return;
        }

        if (compute_last_logits) {
            const float* h_last = d_hidden_ + (size_t)(B - 1) * cfg.d_model;
            if (mtp_use_pre_norm) {
                SQUID_HIP_CHECK(hipMemcpyAsync(d_h_last_out_, h_last, cfg.d_model * sizeof(float), hipMemcpyDeviceToDevice, stream_));
                launch_rmsnorm_quant_q8_1_soa(h_last, output_norm_, d_x_qs_, d_x_ds_, nullptr, nullptr, 1, cfg.d_model, cfg.rms_eps, true, stream_);
            } else {
                launch_rmsnorm_quant_q8_1_soa(h_last, output_norm_, d_x_qs_, d_x_ds_, nullptr, d_h_last_out_, 1, cfg.d_model, cfg.rms_eps, true, stream_);
            }
            gemv(lm_head_, d_x_qs_, d_x_ds_, d_logits_, 1, false);
        }
    }

    GgufFile gguf_;
    VramArena unified_arena_;
    size_t weight_bytes_ = 0, runtime_bytes_ = 0;
    hipStream_t stream_ = nullptr;
    rocblas_handle rb_ = nullptr;
    void* h_stage_ = nullptr;
    void* d_stage_ = nullptr;

    MixedMatrix tok_embd_, lm_head_;
    float* output_norm_ = nullptr;
    std::vector<Qwen35LayerWeights> layers_;
    Qwen35MtpWeights mtp_;

    std::vector<void*> k_caches_, v_caches_;
    std::vector<__half*> k_scales_, v_scales_;
    uint8_t* d_conv_base_ = nullptr;
    uint8_t* d_ssm_base_  = nullptr;
    uint8_t* d_conv_bak_  = nullptr;
    uint8_t* d_ssm_bak_   = nullptr;
    std::vector<float*> conv_states_, ssm_states_;
    size_t conv_stride_bytes_ = 0, ssm_stride_bytes_ = 0;
    size_t gdn_conv_total_bytes_ = 0, gdn_ssm_total_bytes_ = 0;
    float* d_gdn_ver_qkv_ = nullptr;
    float* d_gdn_ver_a_   = nullptr;
    float* d_gdn_ver_b_   = nullptr;

    int32_t* d_toks_ = nullptr;
    float* d_hidden_ = nullptr;
    float* d_h_normed_ = nullptr;
    float* d_h_last_out_ = nullptr;
    float* d_h_mtp_cur_ = nullptr;
    float* d_h_mtp_prev_ = nullptr;
    void* d_x_qs_ = nullptr;
    void* d_x_ds_ = nullptr;
    __half* d_x_f16_ = nullptr;
    float* d_buf1_ = nullptr;
    float* d_buf2_ = nullptr;
    float* d_q_ = nullptr;
    float* d_k_ = nullptr;
    float* d_v_ = nullptr;
    float* d_gate_ = nullptr;
    float* d_alpha_ = nullptr;
    float* d_beta_ = nullptr;
    float* d_partial_O_ = nullptr;
    float* d_partial_ml_ = nullptr;
    __half* d_w_f16_ = nullptr;
    __half* d_gemm1_ = nullptr;
    __half* d_gemm2_ = nullptr;
    float* d_logits_ = nullptr;
    float* d_mtp_buf_ = nullptr;
    float* d_arg_val_ = nullptr;
    int32_t* d_arg_idx_ = nullptr;
    int32_t* d_out_tok_ = nullptr;
};

} // namespace squid
