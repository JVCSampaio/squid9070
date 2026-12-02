#pragma once
// SQUID9070 — Dedicated Native Windows C++20 + HIP gfx1201 Inference Engine for Qwen3.5/3.6-MoE (KAT-Coder 35B-A3B)
// Milestone G3:
//   - Single unified WDDM-optimal VramArena (1 hipMalloc -> 100% GDDR6 zero-spill + 60 MiB GDN state in 64 MiB L3!)
//   - Mega-Fused MoE (4 launches/layer: router+shexp_gate -> topk8 -> fused gate+up+SiLU+Q8_1 -> zero-loop 9-expert down+add)
//   - Static Full-Step HIP Graph Capture (1 hipGraphLaunch/token for all 40 layers + lm_head + argmax + pos++/tok!)
//   - Lossless O(1) Prompt Lookup speculative decoding (--lookup) with exact 60 MiB L3-resident GDN rollback
//   - rocBLAS FP16 prefill for dense projections + FP16/Q8_0/Q4_0 KV cache
#include "engine_qwen35.hpp"
#include <immintrin.h>

namespace squid {

extern "C" {
void launch_moe_dense_gemv(int kind, const void* W, const void* xq, const void* xds, float* Y, int B, int N, int K, bool add_res, hipStream_t st);
void launch_moe_fa_qkv_b1(
    int kind, const void* Wq, const void* Wk, const void* Wv,
    const void* xq, const void* xds, float* Yq, float* Yk, float* Yv,
    int N_q, int N_k, int N_v, int K, hipStream_t st);
void launch_moe_gdn_qkv_gate_ab_b1(
    int qkv_kind, int ab_kind,
    const void* W_qkv, const void* W_gate, const void* W_a, const void* W_b,
    const void* xq, const void* xds, const float* x_f32,
    float* Y_qkv, float* Y_gate, float* Y_a, float* Y_b,
    int N_qkv, int N_gate, int N_ab, int K, hipStream_t st);
void launch_moe_gdn_fused_b1(
    const float* qkv_in, const float* conv_w, float* conv_state, float* conv_out,
    const float* alpha_raw, const float* beta_raw, const float* ssm_a, const float* dt_bias,
    float* S_state, const float* z_gate, const float* ssm_norm,
    void* out_qs, void* out_ds,
    int C, int n_k_heads, int n_v_heads, float eps, hipStream_t st);
void launch_moe_ab_f32(const float* W_a, const float* W_b, const float* X, float* Y_a, float* Y_b, int B, int N, int K, hipStream_t st);
void launch_moe_ab_quant(int kind, const void* W_a, const void* W_b, const void* xq, const void* xds, float* Y_a, float* Y_b, int B, int N, int K, hipStream_t st);
void launch_moe_embed(int kind, const void* emb, const int32_t* toks, float* out, int B, int d_model, hipStream_t st);
void launch_moe_norm_router_and_ffn_b1(
    int exp_kind, int shexp_kind,
    const float* hidden, const float* norm_w,
    const void* W_router_f16, const float* W_shexp_gate,
    const void* W_ge, const void* W_ue, const void* W_de,
    const void* W_gs, const void* W_us, const void* W_ds,
    void* x_qs, void* x_ds,
    float* d_router_logits, int32_t* d_topk_ids, float* d_topk_w, float* d_shexp_gate,
    void* d_inter_qs, void* d_inter_ds, float* d_shexp_f32, float* Y_hidden,
    int d_model, int n_experts, int d_ff, float eps, hipStream_t st);
void launch_moe_router_and_ffn(
    int exp_kind, int shexp_kind,
    const void* W_router_f16, const float* W_shexp_gate,
    const void* W_ge, const void* W_ue, const void* W_de,
    const void* W_gs, const void* W_us, const void* W_ds,
    const float* X_norm, const void* x_qs, const void* x_ds,
    float* d_router_logits, int32_t* d_topk_ids, float* d_topk_w, float* d_shexp_gate,
    void* d_inter_qs, void* d_inter_ds, float* d_shexp_f32, float* Y_hidden,
    int B, int d_model, int n_experts, int d_ff, hipStream_t st);
void launch_moe_dequant_f16(int kind, const void* W, void* dst, size_t n_sb, hipStream_t st);
void launch_moe_attn_f16_dpos(
    const float* QG_full, const float* K_in, const float* V_in, const float* qw, const float* kw,
    float* Q_out, float* Gate_out, void* K_cache, void* V_cache,
    float* partial_O, float* partial_ml, void* out_qs, void* out_ds, void* out_f16,
    const int32_t* d_pos_ptr, int pos0_imm, int max_ctx, int B, int n_q_heads, int n_kv_heads,
    int n_splits, float eps, float theta, hipStream_t st);
void launch_moe_attn_quant_dpos(
    int kv_type,
    const float* QG_full, const float* K_in, const float* V_in, const float* qw, const float* kw,
    float* Q_out, float* Gate_out, void* K_cache, void* K_scale, void* V_cache, void* V_scale,
    float* partial_O, float* partial_ml, void* out_qs, void* out_ds, void* out_f16,
    const int32_t* d_pos_ptr, int pos0_imm, int max_ctx, int B, int n_q_heads, int n_kv_heads,
    int n_splits, float eps, float theta, hipStream_t st);
void launch_moe_advance_state(
    int32_t* d_pos, int32_t* d_tok_cur, const int32_t* d_out_tok,
    int32_t* d_seq_dev, int32_t* h_ring_dev, int copy_tok, hipStream_t st);
}

struct Qwen35MoeLayerWeights {
    bool is_full_attn = false;
    int attn_idx = -1;
    int gdn_idx  = -1;

    float* attn_norm = nullptr;
    float* post_attn_norm = nullptr;

    // Full-Attn (10 layers)
    float* attn_q_norm = nullptr;
    float* attn_k_norm = nullptr;
    MixedMatrix wq, wk, wv, wo;

    // GDN (30 layers)
    MixedMatrix w_qkv, w_gate, w_ssm_out;
    MixedMatrix w_alpha, w_beta; // F32 or Q3_K/Q4_K
    float* ssm_conv1d = nullptr;
    float* ssm_a = nullptr;
    float* ssm_dt = nullptr;
    float* ssm_norm = nullptr;

    // MoE FFN (all 40 layers)
    __half* ffn_gate_inp = nullptr;      // [256, 2048] FP16 (converted at load -> 2x router BW & -40 MiB VRAM!)
    float*  ffn_gate_inp_shexp = nullptr; // [2048] F32
    MixedMatrix w_gate_exps, w_up_exps, w_down_exps;
    MixedMatrix w_gate_shexp, w_up_shexp, w_down_shexp;
};

struct Qwen35MoeConfig {
    int n_layers = 40;
    int n_full_attn = 10;
    int n_gdn = 30;
    int full_attn_interval = 4;
    int d_model = 2048;
    int n_experts = 256;
    int n_experts_used = 8;
    int d_ff_exp = 512;
    int d_ff_shexp = 512;
    int n_q_heads = 16;
    int n_kv_heads = 2;
    int head_dim = 256;
    int n_rot = 64;
    int ssm_d_inner = 4096;
    int ssm_d_state = 128;
    int ssm_n_k_heads = 16;
    int ssm_n_v_heads = 32;
    int ssm_conv_k = 4;
    int vocab_size = 248320;
    int max_ctx = 4096;
    KvCacheType kv_type = KvCacheType::F16;
    float rms_eps = 1e-6f;
    float rope_theta = 10000000.0f;
};

class Qwen35MoeEngine {
public:
    Qwen35MoeConfig cfg;
    BpeTokenizer tokenizer;
    double load_time_s = 0.0;
    bool use_graph = true;
    bool host_embd = false;
    bool has_rollback = false;
    bool force_decode_prefill = false;

    Qwen35MoeEngine() : unified_arena_("q35moe_unified") {}
    ~Qwen35MoeEngine() {
        destroy_graph();
        if (h_sync_ring_) (void)hipHostFree((void*)h_sync_ring_);
        if (h_embd_pinned_) (void)hipHostFree(h_embd_pinned_);
        if (h_stage_) (void)hipHostFree(h_stage_);
        if (rb_) rocblas_destroy_handle(rb_);
        if (stream_) (void)hipStreamDestroy(stream_);
    }

    void destroy_graph() {
        if (graph_exec_) { (void)hipGraphExecDestroy(graph_exec_); graph_exec_ = nullptr; }
        if (graph_)      { (void)hipGraphDestroy(graph_);          graph_ = nullptr; }
    }

    void load(const std::string& gguf_path, int max_ctx = 4096, double vram_cap_gib = 14.2,
              KvCacheType kv_type = KvCacheType::F16, bool enable_spec_rollback = false) {
        auto t0 = std::chrono::steady_clock::now();
        SQUID_HIP_CHECK(hipSetDevice(0));
        SQUID_HIP_CHECK(hipStreamCreate(&stream_));
        if (rocblas_create_handle(&rb_) != rocblas_status_success) throw std::runtime_error("rocblas_create_handle failed");
        rocblas_set_stream(rb_, stream_);

        gguf_.open(gguf_path);
        std::string arch = gguf_.get_str("general.architecture");
        if (arch != "qwen35moe") throw std::runtime_error("Qwen35MoeEngine: expected arch=qwen35moe, got " + arch);
        tokenizer.load(gguf_);

        cfg.n_layers           = (int)gguf_.get_int("qwen35moe.block_count", 40);
        cfg.full_attn_interval = (int)gguf_.get_int("qwen35moe.full_attention_interval", 4);
        cfg.d_model            = (int)gguf_.get_int("qwen35moe.embedding_length", 2048);
        cfg.n_experts          = (int)gguf_.get_int("qwen35moe.expert_count", 256);
        cfg.n_experts_used     = (int)gguf_.get_int("qwen35moe.expert_used_count", 8);
        cfg.d_ff_exp           = (int)gguf_.get_int("qwen35moe.expert_feed_forward_length", 512);
        cfg.d_ff_shexp         = (int)gguf_.get_int("qwen35moe.expert_shared_feed_forward_length", 512);
        cfg.n_q_heads          = (int)gguf_.get_int("qwen35moe.attention.head_count", 16);
        cfg.n_kv_heads         = (int)gguf_.get_int("qwen35moe.attention.head_count_kv", 2);
        cfg.head_dim           = (int)gguf_.get_int("qwen35moe.attention.key_length", 256);
        cfg.n_rot              = (int)gguf_.get_int("qwen35moe.rope.dimension_count", 64);
        cfg.ssm_d_inner        = (int)gguf_.get_int("qwen35moe.ssm.inner_size", 4096);
        cfg.ssm_d_state        = (int)gguf_.get_int("qwen35moe.ssm.state_size", 128);
        cfg.ssm_n_k_heads      = (int)gguf_.get_int("qwen35moe.ssm.group_count", 16);
        cfg.ssm_n_v_heads      = (int)gguf_.get_int("qwen35moe.ssm.time_step_rank", 32);
        cfg.ssm_conv_k         = (int)gguf_.get_int("qwen35moe.ssm.conv_kernel", 4);
        cfg.rms_eps            = (float)gguf_.get_float("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6);
        cfg.rope_theta         = (float)gguf_.get_float("qwen35moe.rope.freq_base", 10000000.0);
        cfg.vocab_size         = tokenizer.vocab_size;
        cfg.max_ctx            = max_ctx;
        cfg.kv_type            = kv_type;
        has_rollback           = enable_spec_rollback;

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
        constexpr int MAX_PREFILL_CHUNK = 64;
        constexpr int GRAPH_SPLITS = 16;

        k_caches_.resize(cfg.n_full_attn);
        v_caches_.resize(cfg.n_full_attn);
        k_scales_.resize(cfg.n_full_attn, nullptr);
        v_scales_.resize(cfg.n_full_attn, nullptr);
        conv_states_.resize(cfg.n_gdn);
        ssm_states_.resize(cfg.n_gdn);

        int kv_dim = cfg.n_kv_heads * cfg.head_dim;       // 512
        int q_dim  = cfg.n_q_heads * cfg.head_dim;        // 4096
        int qg_dim = q_dim * 2;                           // 8192
        int conv_c = cfg.ssm_d_inner + 2 * cfg.ssm_n_k_heads * cfg.ssm_d_state; // 8192

        auto layout_all = [&]() {
            VramArena& ar = unified_arena_;
            size_t rt_start = ar.used_bytes();

            // KV Cache (10 layers, 2 KV heads × 256 dim -> 20 MiB/1K FP16, 10.6 MiB/1K Q8_0, 5.6 MiB/1K Q4_0!)
            size_t kv_bytes = (cfg.kv_type == KvCacheType::F16)  ? ((size_t)cfg.max_ctx * kv_dim * 2) :
                              (cfg.kv_type == KvCacheType::Q8_0) ? ((size_t)cfg.max_ctx * kv_dim) :
                                                                   ((size_t)cfg.max_ctx * (kv_dim / 2));
            size_t sc_bytes = (cfg.kv_type == KvCacheType::F16) ? 0 : ((size_t)cfg.max_ctx * cfg.n_kv_heads * 8 * sizeof(__half));
            for (int i = 0; i < cfg.n_full_attn; ++i) {
                k_caches_[i] = ar.alloc(kv_bytes, 256);
                v_caches_[i] = ar.alloc(kv_bytes, 256);
                if (sc_bytes > 0) {
                    k_scales_[i] = ar.alloc<__half>(sc_bytes, 256);
                    v_scales_[i] = ar.alloc<__half>(sc_bytes, 256);
                }
            }

            // GDN State (30 layers × 32 × 128 × 128 × 4B = 60.0 MiB -> fits 100% in 64 MiB L3 Infinity Cache!)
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
                d_conv_bak_    = ar.alloc<uint8_t>(gdn_conv_total_bytes_, 256);
                d_ssm_bak_     = ar.alloc<uint8_t>(gdn_ssm_total_bytes_,  256);
                d_gdn_ver_qkv_ = ar.alloc<float>((size_t)cfg.n_gdn * 8 * conv_c * sizeof(float), 256);
                d_gdn_ver_a_   = ar.alloc<float>((size_t)cfg.n_gdn * 8 * cfg.ssm_n_v_heads * sizeof(float), 256);
                d_gdn_ver_b_   = ar.alloc<float>((size_t)cfg.n_gdn * 8 * cfg.ssm_n_v_heads * sizeof(float), 256);
            }

            // Runtime scratch (all inside the SINGLE unified_arena_!)
            int max_k = std::max(cfg.ssm_d_inner, q_dim); // 4096
            int max_proj_n = std::max(qg_dim, conv_c);    // 8192
            d_toks_          = ar.alloc<int32_t>(MAX_PREFILL_CHUNK * sizeof(int32_t), 256);
            d_pos_dev_       = ar.alloc<int32_t>(16 * sizeof(int32_t), 256);
            d_seq_dev_       = ar.alloc<int32_t>(16 * sizeof(int32_t), 256);
            d_hidden_        = ar.alloc<float>((size_t)MAX_PREFILL_CHUNK * cfg.d_model * sizeof(float), 256);
            d_h_normed_      = ar.alloc<float>((size_t)MAX_PREFILL_CHUNK * cfg.d_model * sizeof(float), 256);
            d_x_qs_          = ar.alloc((size_t)MAX_PREFILL_CHUNK * (max_k / 32) * 32, 256);
            d_x_ds_          = ar.alloc((size_t)MAX_PREFILL_CHUNK * (max_k / 32) * sizeof(float2), 256);
            d_x_f16_         = ar.alloc<__half>((size_t)MAX_PREFILL_CHUNK * max_k * sizeof(__half), 256);
            d_buf1_          = ar.alloc<float>((size_t)MAX_PREFILL_CHUNK * max_proj_n * sizeof(float), 256);
            d_buf2_          = ar.alloc<float>((size_t)MAX_PREFILL_CHUNK * max_proj_n * sizeof(float), 256);
            d_q_             = ar.alloc<float>((size_t)MAX_PREFILL_CHUNK * q_dim * sizeof(float), 256);
            d_k_             = ar.alloc<float>((size_t)MAX_PREFILL_CHUNK * kv_dim * sizeof(float), 256);
            d_v_             = ar.alloc<float>((size_t)MAX_PREFILL_CHUNK * kv_dim * sizeof(float), 256);
            d_gate_          = ar.alloc<float>((size_t)MAX_PREFILL_CHUNK * q_dim * sizeof(float), 256);
            d_alpha_         = ar.alloc<float>((size_t)MAX_PREFILL_CHUNK * cfg.ssm_n_v_heads * sizeof(float), 256);
            d_beta_          = ar.alloc<float>((size_t)MAX_PREFILL_CHUNK * cfg.ssm_n_v_heads * sizeof(float), 256);
            size_t max_part_slots = (size_t)std::max(8 * GRAPH_SPLITS, MAX_PREFILL_CHUNK * 2);
            d_partial_O_     = ar.alloc<float>(max_part_slots * cfg.n_q_heads * cfg.head_dim * sizeof(float), 256);
            d_partial_ml_    = ar.alloc<float>(max_part_slots * cfg.n_q_heads * 2 * sizeof(float), 256);

            // MoE routing & intermediate buffers (9 slots: 8 routed + 1 shared)
            d_router_logits_ = ar.alloc<float>((size_t)MAX_PREFILL_CHUNK * cfg.n_experts * sizeof(float), 256);
            d_topk_ids_      = ar.alloc<int32_t>((size_t)MAX_PREFILL_CHUNK * 8 * sizeof(int32_t), 256);
            d_topk_w_        = ar.alloc<float>((size_t)MAX_PREFILL_CHUNK * 8 * sizeof(float), 256);
            d_shexp_gate_    = ar.alloc<float>((size_t)MAX_PREFILL_CHUNK * sizeof(float), 256);
            d_moe_inter_qs_  = ar.alloc((size_t)MAX_PREFILL_CHUNK * 9 * (cfg.d_ff_exp / 32) * 32, 256);
            d_moe_inter_ds_  = ar.alloc((size_t)MAX_PREFILL_CHUNK * 9 * (cfg.d_ff_exp / 32) * sizeof(float2), 256);
            d_shexp_f32_     = ar.alloc<float>((size_t)MAX_PREFILL_CHUNK * cfg.d_ff_shexp * sizeof(float), 256);

            // Prefill FP16 staging (max dense matrix is 8192 x 2048 = 32 MiB!)
            d_w_f16_         = ar.alloc<__half>((size_t)max_proj_n * cfg.d_model * sizeof(__half), 256);
            d_gemm1_         = ar.alloc<__half>((size_t)MAX_PREFILL_CHUNK * max_proj_n * sizeof(__half), 256);

            d_logits_        = ar.alloc<float>((size_t)8 * cfg.vocab_size * sizeof(float), 256);
            d_arg_val_       = ar.alloc<float>(512 * sizeof(float), 256);
            d_arg_idx_       = ar.alloc<int32_t>(512 * sizeof(int32_t), 256);
            d_out_tok_       = ar.alloc<int32_t>(16 * sizeof(int32_t), 256);
            runtime_bytes_   = ar.used_bytes() - rt_start;

            auto alloc_mat = [&](const std::string& name, MixedMatrix& m) {
                const auto& t = gguf_.require_tensor(name);
                m.type = t.type;
                m.K = (int)t.dims[0];
                m.N = (int)t.dims[1];
                m.p0 = ar.alloc(t.n_bytes, 256);
            };
            auto alloc_f32 = [&](const std::string& name, float*& ptr) {
                const auto& t = gguf_.require_tensor(name);
                ptr = ar.alloc<float>(t.n_bytes, 256);
            };

            size_t w_start = ar.used_bytes();
            if (!host_embd) {
                alloc_mat("token_embd.weight", tok_embd_);
            } else {
                const auto& te = gguf_.require_tensor("token_embd.weight");
                tok_embd_.type = te.type; tok_embd_.K = (int)te.dims[0]; tok_embd_.N = (int)te.dims[1];
                tok_embd_.p0 = nullptr;
            }
            alloc_f32("output_norm.weight", output_norm_);
            alloc_mat("output.weight", lm_head_);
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
                {
                    const auto& t = gguf_.require_tensor(p + "ffn_gate_inp.weight");
                    L.ffn_gate_inp = ar.alloc<__half>((size_t)t.n_elements * sizeof(__half), 256);
                }
                alloc_f32(p + "ffn_gate_inp_shexp.weight", L.ffn_gate_inp_shexp);
                alloc_mat(p + "ffn_gate_exps.weight", L.w_gate_exps);
                alloc_mat(p + "ffn_up_exps.weight",   L.w_up_exps);
                alloc_mat(p + "ffn_down_exps.weight", L.w_down_exps);
                alloc_mat(p + "ffn_gate_shexp.weight", L.w_gate_shexp);
                alloc_mat(p + "ffn_up_shexp.weight",   L.w_up_shexp);
                alloc_mat(p + "ffn_down_shexp.weight", L.w_down_shexp);
            }
            weight_bytes_ = ar.used_bytes() - w_start;
        };

        unified_arena_.reset_measure();
        layout_all();
        unified_arena_.commit(cap_bytes);
        layout_all();
        unified_arena_.assert_exact_fill();

        // Allocate 4 KiB pinned mapped completion ring for zero-bubble GPU-pipelined streaming!
        SQUID_HIP_CHECK(hipHostMalloc((void**)&h_sync_ring_, 4096, hipHostMallocMapped));
        memset((void*)h_sync_ring_, 0, 4096);
        SQUID_HIP_CHECK(hipHostGetDevicePointer((void**)&d_sync_ring_, (void*)h_sync_ring_, 0));

        if (host_embd) {
            const auto& te = gguf_.require_tensor("token_embd.weight");
            SQUID_HIP_CHECK(hipHostMalloc(&h_embd_pinned_, te.n_bytes, hipHostMallocMapped));
            memcpy(h_embd_pinned_, te.data, te.n_bytes);
            SQUID_HIP_CHECK(hipHostGetDevicePointer(&tok_embd_.p0, h_embd_pinned_, 0));
        }

        // Upload weights via pinned host staging buffer (ZERO secondary GPU hipMalloc!)
        constexpr size_t STAGE_BYTES = 128 * 1024 * 1024;
        SQUID_HIP_CHECK(hipHostMalloc(&h_stage_, STAGE_BYTES));

        auto upload_raw = [&](const std::string& name, void* dst) {
            const auto& t = gguf_.require_tensor(name);
            size_t off = 0;
            while (off < t.n_bytes) {
                size_t ch = std::min(STAGE_BYTES, (size_t)t.n_bytes - off);
                memcpy(h_stage_, t.data + off, ch);
                SQUID_HIP_CHECK(hipMemcpyAsync((uint8_t*)dst + off, h_stage_, ch, hipMemcpyHostToDevice, stream_));
                SQUID_HIP_CHECK(hipStreamSynchronize(stream_));
                off += ch;
            }
        };

        if (!host_embd) upload_raw("token_embd.weight", tok_embd_.p0);
        upload_raw("output_norm.weight", output_norm_);
        upload_raw("output.weight", lm_head_.p0);
        for (int il = 0; il < cfg.n_layers; ++il) {
            std::string p = "blk." + std::to_string(il) + ".";
            const auto& L = layers_[il];
            upload_raw(p + "attn_norm.weight", L.attn_norm);
            upload_raw(p + "post_attention_norm.weight", L.post_attn_norm);
            if (L.is_full_attn) {
                upload_raw(p + "attn_q_norm.weight", L.attn_q_norm);
                upload_raw(p + "attn_k_norm.weight", L.attn_k_norm);
                upload_raw(p + "attn_q.weight", L.wq.p0);
                upload_raw(p + "attn_k.weight", L.wk.p0);
                upload_raw(p + "attn_v.weight", L.wv.p0);
                upload_raw(p + "attn_output.weight", L.wo.p0);
            } else {
                upload_raw(p + "attn_qkv.weight", L.w_qkv.p0);
                upload_raw(p + "attn_gate.weight", L.w_gate.p0);
                upload_raw(p + "ssm_out.weight", L.w_ssm_out.p0);
                upload_raw(p + "ssm_alpha.weight", L.w_alpha.p0);
                upload_raw(p + "ssm_beta.weight", L.w_beta.p0);
                upload_raw(p + "ssm_conv1d.weight", L.ssm_conv1d);
                upload_raw(p + "ssm_a", L.ssm_a);
                upload_raw(p + "ssm_dt.bias", L.ssm_dt);
                upload_raw(p + "ssm_norm.weight", L.ssm_norm);
            }
            {
                const auto& t = gguf_.require_tensor(p + "ffn_gate_inp.weight");
                const float* src_f = reinterpret_cast<const float*>(t.data);
                __half* dst_h = reinterpret_cast<__half*>(h_stage_);
                for (size_t i = 0; i < (size_t)t.n_elements; ++i) dst_h[i] = __float2half(src_f[i]);
                SQUID_HIP_CHECK(hipMemcpyAsync(L.ffn_gate_inp, h_stage_, (size_t)t.n_elements * sizeof(__half), hipMemcpyHostToDevice, stream_));
                SQUID_HIP_CHECK(hipStreamSynchronize(stream_));
            }
            upload_raw(p + "ffn_gate_inp_shexp.weight", L.ffn_gate_inp_shexp);
            upload_raw(p + "ffn_gate_exps.weight", L.w_gate_exps.p0);
            upload_raw(p + "ffn_up_exps.weight",   L.w_up_exps.p0);
            upload_raw(p + "ffn_down_exps.weight", L.w_down_exps.p0);
            upload_raw(p + "ffn_gate_shexp.weight", L.w_gate_shexp.p0);
            upload_raw(p + "ffn_up_shexp.weight",   L.w_up_shexp.p0);
            upload_raw(p + "ffn_down_shexp.weight", L.w_down_shexp.p0);
        }
        SQUID_HIP_CHECK(hipStreamSynchronize(stream_));
        SQUID_HIP_CHECK(hipHostFree(h_stage_)); h_stage_ = nullptr;

        load_time_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    void reset_state() {
        SQUID_HIP_CHECK(hipMemsetAsync(d_conv_base_, 0, gdn_conv_total_bytes_, stream_));
        SQUID_HIP_CHECK(hipMemsetAsync(d_ssm_base_,  0, gdn_ssm_total_bytes_,  stream_));
        gpu_pos_ = -1;
        gpu_tok_ = -1;
        graph_argmax_ready_ = false;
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
            const float* qkv = d_gdn_ver_qkv_ + (size_t)gi * 8 * conv_c;
            const float* a   = d_gdn_ver_a_   + (size_t)gi * 8 * cfg.ssm_n_v_heads;
            const float* b   = d_gdn_ver_b_   + (size_t)gi * 8 * cfg.ssm_n_v_heads;
            launch_gdn_replay_only(
                qkv, L.ssm_conv1d, conv_states_[gi], d_buf2_,
                a, b, L.ssm_a, L.ssm_dt, ssm_states_[gi], d_q_,
                n_accepted_steps, conv_c, cfg.ssm_n_k_heads, cfg.ssm_n_v_heads, cfg.rms_eps, stream_);
        }
    }

    // Record the entire B=1 forward pass + lm_head + argmax + state advance into ONE static hipGraphExec_t!
    void ensure_graph_captured() {
        if (graph_exec_) return;
        SQUID_HIP_CHECK(hipStreamSynchronize(stream_));
        SQUID_HIP_CHECK(hipStreamBeginCapture(stream_, hipStreamCaptureModeGlobal));
        emit_b1_body(true);
        SQUID_HIP_CHECK(hipStreamEndCapture(stream_, &graph_));
        SQUID_HIP_CHECK(hipGraphInstantiate(&graph_exec_, graph_, nullptr, nullptr, 0));
    }

    void forward_decode(const int32_t* h_tokens, int B, int pos0, bool compute_logits = true,
                        bool last_only = false, bool record_gdn_verify = false) {
        if (use_graph && B == 1 && compute_logits && !record_gdn_verify) {
            ensure_graph_captured();
            if (pos0 != gpu_pos_) {
                SQUID_HIP_CHECK(hipMemcpyAsync(d_pos_dev_, &pos0, sizeof(int32_t), hipMemcpyHostToDevice, stream_));
                gpu_pos_ = pos0;
            }
            if (h_tokens[0] != gpu_tok_) {
                SQUID_HIP_CHECK(hipMemcpyAsync(d_toks_, h_tokens, sizeof(int32_t), hipMemcpyHostToDevice, stream_));
                gpu_tok_ = h_tokens[0];
            }
            SQUID_HIP_CHECK(hipGraphLaunch(graph_exec_, stream_));
            gpu_pos_ += 1;
            gpu_tok_ = -1; // updated on GPU to d_out_tok_[0]; will sync in argmax_token()!
            graph_argmax_ready_ = true;
            return;
        }

        graph_argmax_ready_ = false;
        gpu_pos_ = -1;
        gpu_tok_ = -1;
        SQUID_HIP_CHECK(hipMemcpyAsync(d_toks_, h_tokens, B * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
        launch_moe_embed((int)tok_embd_.type, tok_embd_.p0, d_toks_, d_hidden_, B, cfg.d_model, stream_);

        int conv_c = cfg.ssm_d_inner + 2 * cfg.ssm_n_k_heads * cfg.ssm_d_state;
        int seq_len = pos0 + B;
        int n_splits = (seq_len <= 32) ? 1 : ((seq_len <= 128) ? 8 : 16);

        for (int il = 0; il < cfg.n_layers; ++il) {
            const auto& L = layers_[il];
            bool need_f32_attn = (!L.is_full_attn && L.w_alpha.type == GgmlType::F32);
            launch_rmsnorm_quant_q8_1_soa(d_hidden_, L.attn_norm, d_x_qs_, d_x_ds_, nullptr,
                                          need_f32_attn ? d_h_normed_ : nullptr, B, cfg.d_model, cfg.rms_eps, true, stream_);
            if (L.is_full_attn) {
                if (B == 1 && L.wq.type == L.wk.type && L.wq.type == L.wv.type) {
                    launch_moe_fa_qkv_b1((int)L.wq.type, L.wq.p0, L.wk.p0, L.wv.p0, d_x_qs_, d_x_ds_, d_buf1_, d_k_, d_v_, L.wq.N, L.wk.N, L.wv.N, cfg.d_model, stream_);
                } else {
                    dense_gemv(L.wq, d_x_qs_, d_x_ds_, d_buf1_, B, false);
                    dense_gemv(L.wk, d_x_qs_, d_x_ds_, d_k_,    B, false);
                    dense_gemv(L.wv, d_x_qs_, d_x_ds_, d_v_,    B, false);
                }
                run_full_attn(L.attn_idx, L.attn_q_norm, L.attn_k_norm, d_buf1_, d_k_, d_v_, nullptr, nullptr, pos0, B, n_splits);
                dense_gemv(L.wo, d_x_qs_, d_x_ds_, d_hidden_, B, true);
            } else {
                if (B == 1 && !record_gdn_verify && L.w_qkv.type == L.w_gate.type && L.w_alpha.type == L.w_beta.type) {
                    launch_moe_gdn_qkv_gate_ab_b1((int)L.w_qkv.type, (int)L.w_alpha.type,
                        L.w_qkv.p0, L.w_gate.p0, L.w_alpha.p0, L.w_beta.p0,
                        d_x_qs_, d_x_ds_, d_h_normed_, d_buf1_, d_gate_, d_alpha_, d_beta_,
                        L.w_qkv.N, L.w_gate.N, cfg.ssm_n_v_heads, cfg.d_model, stream_);
                    launch_moe_gdn_fused_b1(
                        d_buf1_, L.ssm_conv1d, conv_states_[L.gdn_idx], d_buf2_,
                        d_alpha_, d_beta_, L.ssm_a, L.ssm_dt,
                        ssm_states_[L.gdn_idx], d_gate_, L.ssm_norm,
                        d_x_qs_, d_x_ds_, conv_c, cfg.ssm_n_k_heads, cfg.ssm_n_v_heads, cfg.rms_eps, stream_);
                } else {
                    dense_gemv(L.w_qkv,  d_x_qs_, d_x_ds_, d_buf1_, B, false);
                    dense_gemv(L.w_gate, d_x_qs_, d_x_ds_, d_gate_, B, false);
                    run_ab_proj(L, B);
                    if (record_gdn_verify && has_rollback && B <= 8) {
                        int gi = L.gdn_idx;
                        SQUID_HIP_CHECK(hipMemcpyAsync(d_gdn_ver_qkv_ + (size_t)gi * 8 * conv_c, d_buf1_, (size_t)B * conv_c * sizeof(float), hipMemcpyDeviceToDevice, stream_));
                        SQUID_HIP_CHECK(hipMemcpyAsync(d_gdn_ver_a_   + (size_t)gi * 8 * cfg.ssm_n_v_heads, d_alpha_, (size_t)B * cfg.ssm_n_v_heads * sizeof(float), hipMemcpyDeviceToDevice, stream_));
                        SQUID_HIP_CHECK(hipMemcpyAsync(d_gdn_ver_b_   + (size_t)gi * 8 * cfg.ssm_n_v_heads, d_beta_,  (size_t)B * cfg.ssm_n_v_heads * sizeof(float), hipMemcpyDeviceToDevice, stream_));
                    }
                    launch_gdn_step(
                        d_buf1_, L.ssm_conv1d, conv_states_[L.gdn_idx], d_buf2_,
                        d_alpha_, d_beta_, L.ssm_a, L.ssm_dt,
                        ssm_states_[L.gdn_idx], d_q_, d_gate_, L.ssm_norm,
                        d_x_qs_, d_x_ds_, nullptr,
                        B, conv_c, cfg.ssm_n_k_heads, cfg.ssm_n_v_heads, cfg.rms_eps, stream_);
                }
                dense_gemv(L.w_ssm_out, d_x_qs_, d_x_ds_, d_hidden_, B, true);
            }
            // MoE FFN: B=1 uses MEGA-FUSED post_attn_norm + FP16 router + shexp_gate + Q8_1
            if (B == 1) {
                launch_moe_norm_router_and_ffn_b1(
                    (int)L.w_gate_exps.type, (int)L.w_gate_shexp.type,
                    d_hidden_, L.post_attn_norm,
                    L.ffn_gate_inp, L.ffn_gate_inp_shexp,
                    L.w_gate_exps.p0, L.w_up_exps.p0, L.w_down_exps.p0,
                    L.w_gate_shexp.p0, L.w_up_shexp.p0, L.w_down_shexp.p0,
                    d_x_qs_, d_x_ds_,
                    d_router_logits_, d_topk_ids_, d_topk_w_, d_shexp_gate_,
                    d_moe_inter_qs_, d_moe_inter_ds_, d_shexp_f32_, d_hidden_,
                    cfg.d_model, cfg.n_experts, cfg.d_ff_exp, cfg.rms_eps, stream_);
            } else {
                launch_rmsnorm_quant_q8_1_soa(d_hidden_, L.post_attn_norm, d_x_qs_, d_x_ds_, nullptr, d_h_normed_, B, cfg.d_model, cfg.rms_eps, true, stream_);
                launch_moe_router_and_ffn(
                    (int)L.w_gate_exps.type, (int)L.w_gate_shexp.type,
                    L.ffn_gate_inp, L.ffn_gate_inp_shexp,
                    L.w_gate_exps.p0, L.w_up_exps.p0, L.w_down_exps.p0,
                    L.w_gate_shexp.p0, L.w_up_shexp.p0, L.w_down_shexp.p0,
                    d_h_normed_, d_x_qs_, d_x_ds_,
                    d_router_logits_, d_topk_ids_, d_topk_w_, d_shexp_gate_,
                    d_moe_inter_qs_, d_moe_inter_ds_, d_shexp_f32_, d_hidden_,
                    B, cfg.d_model, cfg.n_experts, cfg.d_ff_exp, stream_);
            }
        }

        if (compute_logits) {
            int out_B = (last_only && B > 1) ? 1 : B;
            const float* h_src = (last_only && B > 1) ? (d_hidden_ + (size_t)(B - 1) * cfg.d_model) : d_hidden_;
            launch_rmsnorm_quant_q8_1_soa(h_src, output_norm_, d_x_qs_, d_x_ds_, nullptr, nullptr, out_B, cfg.d_model, cfg.rms_eps, true, stream_);
            dense_gemv(lm_head_, d_x_qs_, d_x_ds_, d_logits_, out_B, false);
        }
    }

    // Lossless O(1) Prompt Lookup Speculative Decoding Loop with Exact 60 MiB L3-Resident GDN Rollback!
    template <typename EmitFn>
    MtpStats generate_speculative_lookup(
        const std::vector<int32_t>& prompt_ids, int max_tokens, int draft_k,
        float temp, float top_p, uint32_t seed, EmitFn&& on_token
    ) {
        MtpStats st{};
        draft_k = std::max(1, std::min(7, draft_k));
        std::vector<int32_t> history = prompt_ids;
        std::mt19937 rng(seed);

        prefill(prompt_ids, 0);
        int32_t cur_tok = sample_token(temp, top_p, rng, 0);
        int pos = (int)prompt_ids.size();
        auto t_gen0 = std::chrono::steady_clock::now();

        auto find_lookup = [&](int k_need, std::vector<int32_t>& out_drafts) -> bool {
            if (history.size() < 8) return false;
            int n = (int)history.size();
            for (int ng = 5; ng >= 2; --ng) {
                for (int i = n - ng - 1; i >= 0; --i) {
                    bool ok = true;
                    for (int j = 0; j < ng; ++j) {
                        if (history[i + j] != history[n - ng + j]) { ok = false; break; }
                    }
                    if (ok && i + ng + 1 <= n) {
                        int avail = std::min(k_need, n - (i + ng));
                        out_drafts.clear();
                        for (int j = 0; j < avail; ++j) out_drafts.push_back(history[i + ng + j]);
                        return true;
                    }
                }
            }
            return false;
        };

        if (!tokenizer.is_stop_token(cur_tok) && st.tokens_generated < max_tokens) {
            on_token(cur_tok);
            history.push_back(cur_tok);
            ++st.tokens_generated;
        } else {
            return st;
        }

        std::vector<int32_t> drafts;
        drafts.reserve(8);
        int32_t batch_toks[8];

        while (st.tokens_generated < max_tokens && pos + draft_k + 1 < cfg.max_ctx) {
            int rem = max_tokens - st.tokens_generated;
            int K = std::min(draft_k, std::max(1, rem - 1));
            drafts.clear();
            bool from_lookup = has_rollback && find_lookup(K, drafts);
            if (from_lookup) K = (int)drafts.size();

            if (!from_lookup) {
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

            batch_toks[0] = cur_tok;
            for (int j = 0; j < K; ++j) batch_toks[j + 1] = drafts[j];
            st.drafts_proposed += K;
            st.lookup_drafts   += K;

            auto tv0 = std::chrono::steady_clock::now();
            snapshot_gdn_state();
            forward_decode(batch_toks, K + 1, pos, true, false, true);
            ++st.target_passes;

            int accepted = 0;
            int32_t next_tok = 0;
            for (int j = 0; j < K; ++j) {
                int32_t tgt = (temp <= 0.0f) ? argmax_token(j) : sample_token(temp, top_p, rng, j);
                if (tgt == drafts[j]) ++accepted;
                else { next_tok = tgt; break; }
            }
            if (accepted == K) next_tok = (temp <= 0.0f) ? argmax_token(K) : sample_token(temp, top_p, rng, K);
            auto tv1 = std::chrono::steady_clock::now();
            st.verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();

            st.drafts_accepted += accepted;
            st.lookup_accepted += accepted;

            if (accepted < K) {
                auto tr0 = std::chrono::steady_clock::now();
                rollback_gdn_state(accepted + 1);
                SQUID_HIP_CHECK(hipStreamSynchronize(stream_));
                auto tr1 = std::chrono::steady_clock::now();
                st.rollback_ms += std::chrono::duration<double, std::milli>(tr1 - tr0).count();
                ++st.rollbacks;
            }
            pos += accepted + 1;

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

    // Zero-Bubble GPU-Pipelined B=1 Greedy Streaming Decode (100% real-time token-by-token ITL, ZERO WDDM sync sleep!)
    // Keeps 2 hipGraphLaunch steps queued on GPU while CPU spin-polls pinned GPU-written sequence counter h_sync_ring_[0]!
    template <typename OnTokenFn>
    int decode_greedy_pipelined(int32_t first_tok, int pos0, int n_steps, std::vector<double>* itls_ms, OnTokenFn&& on_token) {
        ensure_graph_captured();
        int32_t zero = 0;
        h_sync_ring_[0] = 0;
        SQUID_HIP_CHECK(hipMemcpyAsync(d_pos_dev_, &pos0, sizeof(int32_t), hipMemcpyHostToDevice, stream_));
        SQUID_HIP_CHECK(hipMemcpyAsync(d_toks_, &first_tok, sizeof(int32_t), hipMemcpyHostToDevice, stream_));
        SQUID_HIP_CHECK(hipMemcpyAsync(d_seq_dev_, &zero, sizeof(int32_t), hipMemcpyHostToDevice, stream_));

        int queued = 0;
        int init_q = std::min(n_steps, 2);
        auto t_prev = std::chrono::steady_clock::now();
        for (int q = 0; q < init_q; ++q) {
            SQUID_HIP_CHECK(hipGraphLaunch(graph_exec_, stream_));
            ++queued;
        }
        (void)hipStreamQuery(stream_); // Kick WDDM PAL command buffer to GPU immediately!
        int produced = 0;
        for (int i = 1; i <= n_steps; ++i) {
            uint32_t spins = 0;
            while (h_sync_ring_[0] < i) {
                _mm_pause();
                if ((++spins & 1023u) == 0u) (void)hipStreamQuery(stream_);
            }
            int32_t tok = h_sync_ring_[1 + (i & 255)];
            auto now = std::chrono::steady_clock::now();
            if (itls_ms) itls_ms->push_back(std::chrono::duration<double, std::milli>(now - t_prev).count());
            t_prev = now;
            ++produced;
            bool keep_going = on_token(tok);
            if (!keep_going) break;
            if (queued < n_steps) {
                SQUID_HIP_CHECK(hipGraphLaunch(graph_exec_, stream_));
                (void)hipStreamQuery(stream_);
                ++queued;
            }
        }
        SQUID_HIP_CHECK(hipStreamSynchronize(stream_));
        gpu_pos_ = -1;
        gpu_tok_ = -1;
        graph_argmax_ready_ = false;
        return produced;
    }

    void prefill(const std::vector<int32_t>& tokens, int pos_start = 0) {
        if (pos_start == 0) reset_state();
        int total = (int)tokens.size();
        int done = 0;
        constexpr int CHUNK = 64;
        if (force_decode_prefill) {
            bool saved_g = use_graph;
            use_graph = false;
            for (int i = 0; i < total; ++i) {
                forward_decode(&tokens[i], 1, pos_start + i, (i + 1 == total), true, false);
            }
            use_graph = saved_g;
            return;
        }
        while (done < total) {
            int B = std::min(CHUNK, total - done);
            bool is_last = (done + B == total);
            if (B <= 4) {
                bool saved_g = use_graph;
                use_graph = false;
                forward_decode(tokens.data() + done, B, pos_start + done, is_last, true, false);
                use_graph = saved_g;
            } else {
                prefill_chunk_rocblas(tokens.data() + done, B, pos_start + done, is_last);
            }
            done += B;
        }
    }

    // Zero-distortion per-op timing: times each operator category over ALL layers in a tight loop with only 2 HIP events!
    void profile_decode_step(int pos, int iters = 8) {
        std::vector<int32_t> seed(std::max(1, pos), 100);
        prefill(seed, 0);
        int32_t tok = argmax_token(0);
        bool saved_g = use_graph;
        use_graph = false;
        forward_decode(&tok, 1, pos, true, true, false);
        SQUID_HIP_CHECK(hipStreamSynchronize(stream_));

        int conv_c = cfg.ssm_d_inner + 2 * cfg.ssm_n_k_heads * cfg.ssm_d_state;
        int n_splits = 16;
        auto bench_cat = [&](const char* name, auto&& fn) -> double {
            // 2 warmup + iters timed with ONE single event pair (ZERO barrier distortion!)
            fn(); fn();
            SQUID_HIP_CHECK(hipStreamSynchronize(stream_));
            hipEvent_t e0, e1;
            SQUID_HIP_CHECK(hipEventCreate(&e0));
            SQUID_HIP_CHECK(hipEventCreate(&e1));
            SQUID_HIP_CHECK(hipEventRecord(e0, stream_));
            for (int it = 0; it < iters; ++it) fn();
            SQUID_HIP_CHECK(hipEventRecord(e1, stream_));
            SQUID_HIP_CHECK(hipEventSynchronize(e1));
            float ms = 0.0f;
            SQUID_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
            (void)hipEventDestroy(e0); (void)hipEventDestroy(e1);
            double avg_ms = (double)ms / iters;
            fprintf(stderr, "  %-24s : %7.3f ms\n", name, avg_ms);
            return avg_ms;
        };

        fprintf(stderr, "\n=== SQUID9070 Qwen35MoE ZERO-DISTORTION PER-OP PROFILE (pos=%d, %d iters) ===\n", pos, iters);
        double tot = 0.0;
        tot += bench_cat("rmsnorm_q8 (81L)", [&]() {
            for (int il = 0; il < cfg.n_layers; ++il) {
                launch_rmsnorm_quant_q8_1_soa(d_hidden_, layers_[il].attn_norm, d_x_qs_, d_x_ds_, nullptr, d_h_normed_, 1, cfg.d_model, cfg.rms_eps, true, stream_);
                launch_rmsnorm_quant_q8_1_soa(d_hidden_, layers_[il].post_attn_norm, d_x_qs_, d_x_ds_, nullptr, d_h_normed_, 1, cfg.d_model, cfg.rms_eps, true, stream_);
            }
            launch_rmsnorm_quant_q8_1_soa(d_hidden_, output_norm_, d_x_qs_, d_x_ds_, nullptr, nullptr, 1, cfg.d_model, cfg.rms_eps, true, stream_);
        });
        tot += bench_cat("fa_qkv_fused (10L)", [&]() {
            for (const auto& L : layers_) if (L.is_full_attn)
                launch_moe_fa_qkv_b1((int)L.wq.type, L.wq.p0, L.wk.p0, L.wv.p0, d_x_qs_, d_x_ds_, d_buf1_, d_k_, d_v_, L.wq.N, L.wk.N, L.wv.N, cfg.d_model, stream_);
        });
        tot += bench_cat("fa_flash (10L)", [&]() {
            for (const auto& L : layers_) if (L.is_full_attn)
                run_full_attn(L.attn_idx, L.attn_q_norm, L.attn_k_norm, d_buf1_, d_k_, d_v_, nullptr, nullptr, pos, 1, n_splits);
        });
        tot += bench_cat("fa_o (10L)", [&]() {
            for (const auto& L : layers_) if (L.is_full_attn)
                dense_gemv(L.wo, d_x_qs_, d_x_ds_, d_hidden_, 1, false);
        });
        tot += bench_cat("gdn_qkv_gate_ab (30L)", [&]() {
            for (const auto& L : layers_) if (!L.is_full_attn)
                launch_moe_gdn_qkv_gate_ab_b1((int)L.w_qkv.type, (int)L.w_alpha.type,
                    L.w_qkv.p0, L.w_gate.p0, L.w_alpha.p0, L.w_beta.p0,
                    d_x_qs_, d_x_ds_, d_h_normed_, d_buf1_, d_gate_, d_alpha_, d_beta_,
                    L.w_qkv.N, L.w_gate.N, cfg.ssm_n_v_heads, cfg.d_model, stream_);
        });
        tot += bench_cat("gdn_conv_recur_q8 (30L)", [&]() {
            for (const auto& L : layers_) if (!L.is_full_attn)
                launch_moe_gdn_fused_b1(
                    d_buf1_, L.ssm_conv1d, conv_states_[L.gdn_idx], d_buf2_,
                    d_alpha_, d_beta_, L.ssm_a, L.ssm_dt, ssm_states_[L.gdn_idx], d_gate_, L.ssm_norm,
                    d_x_qs_, d_x_ds_, conv_c, cfg.ssm_n_k_heads, cfg.ssm_n_v_heads, cfg.rms_eps, stream_);
        });
        tot += bench_cat("gdn_out (30L)", [&]() {
            for (const auto& L : layers_) if (!L.is_full_attn)
                dense_gemv(L.w_ssm_out, d_x_qs_, d_x_ds_, d_hidden_, 1, false);
        });
        tot += bench_cat("moe_norm_all (40L)", [&]() {
            for (const auto& L : layers_)
                launch_moe_norm_router_and_ffn_b1(
                    (int)L.w_gate_exps.type, (int)L.w_gate_shexp.type,
                    d_hidden_, L.post_attn_norm,
                    L.ffn_gate_inp, L.ffn_gate_inp_shexp,
                    L.w_gate_exps.p0, L.w_up_exps.p0, L.w_down_exps.p0,
                    L.w_gate_shexp.p0, L.w_up_shexp.p0, L.w_down_shexp.p0,
                    d_x_qs_, d_x_ds_,
                    d_router_logits_, d_topk_ids_, d_topk_w_, d_shexp_gate_,
                    d_moe_inter_qs_, d_moe_inter_ds_, d_shexp_f32_, d_hidden_,
                    cfg.d_model, cfg.n_experts, cfg.d_ff_exp, cfg.rms_eps, stream_);
        });
        tot += bench_cat("lm_head_q6k", [&]() {
            dense_gemv(lm_head_, d_x_qs_, d_x_ds_, d_logits_, 1, false);
        });
        tot += bench_cat("argmax", [&]() {
            launch_argmax(d_logits_, d_arg_val_, d_arg_idx_, d_out_tok_, cfg.vocab_size, stream_);
        });
        fprintf(stderr, "  SUM OF CATEGORIES        : %7.3f ms  (= %.2f tok/s)\n", tot, 1000.0 / tot);

        bench_cat("diag blk.3  fa_o (early)", [&]() { dense_gemv(layers_[3].wo, d_x_qs_, d_x_ds_, d_hidden_, 1, false); });
        bench_cat("diag blk.39 fa_o (tail) ", [&]() { dense_gemv(layers_[39].wo, d_x_qs_, d_x_ds_, d_hidden_, 1, false); });
        bench_cat("diag blk.0  moe  (early)", [&]() {
            const auto& L = layers_[0];
            launch_moe_norm_router_and_ffn_b1((int)L.w_gate_exps.type, (int)L.w_gate_shexp.type,
                d_hidden_, L.post_attn_norm, L.ffn_gate_inp, L.ffn_gate_inp_shexp,
                L.w_gate_exps.p0, L.w_up_exps.p0, L.w_down_exps.p0, L.w_gate_shexp.p0, L.w_up_shexp.p0, L.w_down_shexp.p0,
                d_x_qs_, d_x_ds_, d_router_logits_, d_topk_ids_, d_topk_w_, d_shexp_gate_,
                d_moe_inter_qs_, d_moe_inter_ds_, d_shexp_f32_, d_hidden_,
                cfg.d_model, cfg.n_experts, cfg.d_ff_exp, cfg.rms_eps, stream_);
        });
        bench_cat("diag blk.39 moe  (tail) ", [&]() {
            const auto& L = layers_[39];
            launch_moe_norm_router_and_ffn_b1((int)L.w_gate_exps.type, (int)L.w_gate_shexp.type,
                d_hidden_, L.post_attn_norm, L.ffn_gate_inp, L.ffn_gate_inp_shexp,
                L.w_gate_exps.p0, L.w_up_exps.p0, L.w_down_exps.p0, L.w_gate_shexp.p0, L.w_up_shexp.p0, L.w_down_shexp.p0,
                d_x_qs_, d_x_ds_, d_router_logits_, d_topk_ids_, d_topk_w_, d_shexp_gate_,
                d_moe_inter_qs_, d_moe_inter_ds_, d_shexp_f32_, d_hidden_,
                cfg.d_model, cfg.n_experts, cfg.d_ff_exp, cfg.rms_eps, stream_);
        });

        // Diagnostic 2: Pure GPU-side hipGraphLaunch (32 back-to-back tokens, ZERO per-token WDDM sync!)
        ensure_graph_captured();
        SQUID_HIP_CHECK(hipMemcpyAsync(d_pos_dev_, &pos, sizeof(int32_t), hipMemcpyHostToDevice, stream_));
        SQUID_HIP_CHECK(hipMemcpyAsync(d_toks_, &tok, sizeof(int32_t), hipMemcpyHostToDevice, stream_));
        SQUID_HIP_CHECK(hipGraphLaunch(graph_exec_, stream_));
        SQUID_HIP_CHECK(hipStreamSynchronize(stream_));
        hipEvent_t ge0, ge1;
        SQUID_HIP_CHECK(hipEventCreate(&ge0)); SQUID_HIP_CHECK(hipEventCreate(&ge1));
        SQUID_HIP_CHECK(hipMemcpyAsync(d_pos_dev_, &pos, sizeof(int32_t), hipMemcpyHostToDevice, stream_));
        SQUID_HIP_CHECK(hipEventRecord(ge0, stream_));
        for (int s = 0; s < 32; ++s) SQUID_HIP_CHECK(hipGraphLaunch(graph_exec_, stream_));
        SQUID_HIP_CHECK(hipEventRecord(ge1, stream_));
        SQUID_HIP_CHECK(hipEventSynchronize(ge1));
        float gms = 0.0f;
        SQUID_HIP_CHECK(hipEventElapsedTime(&gms, ge0, ge1));
        (void)hipEventDestroy(ge0); (void)hipEventDestroy(ge1);
        fprintf(stderr, "  PURE GPU GRAPH (32x)     : %7.3f ms/tok  (= %.2f tok/s!!)\n\n", gms / 32.0, 32000.0 / gms);
        use_graph = saved_g;
    }

    int32_t argmax_token(int batch_idx = 0) {
        if (graph_argmax_ready_ && batch_idx == 0) {
            int32_t tok = 0;
            SQUID_HIP_CHECK(hipMemcpyAsync(&tok, d_out_tok_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_));
            SQUID_HIP_CHECK(hipStreamSynchronize(stream_));
            gpu_tok_ = tok;
            graph_argmax_ready_ = false;
            return tok;
        }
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
    void emit_b1_body(bool for_graph) {
        launch_moe_embed((int)tok_embd_.type, tok_embd_.p0, d_toks_, d_hidden_, 1, cfg.d_model, stream_);
        int conv_c = cfg.ssm_d_inner + 2 * cfg.ssm_n_k_heads * cfg.ssm_d_state;
        constexpr int GRAPH_SPLITS = 8;

        for (int il = 0; il < cfg.n_layers; ++il) {
            const auto& L = layers_[il];
            bool need_f32_attn = (!L.is_full_attn && L.w_alpha.type == GgmlType::F32);
            launch_rmsnorm_quant_q8_1_soa(d_hidden_, L.attn_norm, d_x_qs_, d_x_ds_, nullptr,
                                          need_f32_attn ? d_h_normed_ : nullptr, 1, cfg.d_model, cfg.rms_eps, true, stream_);
            if (L.is_full_attn) {
                if (L.wq.type == L.wk.type && L.wq.type == L.wv.type) {
                    launch_moe_fa_qkv_b1((int)L.wq.type, L.wq.p0, L.wk.p0, L.wv.p0, d_x_qs_, d_x_ds_, d_buf1_, d_k_, d_v_, L.wq.N, L.wk.N, L.wv.N, cfg.d_model, stream_);
                } else {
                    dense_gemv(L.wq, d_x_qs_, d_x_ds_, d_buf1_, 1, false);
                    dense_gemv(L.wk, d_x_qs_, d_x_ds_, d_k_,    1, false);
                    dense_gemv(L.wv, d_x_qs_, d_x_ds_, d_v_,    1, false);
                }
                run_full_attn(L.attn_idx, L.attn_q_norm, L.attn_k_norm, d_buf1_, d_k_, d_v_, nullptr, d_pos_dev_, 0, 1, GRAPH_SPLITS);
                dense_gemv(L.wo, d_x_qs_, d_x_ds_, d_hidden_, 1, true);
            } else {
                if (L.w_qkv.type == L.w_gate.type && L.w_alpha.type == L.w_beta.type) {
                    launch_moe_gdn_qkv_gate_ab_b1((int)L.w_qkv.type, (int)L.w_alpha.type,
                        L.w_qkv.p0, L.w_gate.p0, L.w_alpha.p0, L.w_beta.p0,
                        d_x_qs_, d_x_ds_, d_h_normed_, d_buf1_, d_gate_, d_alpha_, d_beta_,
                        L.w_qkv.N, L.w_gate.N, cfg.ssm_n_v_heads, cfg.d_model, stream_);
                    launch_moe_gdn_fused_b1(
                        d_buf1_, L.ssm_conv1d, conv_states_[L.gdn_idx], d_buf2_,
                        d_alpha_, d_beta_, L.ssm_a, L.ssm_dt,
                        ssm_states_[L.gdn_idx], d_gate_, L.ssm_norm,
                        d_x_qs_, d_x_ds_, conv_c, cfg.ssm_n_k_heads, cfg.ssm_n_v_heads, cfg.rms_eps, stream_);
                } else {
                    dense_gemv(L.w_qkv,  d_x_qs_, d_x_ds_, d_buf1_, 1, false);
                    dense_gemv(L.w_gate, d_x_qs_, d_x_ds_, d_gate_, 1, false);
                    run_ab_proj(L, 1);
                    launch_gdn_step(
                        d_buf1_, L.ssm_conv1d, conv_states_[L.gdn_idx], d_buf2_,
                        d_alpha_, d_beta_, L.ssm_a, L.ssm_dt,
                        ssm_states_[L.gdn_idx], d_q_, d_gate_, L.ssm_norm,
                        d_x_qs_, d_x_ds_, nullptr,
                        1, conv_c, cfg.ssm_n_k_heads, cfg.ssm_n_v_heads, cfg.rms_eps, stream_);
                }
                dense_gemv(L.w_ssm_out, d_x_qs_, d_x_ds_, d_hidden_, 1, true);
            }
            launch_moe_norm_router_and_ffn_b1(
                (int)L.w_gate_exps.type, (int)L.w_gate_shexp.type,
                d_hidden_, L.post_attn_norm,
                L.ffn_gate_inp, L.ffn_gate_inp_shexp,
                L.w_gate_exps.p0, L.w_up_exps.p0, L.w_down_exps.p0,
                L.w_gate_shexp.p0, L.w_up_shexp.p0, L.w_down_shexp.p0,
                d_x_qs_, d_x_ds_,
                d_router_logits_, d_topk_ids_, d_topk_w_, d_shexp_gate_,
                d_moe_inter_qs_, d_moe_inter_ds_, d_shexp_f32_, d_hidden_,
                cfg.d_model, cfg.n_experts, cfg.d_ff_exp, cfg.rms_eps, stream_);
        }
        launch_rmsnorm_quant_q8_1_soa(d_hidden_, output_norm_, d_x_qs_, d_x_ds_, nullptr, nullptr, 1, cfg.d_model, cfg.rms_eps, true, stream_);
        dense_gemv(lm_head_, d_x_qs_, d_x_ds_, d_logits_, 1, false);
        if (for_graph) {
            launch_argmax(d_logits_, d_arg_val_, d_arg_idx_, d_out_tok_, cfg.vocab_size, stream_);
            launch_moe_advance_state(d_pos_dev_, d_toks_, d_out_tok_, d_seq_dev_, d_sync_ring_, 1, stream_);
        }
    }

    void run_ab_proj(const Qwen35MoeLayerWeights& L, int B) {
        if (L.w_alpha.type == GgmlType::F32) {
            launch_moe_ab_f32((const float*)L.w_alpha.p0, (const float*)L.w_beta.p0, d_h_normed_, d_alpha_, d_beta_,
                              B, cfg.ssm_n_v_heads, cfg.d_model, stream_);
        } else {
            launch_moe_ab_quant((int)L.w_alpha.type, L.w_alpha.p0, L.w_beta.p0, d_x_qs_, d_x_ds_, d_alpha_, d_beta_,
                                B, cfg.ssm_n_v_heads, cfg.d_model, stream_);
        }
    }

    void run_full_attn(int attn_idx, const float* qw, const float* kw,
                       const float* QG_full, const float* K_in, const float* V_in,
                       __half* out_f16, const int32_t* d_pos_ptr, int pos0_imm, int B, int n_splits) {
        if (cfg.kv_type == KvCacheType::F16) {
            launch_moe_attn_f16_dpos(
                QG_full, K_in, V_in, qw, kw, d_q_, d_gate_, k_caches_[attn_idx], v_caches_[attn_idx],
                d_partial_O_, d_partial_ml_, d_x_qs_, d_x_ds_, out_f16,
                d_pos_ptr, pos0_imm, cfg.max_ctx, B, cfg.n_q_heads, cfg.n_kv_heads, n_splits, cfg.rms_eps, cfg.rope_theta, stream_);
        } else {
            launch_moe_attn_quant_dpos(
                (int)cfg.kv_type, QG_full, K_in, V_in, qw, kw, d_q_, d_gate_,
                k_caches_[attn_idx], k_scales_[attn_idx], v_caches_[attn_idx], v_scales_[attn_idx],
                d_partial_O_, d_partial_ml_, d_x_qs_, d_x_ds_, out_f16,
                d_pos_ptr, pos0_imm, cfg.max_ctx, B, cfg.n_q_heads, cfg.n_kv_heads, n_splits, cfg.rms_eps, cfg.rope_theta, stream_);
        }
    }

    void dense_gemv(const MixedMatrix& m, const void* xq, const void* xds, float* Y, int B, bool add_res) {
        launch_moe_dense_gemv((int)m.type, m.p0, xq, xds, Y, B, m.N, m.K, add_res, stream_);
    }

    void rocblas_gemm_f16(const MixedMatrix& m, const __half* X_f16, __half* Y_f16, int B) {
        launch_moe_dequant_f16((int)m.type, m.p0, d_w_f16_, m.n_sb(), stream_);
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
        if (st != rocblas_status_success) throw std::runtime_error("rocblas_gemm_ex(f16) failed in Qwen35MoeEngine");
    }

    void prefill_chunk_rocblas(const int32_t* h_tokens, int B, int pos0, bool compute_last_logits) {
        graph_argmax_ready_ = false;
        gpu_pos_ = -1;
        gpu_tok_ = -1;
        SQUID_HIP_CHECK(hipMemcpyAsync(d_toks_, h_tokens, B * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
        launch_moe_embed((int)tok_embd_.type, tok_embd_.p0, d_toks_, d_hidden_, B, cfg.d_model, stream_);

        int qg_dim = cfg.n_q_heads * cfg.head_dim * 2;
        int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        int conv_c = cfg.ssm_d_inner + 2 * cfg.ssm_n_k_heads * cfg.ssm_d_state;
        int seq_end = pos0 + B;
        int n_splits = (seq_end <= 512) ? 1 : 2;

        for (int il = 0; il < cfg.n_layers; ++il) {
            const auto& L = layers_[il];
            bool need_f32_attn = (!L.is_full_attn && L.w_alpha.type == GgmlType::F32);
            launch_rmsnorm_quant_q8_1_soa(d_hidden_, L.attn_norm, d_x_qs_, d_x_ds_, d_x_f16_,
                                          need_f32_attn ? d_h_normed_ : nullptr, B, cfg.d_model, cfg.rms_eps, true, stream_);
            if (L.is_full_attn) {
                rocblas_gemm_f16(L.wq, d_x_f16_, d_gemm1_, B);
                launch_f16_to_f32_copy(d_gemm1_, d_buf1_, (size_t)B * qg_dim, stream_);
                rocblas_gemm_f16(L.wk, d_x_f16_, d_gemm1_, B);
                launch_f16_to_f32_copy(d_gemm1_, d_k_,    (size_t)B * kv_dim, stream_);
                rocblas_gemm_f16(L.wv, d_x_f16_, d_gemm1_, B);
                launch_f16_to_f32_copy(d_gemm1_, d_v_,    (size_t)B * kv_dim, stream_);
                run_full_attn(L.attn_idx, L.attn_q_norm, L.attn_k_norm, d_buf1_, d_k_, d_v_, d_x_f16_, nullptr, pos0, B, n_splits);
                rocblas_gemm_f16(L.wo, d_x_f16_, d_gemm1_, B);
                launch_f16_to_f32_add(d_gemm1_, d_hidden_, (size_t)B * cfg.d_model, stream_);
            } else {
                rocblas_gemm_f16(L.w_qkv, d_x_f16_, d_gemm1_, B);
                launch_f16_to_f32_copy(d_gemm1_, d_buf1_, (size_t)B * conv_c, stream_);
                rocblas_gemm_f16(L.w_gate, d_x_f16_, d_gemm1_, B);
                launch_f16_to_f32_copy(d_gemm1_, d_gate_, (size_t)B * cfg.ssm_d_inner, stream_);
                run_ab_proj(L, B);
                launch_gdn_step(
                    d_buf1_, L.ssm_conv1d, conv_states_[L.gdn_idx], d_buf2_,
                    d_alpha_, d_beta_, L.ssm_a, L.ssm_dt,
                    ssm_states_[L.gdn_idx], d_q_, d_gate_, L.ssm_norm,
                    d_x_qs_, d_x_ds_, d_x_f16_,
                    B, conv_c, cfg.ssm_n_k_heads, cfg.ssm_n_v_heads, cfg.rms_eps, stream_);
                rocblas_gemm_f16(L.w_ssm_out, d_x_f16_, d_gemm1_, B);
                launch_f16_to_f32_add(d_gemm1_, d_hidden_, (size_t)B * cfg.d_model, stream_);
            }
            launch_rmsnorm_quant_q8_1_soa(d_hidden_, L.post_attn_norm, d_x_qs_, d_x_ds_, nullptr, d_h_normed_, B, cfg.d_model, cfg.rms_eps, true, stream_);
            launch_moe_router_and_ffn(
                (int)L.w_gate_exps.type, (int)L.w_gate_shexp.type,
                L.ffn_gate_inp, L.ffn_gate_inp_shexp,
                L.w_gate_exps.p0, L.w_up_exps.p0, L.w_down_exps.p0,
                L.w_gate_shexp.p0, L.w_up_shexp.p0, L.w_down_shexp.p0,
                d_h_normed_, d_x_qs_, d_x_ds_,
                d_router_logits_, d_topk_ids_, d_topk_w_, d_shexp_gate_,
                d_moe_inter_qs_, d_moe_inter_ds_, d_shexp_f32_, d_hidden_,
                B, cfg.d_model, cfg.n_experts, cfg.d_ff_exp, stream_);
        }

        if (compute_last_logits) {
            const float* h_last = d_hidden_ + (size_t)(B - 1) * cfg.d_model;
            launch_rmsnorm_quant_q8_1_soa(h_last, output_norm_, d_x_qs_, d_x_ds_, nullptr, nullptr, 1, cfg.d_model, cfg.rms_eps, true, stream_);
            dense_gemv(lm_head_, d_x_qs_, d_x_ds_, d_logits_, 1, false);
        }
    }

    GgufFile gguf_;
    VramArena unified_arena_;
    size_t weight_bytes_ = 0, runtime_bytes_ = 0;
    hipStream_t stream_ = nullptr;
    rocblas_handle rb_ = nullptr;
    void* h_stage_ = nullptr;
    void* h_embd_pinned_ = nullptr;
    volatile int32_t* h_sync_ring_ = nullptr;
    int32_t* d_sync_ring_ = nullptr;
    int32_t* d_seq_dev_ = nullptr;

    hipGraph_t graph_ = nullptr;
    hipGraphExec_t graph_exec_ = nullptr;
    int gpu_pos_ = -1;
    int32_t gpu_tok_ = -1;
    bool graph_argmax_ready_ = false;

    MixedMatrix tok_embd_, lm_head_;
    float* output_norm_ = nullptr;
    std::vector<Qwen35MoeLayerWeights> layers_;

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
    int32_t* d_pos_dev_ = nullptr;
    float* d_hidden_ = nullptr;
    float* d_h_normed_ = nullptr;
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
    float* d_router_logits_ = nullptr;
    int32_t* d_topk_ids_ = nullptr;
    float* d_topk_w_ = nullptr;
    float* d_shexp_gate_ = nullptr;
    void* d_moe_inter_qs_ = nullptr;
    void* d_moe_inter_ds_ = nullptr;
    float* d_shexp_f32_ = nullptr;
    __half* d_w_f16_ = nullptr;
    __half* d_gemm1_ = nullptr;
    float* d_logits_ = nullptr;
    float* d_arg_val_ = nullptr;
    int32_t* d_arg_idx_ = nullptr;
    int32_t* d_out_tok_ = nullptr;
};

} // namespace squid
