#pragma once
// SQUID9070 — Dedicated Native Windows C++20 + HIP gfx1201 Inference Engine
// Milestone G1: Full Qwen3 Engine (16B-aligned SoA Q8_0, static 2-arena VRAMArena,
//   mega-fused Wave32 decode, rocBLAS FP16 prefill, O(1) Prompt-Lookup speculation, exact logits/parity)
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
#include <random>
#include <string>
#include <vector>

namespace squid {

extern "C" {
void launch_repack_q8_0_to_soa(const void* src, void* dst_qs, void* dst_sc, size_t n_blocks, hipStream_t st);
void launch_dequant_q8_0_soa_to_f16(const void* W_qs, const void* W_sc, void* dst_f16, size_t n_blocks, hipStream_t st);
void launch_embed_q8_0_soa(const void* emb_qs, const void* emb_sc, const int32_t* toks, float* out, int B, int d, hipStream_t st);
void launch_rmsnorm_quant_q8_0(const float* x, const float* w, void* out_qs, void* out_sc, void* out_f16, float* out_f32, int B, int d, float eps, hipStream_t st);
void launch_gemv_q8_0_soa(const void* W_qs, const void* W_sc, const void* X_qs, const void* X_sc, float* Y, int B, int N, int K, bool add_res, hipStream_t st);
void launch_gemv_q8_0_soa_fused_qkv(
    const void* Wq_qs, const void* Wq_sc, const void* Wk_qs, const void* Wk_sc, const void* Wv_qs, const void* Wv_sc,
    const void* X_qs, const void* X_sc, float* Q, float* K_out, float* V_out, int B, int Nq, int Nk, int Nv, int K, hipStream_t st);
void launch_gemv_q8_0_soa_fused_gate_up_swiglu_q8(
    const void* Wg_qs, const void* Wg_sc, const void* Wu_qs, const void* Wu_sc,
    const void* X_qs, const void* X_sc, void* out_qs, void* out_sc, int B, int N, int K, hipStream_t st);
void launch_qwen3_qk_norm_rope_kv_f16(
    float* Q, const float* K, const float* V, const float* qw, const float* kw,
    void* K_cache, void* V_cache, int pos0, int max_ctx, int B, int n_q_heads, int n_kv_heads, float eps, float theta, hipStream_t st);
void launch_flash_decode_f16_to_q8_0(
    const float* Q, const void* K_cache, const void* V_cache,
    float* partial_O, float* partial_ml, void* out_qs, void* out_sc, void* out_f16,
    int pos0, int max_ctx, int B, int n_q_heads, int n_kv_heads, int n_splits, float scale, hipStream_t st);
void launch_f16_to_f32_add(const void* src, float* dst, size_t n, hipStream_t st);
void launch_f16_to_f32_copy(const void* src, float* dst, size_t n, hipStream_t st);
void launch_swiglu_f16(const void* gate, const void* up, void* out, size_t n, hipStream_t st);
void launch_argmax(const float* logits, float* blk_val, int32_t* blk_idx, int32_t* out_tok, int vocab, hipStream_t st);
}

struct Q8SoaMatrix {
    void* qs = nullptr;     // uint4[N, K/32 * 2]
    void* sc = nullptr;     // __half[N, K/32]
    int N = 0, K = 0;
    size_t n_blocks() const { return (size_t)N * (K / 32); }
};

struct Qwen3LayerWeights {
    float* attn_norm = nullptr;
    float* attn_q_norm = nullptr;
    float* attn_k_norm = nullptr;
    float* ffn_norm = nullptr;
    Q8SoaMatrix wq, wk, wv, wo;
    Q8SoaMatrix wgate, wup, wdown;
};

struct Qwen3Config {
    int n_layers = 0;
    int d_model = 0;
    int d_ff = 0;
    int n_q_heads = 0;
    int n_kv_heads = 0;
    int head_dim = 128;
    int vocab_size = 0;
    int max_ctx = 8192;
    float rms_eps = 1e-6f;
    float rope_theta = 1000000.0f;
};

// Zero-malloc O(1) Prompt-Lookup N-gram Drafter (inspired by squid5090 Lever 13)
class PromptLookupIndex {
public:
    static constexpr int RING_SIZE = 16384;
    static constexpr int HASH_SIZE = 32768;
    static constexpr int MIN_MATCH = 6; // conservative 6-token trigram-verified suffix match

    void reset() {
        len_ = 0;
        memset(ht_, -1, sizeof(ht_));
    }

    void push(int32_t tok) {
        int idx = len_;
        ring_[idx & (RING_SIZE - 1)] = tok;
        ++len_;
        if (len_ >= 4) {
            uint32_t h = hash4(ring_[(idx - 3) & (RING_SIZE - 1)],
                               ring_[(idx - 2) & (RING_SIZE - 1)],
                               ring_[(idx - 1) & (RING_SIZE - 1)],
                               tok);
            int slot = (int)(h & (HASH_SIZE - 1));
            ht_[slot][1] = ht_[slot][0];
            ht_[slot][0] = idx - 3; // start index of 4-gram
        }
    }

    int draft(int32_t* out_drafts, int max_k) const {
        if (len_ < MIN_MATCH) return 0;
        int idx = len_ - 1;
        uint32_t h = hash4(ring_[(idx - 3) & (RING_SIZE - 1)],
                           ring_[(idx - 2) & (RING_SIZE - 1)],
                           ring_[(idx - 1) & (RING_SIZE - 1)],
                           ring_[idx & (RING_SIZE - 1)]);
        int slot = (int)(h & (HASH_SIZE - 1));
        for (int s = 0; s < 2; ++s) {
            int cand_start = ht_[slot][s]; // start of 4-gram; end is cand_start + 3
            if (cand_start < 0 || cand_start >= len_ - 4 - max_k) continue;
            if (len_ - cand_start > RING_SIZE - 16) continue;
            // Verify MIN_MATCH tokens backward from end of 4-gram
            int cand_end = cand_start + 3;
            bool ok = true;
            for (int j = 0; j < MIN_MATCH; ++j) {
                if (cand_end - j < 0 ||
                    ring_[(cand_end - j) & (RING_SIZE - 1)] != ring_[(idx - j) & (RING_SIZE - 1)]) {
                    ok = false; break;
                }
            }
            if (ok) {
                int avail = std::min(max_k, (len_ - 1) - cand_end);
                if (avail <= 0) continue;
                for (int k = 0; k < avail; ++k) {
                    out_drafts[k] = ring_[(cand_end + 1 + k) & (RING_SIZE - 1)];
                }
                return avail;
            }
        }
        return 0;
    }

private:
    static uint32_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
        uint32_t h = (uint32_t)a * 2654435761u;
        h ^= (uint32_t)b * 2246822519u; h = (h << 13) | (h >> 19);
        h ^= (uint32_t)c * 3266489917u; h = (h << 11) | (h >> 21);
        h ^= (uint32_t)d * 668265263u;
        h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13;
        return h;
    }
    int32_t ring_[RING_SIZE]{};
    int32_t ht_[HASH_SIZE][2]{};
    int len_ = 0;
};

class Qwen3Engine {
public:
    Qwen3Config cfg;
    BpeTokenizer tokenizer;
    double load_time_s = 0.0;

    Qwen3Engine() : weight_arena_("weights"), runtime_arena_("runtime") {}
    ~Qwen3Engine() {
        if (h_pinned_stage_) (void)hipHostFree(h_pinned_stage_);
        if (d_stage_) (void)hipFree(d_stage_);
        if (rb_) rocblas_destroy_handle(rb_);
        if (stream_) (void)hipStreamDestroy(stream_);
    }

    void load(const std::string& gguf_path, int max_ctx = 8192, double vram_cap_gib = 14.0) {
        auto t0 = std::chrono::steady_clock::now();
        SQUID_HIP_CHECK(hipSetDevice(0));
        SQUID_HIP_CHECK(hipStreamCreate(&stream_));
        if (rocblas_create_handle(&rb_) != rocblas_status_success) {
            throw std::runtime_error("rocblas_create_handle failed");
        }
        rocblas_set_stream(rb_, stream_);

        gguf_.open(gguf_path);
        std::string arch = gguf_.get_str("general.architecture");
        if (arch != "qwen3") {
            throw std::runtime_error("Qwen3Engine: expected arch=qwen3, got " + arch);
        }
        tokenizer.load(gguf_);

        cfg.n_layers   = (int)gguf_.get_int("qwen3.block_count");
        cfg.d_model    = (int)gguf_.get_int("qwen3.embedding_length");
        cfg.d_ff       = (int)gguf_.get_int("qwen3.feed_forward_length");
        cfg.n_q_heads  = (int)gguf_.get_int("qwen3.attention.head_count");
        cfg.n_kv_heads = (int)gguf_.get_int("qwen3.attention.head_count_kv");
        cfg.head_dim   = (int)gguf_.get_int("qwen3.attention.key_length", 128);
        cfg.rms_eps    = (float)gguf_.get_float("qwen3.attention.layer_norm_rms_epsilon", 1e-6);
        cfg.rope_theta = (float)gguf_.get_float("qwen3.rope.freq_base", 1000000.0);
        cfg.vocab_size = tokenizer.vocab_size;
        cfg.max_ctx    = max_ctx;

        layers_.resize(cfg.n_layers);

        // Two-pass static weight arena allocation (1 hipMalloc total!)
        auto layout_weights = [&]() {
            auto alloc_q8 = [&](const std::string& name, Q8SoaMatrix& m) {
                const auto& t = gguf_.require_tensor(name);
                if (t.type != GgmlType::Q8_0) {
                    throw std::runtime_error("Expected Q8_0 for " + name + ", got " + ggml_type_name(t.type));
                }
                m.K = (int)t.dims[0];
                m.N = (int)t.dims[1];
                size_t nb = m.n_blocks();
                m.qs = weight_arena_.alloc(nb * 32, 256);
                m.sc = weight_arena_.alloc(nb * 2,  256);
            };
            auto alloc_f32 = [&](const std::string& name, float*& ptr) {
                const auto& t = gguf_.require_tensor(name);
                ptr = weight_arena_.alloc<float>(t.n_bytes, 256);
            };
            alloc_q8("token_embd.weight", tok_embd_);
            alloc_f32("output_norm.weight", output_norm_);
            alloc_q8("output.weight", lm_head_);
            for (int il = 0; il < cfg.n_layers; ++il) {
                std::string p = "blk." + std::to_string(il) + ".";
                auto& L = layers_[il];
                alloc_f32(p + "attn_norm.weight",   L.attn_norm);
                alloc_f32(p + "attn_q_norm.weight", L.attn_q_norm);
                alloc_f32(p + "attn_k_norm.weight", L.attn_k_norm);
                alloc_f32(p + "ffn_norm.weight",    L.ffn_norm);
                alloc_q8(p + "attn_q.weight",       L.wq);
                alloc_q8(p + "attn_k.weight",       L.wk);
                alloc_q8(p + "attn_v.weight",       L.wv);
                alloc_q8(p + "attn_output.weight",  L.wo);
                alloc_q8(p + "ffn_gate.weight",     L.wgate);
                alloc_q8(p + "ffn_up.weight",       L.wup);
                alloc_q8(p + "ffn_down.weight",     L.wdown);
            }
        };

        weight_arena_.reset_measure();
        layout_weights();
        size_t cap_bytes = (size_t)(vram_cap_gib * (double)(1ULL << 30));
        weight_arena_.commit(cap_bytes);
        layout_weights();
        weight_arena_.assert_exact_fill();

        // Stream & GPU-repack weights via a single 160 MiB pinned staging buffer (21 GB/s PCIe!)
        size_t max_t_bytes = 0;
        for (const auto& t : gguf_.tensors()) max_t_bytes = std::max(max_t_bytes, (size_t)t.n_bytes);
        size_t stage_bytes = (max_t_bytes + 4095) & ~4095ULL;
        SQUID_HIP_CHECK(hipHostMalloc(&h_pinned_stage_, stage_bytes));
        SQUID_HIP_CHECK(hipMalloc(&d_stage_, stage_bytes));

        auto upload_q8 = [&](const std::string& name, const Q8SoaMatrix& m) {
            const auto& t = gguf_.require_tensor(name);
            memcpy(h_pinned_stage_, t.data, t.n_bytes);
            SQUID_HIP_CHECK(hipMemcpyAsync(d_stage_, h_pinned_stage_, t.n_bytes, hipMemcpyHostToDevice, stream_));
            launch_repack_q8_0_to_soa(d_stage_, m.qs, m.sc, m.n_blocks(), stream_);
            SQUID_HIP_CHECK(hipStreamSynchronize(stream_));
        };
        auto upload_f32 = [&](const std::string& name, float* dst) {
            const auto& t = gguf_.require_tensor(name);
            SQUID_HIP_CHECK(hipMemcpyAsync(dst, t.data, t.n_bytes, hipMemcpyHostToDevice, stream_));
        };

        upload_q8("token_embd.weight", tok_embd_);
        upload_f32("output_norm.weight", output_norm_);
        upload_q8("output.weight", lm_head_);
        for (int il = 0; il < cfg.n_layers; ++il) {
            std::string p = "blk." + std::to_string(il) + ".";
            const auto& L = layers_[il];
            upload_f32(p + "attn_norm.weight",   L.attn_norm);
            upload_f32(p + "attn_q_norm.weight", L.attn_q_norm);
            upload_f32(p + "attn_k_norm.weight", L.attn_k_norm);
            upload_f32(p + "ffn_norm.weight",    L.ffn_norm);
            upload_q8(p + "attn_q.weight",       L.wq);
            upload_q8(p + "attn_k.weight",       L.wk);
            upload_q8(p + "attn_v.weight",       L.wv);
            upload_q8(p + "attn_output.weight",  L.wo);
            upload_q8(p + "ffn_gate.weight",     L.wgate);
            upload_q8(p + "ffn_up.weight",       L.wup);
            upload_q8(p + "ffn_down.weight",     L.wdown);
        }
        SQUID_HIP_CHECK(hipStreamSynchronize(stream_));
        // Free staging immediately before committing runtime arena!
        SQUID_HIP_CHECK(hipFree(d_stage_)); d_stage_ = nullptr;
        SQUID_HIP_CHECK(hipHostFree(h_pinned_stage_)); h_pinned_stage_ = nullptr;

        // Pass 2: Static Runtime + KV Cache Arena (1 hipMalloc total!)
        constexpr int MAX_PREFILL_CHUNK = 512;
        constexpr int MAX_SPLITS = 32;
        k_caches_.resize(cfg.n_layers);
        v_caches_.resize(cfg.n_layers);
        int q_dim = cfg.n_q_heads * cfg.head_dim;
        int kv_dim = cfg.n_kv_heads * cfg.head_dim;

        auto layout_runtime = [&]() {
            size_t kv_layer_bytes = (size_t)cfg.max_ctx * kv_dim * sizeof(__half);
            for (int il = 0; il < cfg.n_layers; ++il) {
                k_caches_[il] = runtime_arena_.alloc<__half>(kv_layer_bytes, 256);
                v_caches_[il] = runtime_arena_.alloc<__half>(kv_layer_bytes, 256);
            }
            d_toks_   = runtime_arena_.alloc<int32_t>(MAX_PREFILL_CHUNK * sizeof(int32_t), 256);
            d_hidden_ = runtime_arena_.alloc<float>((size_t)MAX_PREFILL_CHUNK * cfg.d_model * sizeof(float), 256);
            d_x_qs_   = runtime_arena_.alloc((size_t)MAX_PREFILL_CHUNK * (cfg.d_ff / 32) * 32, 256);
            d_x_sc_   = runtime_arena_.alloc((size_t)MAX_PREFILL_CHUNK * (cfg.d_ff / 32) * 2,  256);
            d_ffn_qs_ = runtime_arena_.alloc((size_t)MAX_PREFILL_CHUNK * (cfg.d_ff / 32) * 32, 256);
            d_ffn_sc_ = runtime_arena_.alloc((size_t)MAX_PREFILL_CHUNK * (cfg.d_ff / 32) * 2,  256);
            d_x_f16_  = runtime_arena_.alloc<__half>((size_t)MAX_PREFILL_CHUNK * cfg.d_ff * sizeof(__half), 256);
            d_q_      = runtime_arena_.alloc<float>((size_t)MAX_PREFILL_CHUNK * q_dim * sizeof(float), 256);
            d_k_      = runtime_arena_.alloc<float>((size_t)MAX_PREFILL_CHUNK * kv_dim * sizeof(float), 256);
            d_v_      = runtime_arena_.alloc<float>((size_t)MAX_PREFILL_CHUNK * kv_dim * sizeof(float), 256);
            d_partial_O_  = runtime_arena_.alloc<float>((size_t)MAX_PREFILL_CHUNK * cfg.n_q_heads * MAX_SPLITS * cfg.head_dim * sizeof(float), 256);
            d_partial_ml_ = runtime_arena_.alloc<float>((size_t)MAX_PREFILL_CHUNK * cfg.n_q_heads * MAX_SPLITS * 2 * sizeof(float), 256);
            // Prefill scratch: FP16 weight dequant buffer (sized for largest projection: d_ff * d_model = 12288 * 4096 * 2 = 96 MiB)
            size_t max_w_elems = std::max((size_t)cfg.d_ff * cfg.d_model, (size_t)q_dim * cfg.d_model);
            d_w_f16_      = runtime_arena_.alloc<__half>(max_w_elems * sizeof(__half), 256);
            d_gemm_out1_  = runtime_arena_.alloc<__half>((size_t)MAX_PREFILL_CHUNK * cfg.d_ff * sizeof(__half), 256);
            d_gemm_out2_  = runtime_arena_.alloc<__half>((size_t)MAX_PREFILL_CHUNK * cfg.d_ff * sizeof(__half), 256);
            // Logits for up to B=8 verify tokens
            d_logits_     = runtime_arena_.alloc<float>((size_t)8 * cfg.vocab_size * sizeof(float), 256);
            d_arg_val_    = runtime_arena_.alloc<float>(512 * sizeof(float), 256);
            d_arg_idx_    = runtime_arena_.alloc<int32_t>(512 * sizeof(int32_t), 256);
            d_out_tok_    = runtime_arena_.alloc<int32_t>(16 * sizeof(int32_t), 256);
        };

        runtime_arena_.reset_measure();
        layout_runtime();
        size_t rem_cap = (cap_bytes > weight_arena_.capacity_bytes()) ? (cap_bytes - weight_arena_.capacity_bytes()) : 0;
        runtime_arena_.commit(rem_cap);
        layout_runtime();
        runtime_arena_.assert_exact_fill();

        load_time_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }

    // Forward step for B in {1..8} (decode or speculative verify) at starting position pos0.
    // If compute_logits is true:
    //   - when last_only==false: computes logits for all B tokens into d_logits_[0..B-1, vocab].
    //   - when last_only==true:  computes logits ONLY for token B-1 into d_logits_[0, vocab].
    void forward_decode(const int32_t* h_tokens, int B, int pos0, bool compute_logits = true, bool last_only = false) {
        SQUID_HIP_CHECK(hipMemcpyAsync(d_toks_, h_tokens, B * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
        launch_embed_q8_0_soa(tok_embd_.qs, tok_embd_.sc, d_toks_, d_hidden_, B, cfg.d_model, stream_);

        int q_dim = cfg.n_q_heads * cfg.head_dim;
        int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        float attn_scale = 1.0f / sqrtf((float)cfg.head_dim);
        int seq_len = pos0 + B;
        int n_splits = (seq_len <= 32) ? 1 : ((seq_len <= 128) ? 8 : 32);

        for (int il = 0; il < cfg.n_layers; ++il) {
            const auto& L = layers_[il];
            // 1. RMSNorm + inline Q8_0 quant
            launch_rmsnorm_quant_q8_0(d_hidden_, L.attn_norm, d_x_qs_, d_x_sc_, nullptr, nullptr, B, cfg.d_model, cfg.rms_eps, stream_);
            // 2. Mega-fused Q + K + V GEMV (1 launch!)
            launch_gemv_q8_0_soa_fused_qkv(
                L.wq.qs, L.wq.sc, L.wk.qs, L.wk.sc, L.wv.qs, L.wv.sc,
                d_x_qs_, d_x_sc_, d_q_, d_k_, d_v_, B, q_dim, kv_dim, kv_dim, cfg.d_model, stream_);
            // 3. Mega-fused QK-norm + NeoX RoPE + FP16 KV cache store (1 launch!)
            launch_qwen3_qk_norm_rope_kv_f16(
                d_q_, d_k_, d_v_, L.attn_q_norm, L.attn_k_norm,
                k_caches_[il], v_caches_[il], pos0, cfg.max_ctx, B, cfg.n_q_heads, cfg.n_kv_heads, cfg.rms_eps, cfg.rope_theta, stream_);
            // 4. Split-K FlashDecoding + inline Q8_0 quant (2 launches!)
            launch_flash_decode_f16_to_q8_0(
                d_q_, k_caches_[il], v_caches_[il],
                d_partial_O_, d_partial_ml_, d_x_qs_, d_x_sc_, nullptr,
                pos0, cfg.max_ctx, B, cfg.n_q_heads, cfg.n_kv_heads, n_splits, attn_scale, stream_);
            // 5. Wo GEMV + fused residual add (1 launch!)
            launch_gemv_q8_0_soa(L.wo.qs, L.wo.sc, d_x_qs_, d_x_sc_, d_hidden_, B, cfg.d_model, q_dim, true, stream_);
            // 6. Post-attn RMSNorm + inline Q8_0 quant (1 launch!)
            launch_rmsnorm_quant_q8_0(d_hidden_, L.ffn_norm, d_x_qs_, d_x_sc_, nullptr, nullptr, B, cfg.d_model, cfg.rms_eps, stream_);
            // 7. Mega-fused Gate + Up + SwiGLU + inline Q8_0 quant (1 launch, non-aliasing output!)
            launch_gemv_q8_0_soa_fused_gate_up_swiglu_q8(
                L.wgate.qs, L.wgate.sc, L.wup.qs, L.wup.sc,
                d_x_qs_, d_x_sc_, d_ffn_qs_, d_ffn_sc_, B, cfg.d_ff, cfg.d_model, stream_);
            // 8. Wdown GEMV + fused residual add (1 launch!)
            launch_gemv_q8_0_soa(L.wdown.qs, L.wdown.sc, d_ffn_qs_, d_ffn_sc_, d_hidden_, B, cfg.d_model, cfg.d_ff, true, stream_);
        }

        if (compute_logits) {
            if (last_only && B > 1) {
                const float* h_last = d_hidden_ + (size_t)(B - 1) * cfg.d_model;
                launch_rmsnorm_quant_q8_0(h_last, output_norm_, d_x_qs_, d_x_sc_, nullptr, nullptr, 1, cfg.d_model, cfg.rms_eps, stream_);
                launch_gemv_q8_0_soa(lm_head_.qs, lm_head_.sc, d_x_qs_, d_x_sc_, d_logits_, 1, cfg.vocab_size, cfg.d_model, false, stream_);
            } else {
                launch_rmsnorm_quant_q8_0(d_hidden_, output_norm_, d_x_qs_, d_x_sc_, nullptr, nullptr, B, cfg.d_model, cfg.rms_eps, stream_);
                launch_gemv_q8_0_soa(lm_head_.qs, lm_head_.sc, d_x_qs_, d_x_sc_, d_logits_, B, cfg.vocab_size, cfg.d_model, false, stream_);
            }
        }
    }

    // Batched Prefill using rocBLAS FP16 GEMM (136 TFLOPS!) in chunks of <= 512 tokens
    void prefill(const std::vector<int32_t>& tokens, int pos_start = 0) {
        int total = (int)tokens.size();
        int done = 0;
        const int CHUNK = 512;
        while (done < total) {
            int B = std::min(CHUNK, total - done);
            bool is_last = (done + B == total);
            if (B <= 8) {
                forward_decode(tokens.data() + done, B, pos_start + done, is_last, /*last_only=*/true);
            } else {
                prefill_chunk_rocblas(tokens.data() + done, B, pos_start + done, is_last);
            }
            done += B;
        }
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

    // HIP-event per-operator GPU timing breakdown for B=1 decode (measures true GPU kernel ms + effective GB/s)
    void profile_decode_step(int pos0, int iters = 20) {
        int32_t tok = 1234;
        // Warmup
        forward_decode(&tok, 1, pos0, true);
        SQUID_HIP_CHECK(hipStreamSynchronize(stream_));

        enum OpId {
            OP_EMBED = 0, OP_RMS1, OP_QKV, OP_QK_ROPE, OP_ATTN, OP_WO,
            OP_RMS2, OP_FFN_GU, OP_FFN_DOWN, OP_OUT_NORM, OP_LM_HEAD, OP_ARGMAX, OP_COUNT
        };
        const char* names[OP_COUNT] = {
            "embed", "rms_attn", "qkv_gemv", "qk_rope_kv", "flash_dec", "wo_gemv",
            "rms_ffn", "ffn_gu_swiglu", "ffn_down", "out_norm", "lm_head", "argmax"
        };
        double sum_ms[OP_COUNT] = {};
        int n_events = (1 + cfg.n_layers * 8 + 3) + 1;
        std::vector<hipEvent_t> evs(n_events);
        std::vector<OpId> ev_op(n_events - 1);
        for (int i = 0; i < n_events; ++i) SQUID_HIP_CHECK(hipEventCreate(&evs[i]));

        int q_dim = cfg.n_q_heads * cfg.head_dim;
        int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        float attn_scale = 1.0f / sqrtf((float)cfg.head_dim);
        int seq_len = pos0 + 1;
        int n_splits = (seq_len <= 32) ? 1 : ((seq_len <= 128) ? 8 : 32);

        for (int it = 0; it < iters; ++it) {
            int ei = 0;
            auto rec = [&](OpId id, auto&& fn) {
                ev_op[ei] = id;
                fn();
                SQUID_HIP_CHECK(hipEventRecord(evs[ei + 1], stream_));
                ++ei;
            };
            SQUID_HIP_CHECK(hipMemcpyAsync(d_toks_, &tok, sizeof(int32_t), hipMemcpyHostToDevice, stream_));
            SQUID_HIP_CHECK(hipEventRecord(evs[0], stream_));
            rec(OP_EMBED, [&]() { launch_embed_q8_0_soa(tok_embd_.qs, tok_embd_.sc, d_toks_, d_hidden_, 1, cfg.d_model, stream_); });
            for (int il = 0; il < cfg.n_layers; ++il) {
                const auto& L = layers_[il];
                rec(OP_RMS1, [&]() { launch_rmsnorm_quant_q8_0(d_hidden_, L.attn_norm, d_x_qs_, d_x_sc_, nullptr, nullptr, 1, cfg.d_model, cfg.rms_eps, stream_); });
                rec(OP_QKV,  [&]() { launch_gemv_q8_0_soa_fused_qkv(L.wq.qs, L.wq.sc, L.wk.qs, L.wk.sc, L.wv.qs, L.wv.sc, d_x_qs_, d_x_sc_, d_q_, d_k_, d_v_, 1, q_dim, kv_dim, kv_dim, cfg.d_model, stream_); });
                rec(OP_QK_ROPE, [&]() { launch_qwen3_qk_norm_rope_kv_f16(d_q_, d_k_, d_v_, L.attn_q_norm, L.attn_k_norm, k_caches_[il], v_caches_[il], pos0, cfg.max_ctx, 1, cfg.n_q_heads, cfg.n_kv_heads, cfg.rms_eps, cfg.rope_theta, stream_); });
                rec(OP_ATTN, [&]() { launch_flash_decode_f16_to_q8_0(d_q_, k_caches_[il], v_caches_[il], d_partial_O_, d_partial_ml_, d_x_qs_, d_x_sc_, nullptr, pos0, cfg.max_ctx, 1, cfg.n_q_heads, cfg.n_kv_heads, n_splits, attn_scale, stream_); });
                rec(OP_WO,   [&]() { launch_gemv_q8_0_soa(L.wo.qs, L.wo.sc, d_x_qs_, d_x_sc_, d_hidden_, 1, cfg.d_model, q_dim, true, stream_); });
                rec(OP_RMS2, [&]() { launch_rmsnorm_quant_q8_0(d_hidden_, L.ffn_norm, d_x_qs_, d_x_sc_, nullptr, nullptr, 1, cfg.d_model, cfg.rms_eps, stream_); });
                rec(OP_FFN_GU, [&]() { launch_gemv_q8_0_soa_fused_gate_up_swiglu_q8(L.wgate.qs, L.wgate.sc, L.wup.qs, L.wup.sc, d_x_qs_, d_x_sc_, d_ffn_qs_, d_ffn_sc_, 1, cfg.d_ff, cfg.d_model, stream_); });
                rec(OP_FFN_DOWN, [&]() { launch_gemv_q8_0_soa(L.wdown.qs, L.wdown.sc, d_ffn_qs_, d_ffn_sc_, d_hidden_, 1, cfg.d_model, cfg.d_ff, true, stream_); });
            }
            rec(OP_OUT_NORM, [&]() { launch_rmsnorm_quant_q8_0(d_hidden_, output_norm_, d_x_qs_, d_x_sc_, nullptr, nullptr, 1, cfg.d_model, cfg.rms_eps, stream_); });
            rec(OP_LM_HEAD,  [&]() { launch_gemv_q8_0_soa(lm_head_.qs, lm_head_.sc, d_x_qs_, d_x_sc_, d_logits_, 1, cfg.vocab_size, cfg.d_model, false, stream_); });
            rec(OP_ARGMAX,   [&]() { launch_argmax(d_logits_, d_arg_val_, d_arg_idx_, d_out_tok_, cfg.vocab_size, stream_); });
            SQUID_HIP_CHECK(hipEventSynchronize(evs[ei]));
            for (int k = 0; k < ei; ++k) {
                float ms = 0.0f;
                SQUID_HIP_CHECK(hipEventElapsedTime(&ms, evs[k], evs[k + 1]));
                sum_ms[ev_op[k]] += ms;
            }
        }
        for (auto e : evs) (void)hipEventDestroy(e);

        double total_ms = 0.0;
        for (int i = 0; i < OP_COUNT; ++i) total_ms += sum_ms[i] / iters;
        double bytes_per_op[OP_COUNT] = {
            0.0,
            0.0,
            (double)cfg.n_layers * (q_dim + 2 * kv_dim) * (cfg.d_model / 32.0) * 34.0,
            0.0,
            (double)cfg.n_layers * seq_len * kv_dim * 4.0,
            (double)cfg.n_layers * cfg.d_model * (q_dim / 32.0) * 34.0,
            0.0,
            (double)cfg.n_layers * 2.0 * cfg.d_ff * (cfg.d_model / 32.0) * 34.0,
            (double)cfg.n_layers * cfg.d_model * (cfg.d_ff / 32.0) * 34.0,
            0.0,
            (double)cfg.vocab_size * (cfg.d_model / 32.0) * 34.0,
            0.0
        };
        fprintf(stderr, "\n=== SQUID9070 B=1 DECODE PROFILE (pos=%d, %d iters, sum=%.3f ms -> %.2f t/s GPU-only) ===\n",
                pos0, iters, total_ms, 1000.0 / total_ms);
        for (int i = 0; i < OP_COUNT; ++i) {
            double ms = sum_ms[i] / iters;
            double pct = 100.0 * ms / total_ms;
            double gbs = (bytes_per_op[i] > 0.0 && ms > 0.0) ? (bytes_per_op[i] / (ms * 1e6)) : 0.0;
            fprintf(stderr, "  %-14s: %7.3f ms (%5.1f%%) | %6.1f GB/s\n", names[i], ms, pct, gbs);
        }
    }

    size_t weight_vram_bytes() const { return weight_arena_.capacity_bytes(); }
    size_t runtime_vram_bytes() const { return runtime_arena_.capacity_bytes(); }

private:
    void rocblas_gemm_q8_f16(const Q8SoaMatrix& W, const __half* X_f16, __half* Y_f16, int B) {
        // Dequantize W [N, K] -> d_w_f16_ [N, K] (row-major = col-major [K, N])
        launch_dequant_q8_0_soa_to_f16(W.qs, W.sc, d_w_f16_, W.n_blocks(), stream_);
        // Compute Y_col[N, B] = W_col[K, N]^T * X_col[K, B] -> row-major Y[B, N]!
        float alpha = 1.0f, beta = 0.0f;
        rocblas_status st = rocblas_gemm_ex(
            rb_, rocblas_operation_transpose, rocblas_operation_none,
            W.N, B, W.K, &alpha,
            d_w_f16_, rocblas_datatype_f16_r, W.K,
            X_f16,    rocblas_datatype_f16_r, W.K,
            &beta,
            Y_f16,    rocblas_datatype_f16_r, W.N,
            Y_f16,    rocblas_datatype_f16_r, W.N,
            rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
        if (st != rocblas_status_success) {
            throw std::runtime_error("rocblas_gemm_ex failed: " + std::to_string((int)st));
        }
    }

    void prefill_chunk_rocblas(const int32_t* h_tokens, int B, int pos0, bool compute_last_logits) {
        SQUID_HIP_CHECK(hipMemcpyAsync(d_toks_, h_tokens, B * sizeof(int32_t), hipMemcpyHostToDevice, stream_));
        launch_embed_q8_0_soa(tok_embd_.qs, tok_embd_.sc, d_toks_, d_hidden_, B, cfg.d_model, stream_);

        int q_dim = cfg.n_q_heads * cfg.head_dim;
        int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        float attn_scale = 1.0f / sqrtf((float)cfg.head_dim);
        int seq_end = pos0 + B;
        int n_splits = (seq_end <= 256) ? 1 : ((seq_end <= 1024) ? 4 : 16);

        for (int il = 0; il < cfg.n_layers; ++il) {
            const auto& L = layers_[il];
            launch_rmsnorm_quant_q8_0(d_hidden_, L.attn_norm, d_x_qs_, d_x_sc_, d_x_f16_, nullptr, B, cfg.d_model, cfg.rms_eps, stream_);
            // Q, K, V via rocBLAS FP16 (136 TFLOPS!)
            rocblas_gemm_q8_f16(L.wq, d_x_f16_, d_gemm_out1_, B);
            launch_f16_to_f32_copy(d_gemm_out1_, d_q_, (size_t)B * q_dim, stream_);
            rocblas_gemm_q8_f16(L.wk, d_x_f16_, d_gemm_out1_, B);
            launch_f16_to_f32_copy(d_gemm_out1_, d_k_, (size_t)B * kv_dim, stream_);
            rocblas_gemm_q8_f16(L.wv, d_x_f16_, d_gemm_out1_, B);
            launch_f16_to_f32_copy(d_gemm_out1_, d_v_, (size_t)B * kv_dim, stream_);

            launch_qwen3_qk_norm_rope_kv_f16(
                d_q_, d_k_, d_v_, L.attn_q_norm, L.attn_k_norm,
                k_caches_[il], v_caches_[il], pos0, cfg.max_ctx, B, cfg.n_q_heads, cfg.n_kv_heads, cfg.rms_eps, cfg.rope_theta, stream_);

            // Causal FlashAttention via split-K kernel (each token bt attends to 0..pos0+bt!) -> writes d_x_f16_ directly!
            launch_flash_decode_f16_to_q8_0(
                d_q_, k_caches_[il], v_caches_[il],
                d_partial_O_, d_partial_ml_, d_x_qs_, d_x_sc_, d_x_f16_,
                pos0, cfg.max_ctx, B, cfg.n_q_heads, cfg.n_kv_heads, n_splits, attn_scale, stream_);

            // Wo via rocBLAS + residual add
            rocblas_gemm_q8_f16(L.wo, d_x_f16_, d_gemm_out1_, B);
            launch_f16_to_f32_add(d_gemm_out1_, d_hidden_, (size_t)B * cfg.d_model, stream_);

            // FFN norm -> Gate & Up via rocBLAS -> SwiGLU -> Down via rocBLAS + residual add
            launch_rmsnorm_quant_q8_0(d_hidden_, L.ffn_norm, d_x_qs_, d_x_sc_, d_x_f16_, nullptr, B, cfg.d_model, cfg.rms_eps, stream_);
            rocblas_gemm_q8_f16(L.wgate, d_x_f16_, d_gemm_out1_, B);
            rocblas_gemm_q8_f16(L.wup,   d_x_f16_, d_gemm_out2_, B);
            launch_swiglu_f16(d_gemm_out1_, d_gemm_out2_, d_x_f16_, (size_t)B * cfg.d_ff, stream_);
            rocblas_gemm_q8_f16(L.wdown, d_x_f16_, d_gemm_out1_, B);
            launch_f16_to_f32_add(d_gemm_out1_, d_hidden_, (size_t)B * cfg.d_model, stream_);
        }

        if (compute_last_logits) {
            // Compute logits ONLY for the final token B-1 into d_logits_[0..vocab-1]!
            const float* h_last = d_hidden_ + (size_t)(B - 1) * cfg.d_model;
            launch_rmsnorm_quant_q8_0(h_last, output_norm_, d_x_qs_, d_x_sc_, nullptr, nullptr, 1, cfg.d_model, cfg.rms_eps, stream_);
            launch_gemv_q8_0_soa(lm_head_.qs, lm_head_.sc, d_x_qs_, d_x_sc_, d_logits_, 1, cfg.vocab_size, cfg.d_model, false, stream_);
        }
    }

    GgufFile gguf_;
    VramArena weight_arena_;
    VramArena runtime_arena_;
    hipStream_t stream_ = nullptr;
    rocblas_handle rb_ = nullptr;
    void* h_pinned_stage_ = nullptr;
    void* d_stage_ = nullptr;

    Q8SoaMatrix tok_embd_, lm_head_;
    float* output_norm_ = nullptr;
    std::vector<Qwen3LayerWeights> layers_;

    std::vector<__half*> k_caches_, v_caches_;
    int32_t* d_toks_ = nullptr;
    float* d_hidden_ = nullptr;
    void* d_x_qs_ = nullptr;
    void* d_x_sc_ = nullptr;
    void* d_ffn_qs_ = nullptr;
    void* d_ffn_sc_ = nullptr;
    __half* d_x_f16_ = nullptr;
    float* d_q_ = nullptr;
    float* d_k_ = nullptr;
    float* d_v_ = nullptr;
    float* d_partial_O_ = nullptr;
    float* d_partial_ml_ = nullptr;
    __half* d_w_f16_ = nullptr;
    __half* d_gemm_out1_ = nullptr;
    __half* d_gemm_out2_ = nullptr;
    float* d_logits_ = nullptr;
    float* d_arg_val_ = nullptr;
    int32_t* d_arg_idx_ = nullptr;
    int32_t* d_out_tok_ = nullptr;
};

} // namespace squid
