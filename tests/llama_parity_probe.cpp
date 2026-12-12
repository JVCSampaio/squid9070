// SQUID9070 — Exact Logits, Greedy Generation, Perplexity & Multi-Domain Bench Probe for llama.dll
// Zero stdin hangs, zero sockets — runs identically against stock llama-rocm-stock or patched bin-llama-hip-opt!
#define NOMINMAX
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

static void silent_log(enum ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string prompt = "The capital of France is";
    std::string logits_out;
    int n_ctx = 4096;
    int n_gen = 64;
    bool chat = false;
    bool no_think = true;
    bool do_ppl = false;
    bool tokens_only = false;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto nv = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (k == "-m") model_path = nv();
        else if (k == "-p") prompt = nv();
        else if (k == "-f") {
            std::ifstream ifs(nv(), std::ios::binary);
            prompt.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        }
        else if (k == "-c") n_ctx = std::stoi(nv());
        else if (k == "-n") n_gen = std::stoi(nv());
        else if (k == "--chat") chat = true;
        else if (k == "--think") no_think = false;
        else if (k == "--logits-out") logits_out = nv();
        else if (k == "--tokens-only") tokens_only = true;
        else if (k == "--ppl") do_ppl = true;
    }
    if (model_path.empty()) { fprintf(stderr, "Usage: llama_parity_probe -m <gguf> [-p text] [-n gen] [--chat] [--logits-out file] [--ppl]\n"); return 1; }

    llama_log_set(silent_log, nullptr);
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 999;
    mparams.vocab_only = tokens_only;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) { fprintf(stderr, "Failed to load model\n"); return 2; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    int32_t n_vocab = llama_vocab_n_tokens(vocab);

    std::string text = prompt;
    if (chat) {
        text = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
        if (no_think) text += "<think>\n\n</think>\n\n";
    }

    int n_tok = -llama_tokenize(vocab, text.c_str(), (int32_t)text.size(), nullptr, 0, false, true);
    std::vector<llama_token> toks(n_tok);
    llama_tokenize(vocab, text.c_str(), (int32_t)text.size(), toks.data(), n_tok, false, true);

    if (tokens_only) {
        printf("[");
        for (size_t i = 0; i < toks.size(); ++i) printf("%s%d", i ? "," : "", toks[i]);
        printf("]\n");
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = n_ctx;
    cparams.n_batch = 512;
    cparams.n_ubatch = 512;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "Failed to init context\n"); return 3; }

    if (do_ppl) {
        // Compute exact mean NLL and perplexity over the tokenized text (single-pass teacher forcing)
        double nll = 0.0;
        int count = 0;
        int n_eval = std::min((int)toks.size(), n_ctx - 1);
        for (int pos = 0; pos < n_eval - 1; ++pos) {
            llama_batch b = llama_batch_get_one(&toks[pos], 1);
            if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed at %d\n", pos); return 4; }
            const float * lg = llama_get_logits_ith(ctx, -1);
            float mx = *std::max_element(lg, lg + n_vocab);
            double sum_exp = 0.0;
            for (int v = 0; v < n_vocab; ++v) sum_exp += exp((double)(lg[v] - mx));
            double log_p = (double)(lg[toks[pos + 1]] - mx) - log(sum_exp);
            nll -= log_p;
            ++count;
        }
        printf("{\"mode\":\"ppl\",\"tokens\":%d,\"mean_nll\":%.6f,\"ppl\":%.6f}\n", count, nll / count, exp(nll / count));
    } else {
        auto tp0 = std::chrono::steady_clock::now();
        // Prefill in chunks of 512
        for (int off = 0; off < (int)toks.size(); off += 512) {
            int ch = std::min(512, (int)toks.size() - off);
            llama_batch b = llama_batch_get_one(toks.data() + off, ch);
            if (llama_decode(ctx, b) != 0) { fprintf(stderr, "prefill failed\n"); return 4; }
        }
        const float * lg = llama_get_logits_ith(ctx, -1);
        int nan_cnt = 0;
        for (int v = 0; v < n_vocab; ++v) if (!std::isfinite(lg[v])) ++nan_cnt;
        if (!logits_out.empty()) {
            std::ofstream ofs(logits_out, std::ios::binary);
            ofs.write((const char *)lg, (size_t)n_vocab * sizeof(float));
        }
        int32_t next_tok = (int32_t)(std::max_element(lg, lg + n_vocab) - lg);
        float top1_logit = lg[next_tok];
        auto tp1 = std::chrono::steady_clock::now();
        double ttft_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        std::vector<int32_t> out_ids;
        std::string out_txt;
        std::vector<double> itls;
        auto t_prev = tp1;
        for (int step = 0; step < n_gen; ++step) {
            if (llama_vocab_is_eog(vocab, next_tok)) break;
            out_ids.push_back(next_tok);
            char piece[256];
            int np = llama_token_to_piece(vocab, next_tok, piece, sizeof(piece), 0, true);
            if (np > 0) out_txt.append(piece, np);
            if (step + 1 >= n_gen) break;
            llama_batch b = llama_batch_get_one(&next_tok, 1);
            if (llama_decode(ctx, b) != 0) break;
            const float * l2 = llama_get_logits_ith(ctx, -1);
            next_tok = (int32_t)(std::max_element(l2, l2 + n_vocab) - l2);
            auto now = std::chrono::steady_clock::now();
            itls.push_back(std::chrono::duration<double, std::milli>(now - t_prev).count());
            t_prev = now;
        }
        auto td1 = std::chrono::steady_clock::now();
        double gen_s = std::max(std::chrono::duration<double>(td1 - tp1).count(), 1e-6);
        double dec_tps = (out_ids.size() > 1) ? ((out_ids.size() - 1) / gen_s) : 0.0;
        std::sort(itls.begin(), itls.end());
        double p50 = itls.empty() ? 0.0 : itls[itls.size() / 2];
        double p95 = itls.empty() ? 0.0 : itls[(size_t)(0.95 * (itls.size() - 1))];

        printf("{\"n_prompt\":%zu,\"n_gen\":%zu,\"nan_inf\":%d,\"top1_id\":%d,\"top1_logit\":%.6f,"
               "\"ttft_ms\":%.2f,\"dec_tps\":%.2f,\"itl_p50_ms\":%.2f,\"itl_p95_ms\":%.2f,\"ids\":[",
               toks.size(), out_ids.size(), nan_cnt, out_ids.empty() ? next_tok : out_ids[0], top1_logit,
               ttft_ms, dec_tps, p50, p95);
        for (size_t i = 0; i < out_ids.size(); ++i) printf("%s%d", i ? "," : "", out_ids[i]);
        printf("]}\nTEXT:\n%s\n", out_txt.c_str());
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
