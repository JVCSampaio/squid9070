// SQUID9070 — Dedicated Native Windows C++20 + HIP gfx1201 LLM Inference Engine
// Auto-dispatches Qwen3 (qwen3) and Qwen3.5 / Qwen3.8-27B Hybrid GDN+Attn+MTP (qwen35)
// Subcommands: tokenize | logits | generate | bench | serve
#define NOMINMAX
#include "http_server.hpp"
#include "engine_qwen35.hpp"
#include "engine_qwen35moe.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using namespace squid;

struct CliArgs {
    std::string mode = "bench";
    std::string model;
    std::string prompt = "Explain why single-user LLM decoding is memory-bandwidth bound.";
    std::string host = "127.0.0.1";
    std::string logits_out;
    std::string kv_type = "f16";
    int port = 8080;
    int ctx = 8192;
    int max_tokens = 128;
    int pp_len = 512;
    int tg_len = 128;
    int reps = 6;
    int draft_k = 2;
    int draft_vocab = 32768;
    float temp = 0.0f;
    float top_p = 0.95f;
    uint32_t seed = 42;
    double vram_cap_gib = 14.2;
    bool chat = false;
    bool no_think = true;
    bool use_lookup = false;
    bool use_mtp = false;
    bool use_graph = true;
    bool host_embd = false;
    bool mtp_pre_norm = false;
    bool decode_prefill = false;
    bool profile = false;
    bool raw_tokens = false;
    std::vector<int32_t> explicit_tokens;
};

static void print_usage() {
    fprintf(stderr,
        "SQUID9070 — Native RDNA 4 (gfx1201) HIP Inference Engine (qwen3 + qwen35)\n"
        "Usage:\n"
        "  squid9070 <tokenize|logits|generate|bench|serve> -m <model.gguf> [options]\n"
        "Options:\n"
        "  -c <ctx> --kv-type <f16|q8_0|q4_0> --mtp --draft-k <1..3> --draft-vocab <N> --lookup --profile\n");
}

static CliArgs parse_args(int argc, char** argv) {
    CliArgs a;
    if (argc < 2) { print_usage(); exit(1); }
    int i = 1;
    if (argv[1][0] != '-') { a.mode = argv[1]; i = 2; }
    for (; i < argc; ++i) {
        std::string k = argv[i];
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) { fprintf(stderr, "Missing value for %s\n", k.c_str()); exit(1); }
            return argv[++i];
        };
        if (k == "-m" || k == "--model") a.model = next_val();
        else if (k == "-p" || k == "--prompt") a.prompt = next_val();
        else if (k == "-f" || k == "--prompt-file") {
            std::ifstream ifs(next_val(), std::ios::binary);
            a.prompt.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        }
        else if (k == "--tokens") {
            a.raw_tokens = true;
            std::string csv = next_val();
            size_t s = 0;
            while (s < csv.size()) {
                size_t e = csv.find(',', s);
                if (e == std::string::npos) e = csv.size();
                a.explicit_tokens.push_back(std::stoi(csv.substr(s, e - s)));
                s = e + 1;
            }
        }
        else if (k == "-c" || k == "--ctx") a.ctx = std::stoi(next_val());
        else if (k == "-n" || k == "--max-tokens") a.max_tokens = std::stoi(next_val());
        else if (k == "--pp") a.pp_len = std::stoi(next_val());
        else if (k == "--tg") a.tg_len = std::stoi(next_val());
        else if (k == "--reps") a.reps = std::stoi(next_val());
        else if (k == "--temp") a.temp = std::stof(next_val());
        else if (k == "--top-p") a.top_p = std::stof(next_val());
        else if (k == "--seed") a.seed = (uint32_t)std::stoul(next_val());
        else if (k == "--vram-cap") a.vram_cap_gib = std::stod(next_val());
        else if (k == "--kv-type") a.kv_type = next_val();
        else if (k == "--draft-k") a.draft_k = std::stoi(next_val());
        else if (k == "--draft-vocab") a.draft_vocab = std::stoi(next_val());
        else if (k == "--chat") a.chat = true;
        else if (k == "--think") a.no_think = false;
        else if (k == "--no-think") a.no_think = true;
        else if (k == "--lookup") a.use_lookup = true;
        else if (k == "--mtp") a.use_mtp = true;
        else if (k == "--no-graph") a.use_graph = false;
        else if (k == "--graph") a.use_graph = true;
        else if (k == "--host-embd") a.host_embd = true;
        else if (k == "--mtp-pre-norm") a.mtp_pre_norm = true;
        else if (k == "--decode-prefill") a.decode_prefill = true;
        else if (k == "--profile") a.profile = true;
        else if (k == "--logits-out") a.logits_out = next_val();
        else if (k == "--host") a.host = next_val();
        else if (k == "--port") a.port = std::stoi(next_val());
        else if (k == "-h" || k == "--help") { print_usage(); exit(0); }
        else { fprintf(stderr, "Unknown arg: %s\n", k.c_str()); exit(1); }
    }
    if (a.model.empty()) { fprintf(stderr, "Error: -m <model.gguf> is required\n"); exit(1); }
    return a;
}

static double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static double p95_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[(size_t)(0.95 * (double)(v.size() - 1))];
}

template <typename Engine>
static int run_engine(Engine& engine, const std::string& arch_name, const CliArgs& args) {
    DxgiVramSnapshot vram_loaded = query_vram_snapshot();

    if (args.mode == "serve") {
        std::string model_id = args.model;
        size_t sl = model_id.find_last_of("\\/");
        if (sl != std::string::npos) model_id = model_id.substr(sl + 1);
        fprintf(stderr,
            "[squid9070:%s] Loaded %s in %.2fs | weights=%.3f GiB | runtime+kv=%.3f GiB | DXGI ded=%.3f GiB | shr=%.3f GiB | budget=%.3f GiB\n",
            arch_name.c_str(), model_id.c_str(), engine.load_time_s,
            engine.weight_vram_bytes() / (double)(1ULL << 30),
            engine.runtime_vram_bytes() / (double)(1ULL << 30),
            vram_loaded.dedicated_used / (double)(1ULL << 30),
            vram_loaded.shared_used / (double)(1ULL << 30),
            vram_loaded.dedicated_budget / (double)(1ULL << 30));
        HttpServer::serve(engine, model_id, args.host, args.port, args.use_lookup);
        return 0;
    }

    if (args.mode == "logits") {
        std::vector<int32_t> ids;
        if (args.raw_tokens) ids = args.explicit_tokens;
        else {
            std::string txt = args.chat ? engine.tokenizer.format_chat(args.prompt, "", !args.no_think) : args.prompt;
            ids = engine.tokenizer.encode(txt);
        }
        engine.prefill(ids, 0);
        std::vector<float> lg;
        engine.copy_logits(lg, 0);
        int nan_cnt = 0;
        for (float v : lg) if (!std::isfinite(v)) ++nan_cnt;
        if (!args.logits_out.empty()) {
            std::ofstream ofs(args.logits_out, std::ios::binary);
            ofs.write((const char*)lg.data(), lg.size() * sizeof(float));
        }
        std::vector<int32_t> idx(lg.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + 16, idx.end(),
                          [&](int32_t a, int32_t b) { return lg[a] > lg[b]; });
        printf("{\"arch\":\"%s\",\"kv_type\":\"%s\",\"n_prompt\":%zu,\"nan_inf\":%d,\"top16\":[",
               arch_name.c_str(), args.kv_type.c_str(), ids.size(), nan_cnt);
        for (int k = 0; k < 16; ++k) {
            int32_t tid = idx[k];
            printf("%s{\"id\":%d,\"logit\":%.6f,\"piece\":\"%s\"}",
                   k ? "," : "", tid, lg[tid], json_escape(engine.tokenizer.decode_token(tid)).c_str());
        }
        printf("]}\n");
        return 0;
    }

    if (args.mode == "generate") {
        std::vector<int32_t> ids;
        if (args.raw_tokens) ids = args.explicit_tokens;
        else {
            std::string txt = args.chat ? engine.tokenizer.format_chat(args.prompt, "", !args.no_think) : args.prompt;
            ids = engine.tokenizer.encode(txt);
        }

        if constexpr (std::is_same_v<Engine, Qwen35MoeEngine>) {
            if (args.use_lookup) {
                auto t0 = std::chrono::steady_clock::now();
                auto st = engine.generate_speculative_lookup(
                    ids, args.max_tokens, args.draft_k,
                    args.temp, args.top_p, args.seed,
                    [&](int32_t tok) {
                        std::string piece = engine.tokenizer.decode_token(tok);
                        fwrite(piece.data(), 1, piece.size(), stdout);
                        fflush(stdout);
                    });
                auto t1 = std::chrono::steady_clock::now();
                double net_tps = (st.total_gen_ms > 0.0 && st.tokens_generated > 1)
                    ? ((st.tokens_generated - 1) / (st.total_gen_ms / 1000.0)) : 0.0;
                DxgiVramSnapshot vram_peak = query_vram_snapshot();
                fprintf(stderr,
                    "\n[squid9070:qwen35moe+LOOKUP] tg=%d net=%.2f t/s | passes=%d tok/pass=%.2f | "
                    "lookup=%d/%d (%.1f%%) rollbacks=%d | verify=%.1fms rollback=%.1fms total=%.1fms | "
                    "DXGI ded=%.3f GiB shr=%.3f GiB budget=%.3f GiB\n",
                    st.tokens_generated, net_tps, st.target_passes, st.tokens_per_pass(),
                    st.lookup_accepted, st.lookup_drafts, 100.0 * st.accept_rate(), st.rollbacks,
                    st.verify_ms, st.rollback_ms,
                    std::chrono::duration<double, std::milli>(t1 - t0).count(),
                    vram_peak.dedicated_used / (double)(1ULL << 30),
                    vram_peak.shared_used / (double)(1ULL << 30),
                    vram_peak.dedicated_budget / (double)(1ULL << 30));
                return 0;
            }
        }

        if constexpr (std::is_same_v<Engine, Qwen35Engine>) {
            if (args.use_mtp || args.use_lookup) {
                auto t0 = std::chrono::steady_clock::now();
                auto st = engine.generate_speculative(
                    ids, args.max_tokens, args.draft_k, args.draft_vocab, args.use_lookup,
                    args.temp, args.top_p, args.seed,
                    [&](int32_t tok) {
                        std::string piece = engine.tokenizer.decode_token(tok);
                        fwrite(piece.data(), 1, piece.size(), stdout);
                        fflush(stdout);
                    });
                auto t1 = std::chrono::steady_clock::now();
                double net_tps = (st.total_gen_ms > 0.0 && st.tokens_generated > 1)
                    ? ((st.tokens_generated - 1) / (st.total_gen_ms / 1000.0)) : 0.0;
                DxgiVramSnapshot vram_peak = query_vram_snapshot();
                fprintf(stderr,
                    "\n[squid9070:qwen35+MTP] tg=%d net=%.2f t/s | passes=%d tok/pass=%.2f | "
                    "accept=%d/%d (%.1f%%) lookup=%d/%d rollbacks=%d | "
                    "draft=%.1fms verify=%.1fms rollback=%.1fms total=%.1fms | "
                    "DXGI ded=%.3f GiB shr=%.3f GiB budget=%.3f GiB\n",
                    st.tokens_generated, net_tps, st.target_passes, st.tokens_per_pass(),
                    st.drafts_accepted, st.drafts_proposed, 100.0 * st.accept_rate(),
                    st.lookup_accepted, st.lookup_drafts, st.rollbacks,
                    st.draft_ms, st.verify_ms, st.rollback_ms,
                    std::chrono::duration<double, std::milli>(t1 - t0).count(),
                    vram_peak.dedicated_used / (double)(1ULL << 30),
                    vram_peak.shared_used / (double)(1ULL << 30),
                    vram_peak.dedicated_budget / (double)(1ULL << 30));
                return 0;
            }
        }

        auto t0 = std::chrono::steady_clock::now();
        engine.prefill(ids, 0);
        std::mt19937 rng(args.seed);
        int32_t next_tok = engine.sample_token(args.temp, args.top_p, rng, 0);
        auto t_first = std::chrono::steady_clock::now();
        double ttft_ms = std::chrono::duration<double, std::milli>(t_first - t0).count();

        int pos = (int)ids.size();
        int generated = 0;
        std::vector<double> itls_ms;
        auto t_prev = t_first;

        if constexpr (std::is_same_v<Engine, Qwen35MoeEngine>) {
            if (engine.use_graph && args.temp <= 0.0f && args.max_tokens > 1 && !engine.tokenizer.is_stop_token(next_tok)) {
                std::string piece = engine.tokenizer.decode_token(next_tok);
                fwrite(piece.data(), 1, piece.size(), stdout);
                fflush(stdout);
                generated = 1;
                int n_more = std::min(args.max_tokens - 1, engine.cfg.max_ctx - 8 - pos);
                engine.decode_greedy_pipelined(next_tok, pos, n_more, &itls_ms, [&](int32_t tok) {
                    if (engine.tokenizer.is_stop_token(tok)) return false;
                    std::string p = engine.tokenizer.decode_token(tok);
                    fwrite(p.data(), 1, p.size(), stdout);
                    fflush(stdout);
                    ++generated;
                    return generated < args.max_tokens;
                });
                pos += generated - 1;
            } else {
                while (generated < args.max_tokens && pos < engine.cfg.max_ctx - 8) {
                    if (engine.tokenizer.is_stop_token(next_tok)) break;
                    std::string piece = engine.tokenizer.decode_token(next_tok);
                    fwrite(piece.data(), 1, piece.size(), stdout);
                    fflush(stdout);
                    ++generated;
                    if (generated >= args.max_tokens) break;
                    engine.forward_decode(&next_tok, 1, pos, true);
                    pos += 1;
                    next_tok = engine.sample_token(args.temp, args.top_p, rng, 0);
                    auto now = std::chrono::steady_clock::now();
                    itls_ms.push_back(std::chrono::duration<double, std::milli>(now - t_prev).count());
                    t_prev = now;
                }
            }
        } else {
            while (generated < args.max_tokens && pos < engine.cfg.max_ctx - 8) {
                if (engine.tokenizer.is_stop_token(next_tok)) break;
                std::string piece = engine.tokenizer.decode_token(next_tok);
                fwrite(piece.data(), 1, piece.size(), stdout);
                fflush(stdout);
                ++generated;
                if (generated >= args.max_tokens) break;
                engine.forward_decode(&next_tok, 1, pos, true);
                pos += 1;
                next_tok = engine.sample_token(args.temp, args.top_p, rng, 0);
                auto now = std::chrono::steady_clock::now();
                itls_ms.push_back(std::chrono::duration<double, std::milli>(now - t_prev).count());
                t_prev = now;
            }
        }
        auto t_end = std::chrono::steady_clock::now();
        double gen_s = std::max(std::chrono::duration<double>(t_end - t_first).count(), 1e-6);
        double dec_tps = (generated > 1) ? ((generated - 1) / gen_s) : 0.0;
        double pp_tps = (ttft_ms > 0.0) ? ((double)ids.size() / (ttft_ms / 1000.0)) : 0.0;
        DxgiVramSnapshot vram_peak = query_vram_snapshot();
        fprintf(stderr,
            "\n[squid9070:%s] pp=%zu (%.1f t/s, ttft=%.1f ms) | tg=%d (%.2f t/s, itl_p50=%.2f ms, itl_p95=%.2f ms) | "
            "DXGI ded=%.3f GiB shr=%.3f GiB budget=%.3f GiB\n",
            arch_name.c_str(), ids.size(), pp_tps, ttft_ms, generated, dec_tps, median_of(itls_ms), p95_of(itls_ms),
            vram_peak.dedicated_used / (double)(1ULL << 30),
            vram_peak.shared_used / (double)(1ULL << 30),
            vram_peak.dedicated_budget / (double)(1ULL << 30));
        return 0;
    }

    if (args.mode == "bench") {
        if (args.profile) engine.profile_decode_step(args.pp_len, 8);
        std::vector<int32_t> pp_toks(args.pp_len);
        for (int i = 0; i < args.pp_len; ++i) pp_toks[i] = 100 + (i * 37) % 10000;

        engine.prefill(pp_toks, 0);
        int32_t warm_tok = engine.argmax_token(0);
        for (int i = 0; i < 4; ++i) {
            engine.forward_decode(&warm_tok, 1, args.pp_len + i, true);
            warm_tok = engine.argmax_token(0);
        }

        std::vector<double> pp_rates, tg_rates, all_itls_ms;
        for (int r = 0; r < args.reps; ++r) {
            auto tp0 = std::chrono::steady_clock::now();
            engine.prefill(pp_toks, 0);
            int32_t tok = engine.argmax_token(0);
            auto tp1 = std::chrono::steady_clock::now();
            pp_rates.push_back((double)args.pp_len / std::chrono::duration<double>(tp1 - tp0).count());

            auto td0 = std::chrono::steady_clock::now();
            if constexpr (std::is_same_v<Engine, Qwen35MoeEngine>) {
                if (engine.use_graph) {
                    engine.decode_greedy_pipelined(tok, args.pp_len, args.tg_len, &all_itls_ms, [&](int32_t) { return true; });
                } else {
                    auto tprev = td0;
                    for (int i = 0; i < args.tg_len; ++i) {
                        engine.forward_decode(&tok, 1, args.pp_len + i, true);
                        tok = engine.argmax_token(0);
                        auto now = std::chrono::steady_clock::now();
                        all_itls_ms.push_back(std::chrono::duration<double, std::milli>(now - tprev).count());
                        tprev = now;
                    }
                }
            } else {
                auto tprev = td0;
                for (int i = 0; i < args.tg_len; ++i) {
                    engine.forward_decode(&tok, 1, args.pp_len + i, true);
                    tok = engine.argmax_token(0);
                    auto now = std::chrono::steady_clock::now();
                    all_itls_ms.push_back(std::chrono::duration<double, std::milli>(now - tprev).count());
                    tprev = now;
                }
            }
            auto td1 = std::chrono::steady_clock::now();
            tg_rates.push_back((double)args.tg_len / std::chrono::duration<double>(td1 - td0).count());
        }
        DxgiVramSnapshot vram_end = query_vram_snapshot();
        printf("{\n"
               "  \"engine\": \"squid9070\",\n"
               "  \"arch\": \"%s\",\n"
               "  \"kv_type\": \"%s\",\n"
               "  \"load_s\": %.3f,\n"
               "  \"ctx\": %d,\n"
               "  \"pp_len\": %d,\n"
               "  \"tg_len\": %d,\n"
               "  \"reps\": %d,\n"
               "  \"pp_med_tps\": %.2f,\n"
               "  \"tg_med_tps\": %.2f,\n"
               "  \"tg_min_tps\": %.2f,\n"
               "  \"tg_max_tps\": %.2f,\n"
               "  \"itl_p50_ms\": %.3f,\n"
               "  \"itl_p95_ms\": %.3f,\n"
               "  \"weight_vram_gib\": %.3f,\n"
               "  \"runtime_vram_gib\": %.3f,\n"
               "  \"dxgi_ded_gib\": %.3f,\n"
               "  \"dxgi_shr_gib\": %.3f,\n"
               "  \"dxgi_budget_gib\": %.3f\n"
               "}\n",
               arch_name.c_str(), args.kv_type.c_str(), engine.load_time_s, args.ctx, args.pp_len, args.tg_len, args.reps,
               median_of(pp_rates), median_of(tg_rates),
               *std::min_element(tg_rates.begin(), tg_rates.end()),
               *std::max_element(tg_rates.begin(), tg_rates.end()),
               median_of(all_itls_ms), p95_of(all_itls_ms),
               engine.weight_vram_bytes() / (double)(1ULL << 30),
               engine.runtime_vram_bytes() / (double)(1ULL << 30),
               vram_end.dedicated_used / (double)(1ULL << 30),
               vram_end.shared_used / (double)(1ULL << 30),
               vram_end.dedicated_budget / (double)(1ULL << 30));
        return 0;
    }

    fprintf(stderr, "Unknown mode: %s\n", args.mode.c_str());
    return 1;
}

int main(int argc, char** argv) {
    try {
        CliArgs args = parse_args(argc, argv);

        GgufFile probe;
        probe.open(args.model);
        std::string arch = probe.get_str("general.architecture");

        if (args.mode == "tokenize") {
            BpeTokenizer tok;
            tok.load(probe);
            std::string txt = args.chat ? tok.format_chat(args.prompt, "", !args.no_think) : args.prompt;
            auto ids = tok.encode(txt);
            printf("{\"arch\":\"%s\",\"n_tokens\":%zu,\"tokens\":[", arch.c_str(), ids.size());
            for (size_t i = 0; i < ids.size(); ++i) printf("%s%d", i ? "," : "", ids[i]);
            printf("]}\n");
            return 0;
        }
        probe.close();

        if (arch == "qwen3") {
            Qwen3Engine eng;
            eng.load(args.model, args.ctx, args.vram_cap_gib);
            return run_engine(eng, "qwen3", args);
        } else if (arch == "qwen35") {
            KvCacheType kvt = KvCacheType::F16;
            if (args.kv_type == "q8_0" || args.kv_type == "q8") kvt = KvCacheType::Q8_0;
            else if (args.kv_type == "q4_0" || args.kv_type == "q4") kvt = KvCacheType::Q4_0;
            Qwen35Engine eng;
            eng.mtp_use_pre_norm = args.mtp_pre_norm;
            eng.force_decode_prefill = args.decode_prefill;
            eng.load(args.model, args.ctx, args.vram_cap_gib, args.use_mtp, kvt, args.use_mtp || args.use_lookup);
            return run_engine(eng, "qwen35", args);
        } else if (arch == "qwen35moe") {
            KvCacheType kvt = KvCacheType::F16;
            if (args.kv_type == "q8_0" || args.kv_type == "q8") kvt = KvCacheType::Q8_0;
            else if (args.kv_type == "q4_0" || args.kv_type == "q4") kvt = KvCacheType::Q4_0;
            Qwen35MoeEngine eng;
            eng.use_graph = args.use_graph;
            eng.host_embd = args.host_embd;
            eng.force_decode_prefill = args.decode_prefill;
            eng.load(args.model, args.ctx, args.vram_cap_gib, kvt, args.use_lookup);
            return run_engine(eng, "qwen35moe", args);
        } else {
            fprintf(stderr, "Unsupported architecture '%s' (supported: qwen3, qwen35, qwen35moe)\n", arch.c_str());
            return 1;
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "FATAL: %s\n", e.what());
        return 2;
    }
}
