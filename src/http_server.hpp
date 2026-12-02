#pragma once
// SQUID9070 — Zero-Dependency Native Windows WinSock2 OpenAI-Compatible HTTP/1.1 + SSE Server
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>

#include "engine_qwen3.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace squid {

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8]; snprintf(buf, sizeof(buf), "\\u%04x", c); out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

// Minimal safe JSON extractors for OpenAI /v1/chat/completions payloads
inline bool json_find_bool(const std::string& body, const std::string& key, bool def) {
    std::string pat = "\"" + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return def;
    p = body.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    while (++p < body.size() && (body[p] == ' ' || body[p] == '\t' || body[p] == '\n' || body[p] == '\r')) {}
    if (body.compare(p, 4, "true") == 0) return true;
    if (body.compare(p, 5, "false") == 0) return false;
    return def;
}

inline double json_find_num(const std::string& body, const std::string& key, double def) {
    std::string pat = "\"" + key + "\"";
    size_t p = body.find(pat);
    if (p == std::string::npos) return def;
    p = body.find(':', p + pat.size());
    if (p == std::string::npos) return def;
    while (++p < body.size() && (body[p] == ' ' || body[p] == '\t' || body[p] == '\n' || body[p] == '\r')) {}
    try { return std::stod(body.substr(p)); } catch (...) { return def; }
}

inline std::string json_unescape_at(const std::string& s, size_t open_quote, size_t& end_quote) {
    std::string out;
    size_t i = open_quote + 1;
    while (i < s.size()) {
        char c = s[i++];
        if (c == '\"') { end_quote = i - 1; return out; }
        if (c == '\\' && i < s.size()) {
            char e = s[i++];
            switch (e) {
                case '\"': out.push_back('\"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/');  break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                default:   out.push_back(e);    break;
            }
        } else {
            out.push_back(c);
        }
    }
    end_quote = s.size();
    return out;
}

inline std::string extract_chat_prompt(const std::string& body, const BpeTokenizer& tok, bool enable_thinking) {
    // Parse "messages": [ {"role": "...", "content": "..."}, ... ]
    std::string out;
    size_t mpos = body.find("\"messages\"");
    if (mpos == std::string::npos) {
        // Fallback: check "prompt"
        size_t ppos = body.find("\"prompt\"");
        if (ppos != std::string::npos) {
            size_t q = body.find('\"', body.find(':', ppos + 8));
            if (q != std::string::npos) { size_t eq = 0; return json_unescape_at(body, q, eq); }
        }
        return "";
    }
    size_t pos = mpos;
    bool any = false;
    while (true) {
        size_t rpos = body.find("\"role\"", pos);
        if (rpos == std::string::npos) break;
        size_t rq = body.find('\"', body.find(':', rpos + 6));
        if (rq == std::string::npos) break;
        size_t req = 0;
        std::string role = json_unescape_at(body, rq, req);
        size_t cpos = body.find("\"content\"", req);
        if (cpos == std::string::npos) break;
        size_t cq = body.find('\"', body.find(':', cpos + 9));
        if (cq == std::string::npos) break;
        size_t ceq = 0;
        std::string content = json_unescape_at(body, cq, ceq);
        out += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
        any = true;
        pos = ceq + 1;
    }
    if (any) {
        out += "<|im_start|>assistant\n";
        if (!enable_thinking) out += "<think>\n\n</think>\n\n";
    }
    return out;
}

class HttpServer {
public:
    static inline std::atomic<bool> stop_flag{false};

    static void send_all(SOCKET s, const std::string& data) {
        size_t sent = 0;
        while (sent < data.size()) {
            int n = send(s, data.data() + sent, (int)(data.size() - sent), 0);
            if (n <= 0) break;
            sent += (size_t)n;
        }
    }

    template <typename Engine>
    static void serve(Engine& engine, const std::string& model_id, const std::string& host, int port, bool use_lookup) {
        WSADATA wsa{};
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) throw std::runtime_error("WSAStartup failed");

        SOCKET srv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (srv == INVALID_SOCKET) { WSACleanup(); throw std::runtime_error("socket() failed"); }
        int opt = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, (const char*)&opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)port);
        inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
        if (bind(srv, (sockaddr*)&addr, sizeof(addr)) != 0) {
            closesocket(srv); WSACleanup();
            throw std::runtime_error("bind() failed on " + host + ":" + std::to_string(port));
        }
        listen(srv, 16);
        printf("SQUID9070 OpenAI HTTP/SSE Server listening on http://%s:%d (model=%s, lookup=%s)\n",
               host.c_str(), port, model_id.c_str(), use_lookup ? "on" : "off");
        fflush(stdout);

        // Simple prefix cache (remembers last token sequence so warm turns skip prefill!)
        std::vector<int32_t> cached_tokens;

        while (!stop_flag.load()) {
            SOCKET cli = accept(srv, nullptr, nullptr);
            if (cli == INVALID_SOCKET) continue;
            handle_client(cli, engine, model_id, use_lookup, cached_tokens);
            closesocket(cli);
        }
        closesocket(srv);
        WSACleanup();
    }

private:
    template <typename Engine>
    static void handle_client(SOCKET cli, Engine& engine, const std::string& model_id, bool use_lookup, std::vector<int32_t>& cached_tokens) {
        std::string req;
        char buf[8192];
        size_t header_end = std::string::npos;
        size_t content_len = 0;
        while (true) {
            int n = recv(cli, buf, sizeof(buf), 0);
            if (n <= 0) break;
            req.append(buf, (size_t)n);
            if (header_end == std::string::npos) {
                header_end = req.find("\r\n\r\n");
                if (header_end != std::string::npos) {
                    size_t cl = req.find("Content-Length:");
                    if (cl == std::string::npos) cl = req.find("content-length:");
                    if (cl != std::string::npos && cl < header_end) {
                        content_len = (size_t)strtoull(req.c_str() + cl + 15, nullptr, 10);
                    }
                }
            }
            if (header_end != std::string::npos && req.size() >= header_end + 4 + content_len) break;
        }
        if (header_end == std::string::npos) return;

        std::string first_line = req.substr(0, req.find("\r\n"));
        std::string body = req.substr(header_end + 4, content_len);

        if (first_line.find("GET /health") == 0) {
            send_all(cli, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{\"status\":\"ok\"}");
            return;
        }
        if (first_line.find("GET /v1/models") == 0) {
            std::string js = "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(model_id) + "\",\"object\":\"model\"}]}";
            send_all(cli, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n" + js);
            return;
        }
        if (first_line.find("POST /v1/chat/completions") == 0) {
            bool stream = json_find_bool(body, "stream", false);
            bool enable_thinking = json_find_bool(body, "enable_thinking", false);
            int max_tokens = (int)json_find_num(body, "max_tokens", 256);
            float temp = (float)json_find_num(body, "temperature", 0.0);
            float top_p = (float)json_find_num(body, "top_p", 0.95);
            uint32_t seed = (uint32_t)json_find_num(body, "seed", 42);

            std::string formatted = extract_chat_prompt(body, engine.tokenizer, enable_thinking);
            std::vector<int32_t> prompt_ids = engine.tokenizer.encode(formatted);
            if (prompt_ids.empty()) prompt_ids.push_back(engine.tokenizer.bos_id >= 0 ? engine.tokenizer.bos_id : 0);
            if ((int)prompt_ids.size() >= engine.cfg.max_ctx - 4) {
                send_all(cli, "HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n{\"error\":\"prompt exceeds context\"}");
                return;
            }

            // Compute shared prefix length with cached KV!
            int common = 0;
            while (common < (int)prompt_ids.size() - 1 && common < (int)cached_tokens.size() &&
                   prompt_ids[common] == cached_tokens[common]) {
                ++common;
            }
            std::vector<int32_t> to_prefill(prompt_ids.begin() + common, prompt_ids.end());

            auto t_pp0 = std::chrono::steady_clock::now();
            engine.prefill(to_prefill, common);
            std::mt19937 rng(seed);
            int32_t next_tok = engine.sample_token(temp, top_p, rng, 0);
            auto t_pp1 = std::chrono::steady_clock::now();
            double pp_ms = std::chrono::duration<double, std::milli>(t_pp1 - t_pp0).count();

            cached_tokens = prompt_ids;
            int pos = (int)prompt_ids.size();

            PromptLookupIndex lookup;
            lookup.reset();
            for (int32_t t : prompt_ids) lookup.push(t);

            if (stream) {
                send_all(cli, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
            }

            std::string full_text;
            int generated = 0;
            auto t_gen0 = std::chrono::steady_clock::now();

            auto emit_tok = [&](int32_t tok) {
                std::string piece = engine.tokenizer.decode_token(tok);
                ++generated;
                if (stream) {
                    if (!piece.empty()) {
                        std::string ev = "data: {\"id\":\"squid\",\"object\":\"chat.completion.chunk\",\"model\":\"" +
                            json_escape(model_id) + "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" +
                            json_escape(piece) + "\"},\"finish_reason\":null}]}\n\n";
                        send_all(cli, ev);
                    }
                } else {
                    full_text += piece;
                }
            };

            while (generated < max_tokens && pos < engine.cfg.max_ctx - 8) {
                if (engine.tokenizer.is_stop_token(next_tok)) break;
                emit_tok(next_tok);
                cached_tokens.push_back(next_tok);
                lookup.push(next_tok);
                if (generated >= max_tokens) break;

                // Optional O(1) Prompt-Lookup speculative verify (only for greedy temp==0 to guarantee exact parity!)
                int32_t drafts[7];
                int k_draft = (use_lookup && temp <= 0.0f) ? lookup.draft(drafts, std::min(7, max_tokens - generated - 1)) : 0;
                if (k_draft >= 3) {
                    int B = (k_draft >= 7) ? 8 : 4;
                    int32_t batch_in[8];
                    batch_in[0] = next_tok;
                    for (int k = 0; k < B - 1; ++k) batch_in[k + 1] = drafts[k];
                    engine.forward_decode(batch_in, B, pos, true);
                    int n_acc = 0;
                    int32_t corr = 0;
                    for (int k = 0; k < B; ++k) {
                        int32_t pred = engine.argmax_token(k);
                        if (k < B - 1 && pred == drafts[k]) {
                            ++n_acc;
                        } else {
                            corr = pred;
                            break;
                        }
                    }
                    // Emit accepted draft tokens + bonus/correction token
                    pos += 1;
                    bool stopped = false;
                    for (int a = 0; a < n_acc && generated < max_tokens; ++a) {
                        int32_t dt = drafts[a];
                        if (engine.tokenizer.is_stop_token(dt)) { stopped = true; break; }
                        emit_tok(dt);
                        cached_tokens.push_back(dt);
                        lookup.push(dt);
                        pos += 1;
                    }
                    if (stopped) break;
                    next_tok = corr;
                } else {
                    engine.forward_decode(&next_tok, 1, pos, true);
                    pos += 1;
                    next_tok = engine.sample_token(temp, top_p, rng, 0);
                }
            }
            auto t_gen1 = std::chrono::steady_clock::now();
            double gen_s = std::max(std::chrono::duration<double>(t_gen1 - t_gen0).count(), 1e-6);
            double dec_tps = (generated > 1) ? ((generated - 1) / gen_s) : 0.0;
            double pp_tps = (pp_ms > 0.0) ? ((double)to_prefill.size() / (pp_ms / 1000.0)) : 0.0;

            if (stream) {
                char tail[1024];
                snprintf(tail, sizeof(tail),
                    "data: {\"id\":\"squid\",\"object\":\"chat.completion.chunk\",\"model\":\"%s\","
                    "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],"
                    "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},"
                    "\"timings\":{\"prompt_n\":%d,\"cache_n\":%d,\"predicted_n\":%d,\"prompt_per_second\":%.2f,\"predicted_per_second\":%.2f}}\n\n"
                    "data: [DONE]\n\n",
                    json_escape(model_id).c_str(), (int)prompt_ids.size(), generated, (int)prompt_ids.size() + generated,
                    (int)to_prefill.size(), common, generated, pp_tps, dec_tps);
                send_all(cli, tail);
            } else {
                std::ostringstream oss;
                oss << "{\"id\":\"squid\",\"object\":\"chat.completion\",\"model\":\"" << json_escape(model_id)
                    << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                    << json_escape(full_text) << "\"},\"finish_reason\":\"stop\"}],"
                    << "\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
                    << ",\"completion_tokens\":" << generated
                    << ",\"total_tokens\":" << (prompt_ids.size() + generated) << "}}";
                std::string resp = oss.str();
                send_all(cli, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n" + resp);
            }
            return;
        }
        send_all(cli, "HTTP/1.1 404 Not Found\r\nConnection: close\r\n\r\n{\"error\":\"not found\"}");
    }
};

} // namespace squid
