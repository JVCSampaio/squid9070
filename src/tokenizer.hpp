#pragma once
// SQUID9070 — Native C++20 GPT-2 Byte-Level BPE Tokenizer + Qwen3/Qwen3.5 Chat Template
#include "gguf.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace squid {

class BpeTokenizer {
public:
    int32_t bos_id = -1;
    int32_t eos_id = -1;
    int32_t im_start_id = -1;
    int32_t im_end_id = -1;
    int32_t vocab_size = 0;

    void load(const GgufFile& gguf) {
        const auto* tok_kv = gguf.get_kv("tokenizer.ggml.tokens");
        if (!tok_kv || tok_kv->str_arr.empty()) {
            throw std::runtime_error("BpeTokenizer: missing tokenizer.ggml.tokens");
        }
        id_to_piece_ = tok_kv->str_arr;
        vocab_size = (int32_t)id_to_piece_.size();
        piece_to_id_.reserve(vocab_size * 2);

        const auto* ttype_kv = gguf.get_kv("tokenizer.ggml.token_type");
        special_tokens_.clear();
        control_ids_.clear();
        for (int32_t i = 0; i < vocab_size; ++i) {
            piece_to_id_[id_to_piece_[i]] = i;
            int32_t tt = (ttype_kv && i < (int32_t)ttype_kv->i32_arr.size()) ? ttype_kv->i32_arr[i] : 1;
            if ((tt == 3 || tt == 4) && !id_to_piece_[i].empty()) {
                special_tokens_.push_back({id_to_piece_[i], i});
                if (tt == 3) control_ids_.push_back(i);
            }
        }
        // Sort special tokens longest-first for greedy matching
        std::sort(special_tokens_.begin(), special_tokens_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
        std::sort(control_ids_.begin(), control_ids_.end());

        bos_id = (int32_t)gguf.get_int("tokenizer.ggml.bos_token_id", -1);
        eos_id = (int32_t)gguf.get_int("tokenizer.ggml.eos_token_id", -1);
        if (auto it = piece_to_id_.find("<|im_start|>"); it != piece_to_id_.end()) im_start_id = it->second;
        if (auto it = piece_to_id_.find("<|im_end|>");   it != piece_to_id_.end()) im_end_id   = it->second;

        const auto* merge_kv = gguf.get_kv("tokenizer.ggml.merges");
        merge_rank_.clear();
        if (merge_kv) {
            merge_rank_.reserve(merge_kv->str_arr.size() * 2);
            for (size_t r = 0; r < merge_kv->str_arr.size(); ++r) {
                merge_rank_[merge_kv->str_arr[r]] = (int32_t)r;
            }
        }
        init_gpt2_byte_tables();
    }

    bool is_stop_token(int32_t id) const {
        return id == eos_id || (im_end_id >= 0 && id == im_end_id);
    }

    std::string decode_token(int32_t id) const {
        if (id < 0 || id >= vocab_size) return "";
        if (std::binary_search(control_ids_.begin(), control_ids_.end(), id)) return "";
        const std::string& p = id_to_piece_[id];
        for (const auto& sp : special_tokens_) {
            if (sp.second == id) return p;
        }
        return gpt2_piece_to_bytes(p);
    }

    std::string decode_raw(int32_t id) const {
        if (id < 0 || id >= vocab_size) return "";
        return id_to_piece_[id];
    }

    std::string decode(const std::vector<int32_t>& ids) const {
        std::string out;
        for (int32_t id : ids) out += decode_token(id);
        return out;
    }

    std::vector<int32_t> encode(const std::string& text) const {
        std::vector<int32_t> out;
        size_t pos = 0;
        const size_t n = text.size();
        while (pos < n) {
            // Check special token match at current pos
            bool matched_sp = false;
            for (const auto& sp : special_tokens_) {
                const std::string& s = sp.first;
                if (pos + s.size() <= n && memcmp(text.data() + pos, s.data(), s.size()) == 0) {
                    out.push_back(sp.second);
                    pos += s.size();
                    matched_sp = true;
                    break;
                }
            }
            if (matched_sp) continue;

            // Find next special token boundary
            size_t next_sp = n;
            for (const auto& sp : special_tokens_) {
                size_t f = text.find(sp.first, pos);
                if (f != std::string::npos && f < next_sp) next_sp = f;
            }
            encode_segment(text.substr(pos, next_sp - pos), out);
            pos = next_sp;
        }
        return out;
    }

    // Standard Qwen3 / Qwen3.5 ChatML template
    std::string format_chat(const std::string& user_msg, const std::string& system_msg = "", bool enable_thinking = false) const {
        std::string s;
        if (!system_msg.empty()) {
            s += "<|im_start|>system\n" + system_msg + "<|im_end|>\n";
        }
        s += "<|im_start|>user\n" + user_msg + "<|im_end|>\n<|im_start|>assistant\n";
        if (!enable_thinking) {
            s += "<think>\n\n</think>\n\n";
        }
        return s;
    }

private:
    static std::string utf8_encode(uint32_t cp) {
        std::string r;
        if (cp < 0x80) {
            r.push_back((char)cp);
        } else if (cp < 0x800) {
            r.push_back((char)(0xC0 | (cp >> 6)));
            r.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            r.push_back((char)(0xE0 | (cp >> 12)));
            r.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            r.push_back((char)(0x80 | (cp & 0x3F)));
        }
        return r;
    }

    void init_gpt2_byte_tables() {
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        int extra = 256;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? (uint32_t)b : (uint32_t)(extra++);
            std::string u = utf8_encode(cp);
            byte_to_utf8_[b] = u;
            utf8_to_byte_[u] = (uint8_t)b;
        }
    }

    std::string gpt2_piece_to_bytes(const std::string& piece) const {
        std::string out;
        out.reserve(piece.size());
        size_t i = 0;
        while (i < piece.size()) {
            uint8_t c = (uint8_t)piece[i];
            size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
            if (i + len > piece.size()) len = piece.size() - i;
            std::string ch = piece.substr(i, len);
            auto it = utf8_to_byte_.find(ch);
            if (it != utf8_to_byte_.end()) out.push_back((char)it->second);
            else out += ch;
            i += len;
        }
        return out;
    }

    // Exact Qwen2 / Qwen3 / Qwen3.5 regex pre-tokenization:
    //   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    static std::vector<std::string> pretokenize(const std::string& seg) {
        std::vector<std::string> chunks;
        size_t i = 0, n = seg.size();
        auto is_letter = [](unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c >= 0x80; };
        auto is_digit  = [](unsigned char c) { return c >= '0' && c <= '9'; };
        auto is_nl     = [](unsigned char c) { return c == '\r' || c == '\n'; };
        auto is_space  = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\v' || c == '\f'; };
        auto is_ws     = [&](unsigned char c) { return is_space(c) || is_nl(c); };
        auto is_punct  = [&](unsigned char c) { return !is_letter(c) && !is_digit(c) && !is_ws(c); };
        auto match_contraction = [&](size_t p) -> size_t {
            if (p >= n || seg[p] != '\'' || p + 1 >= n) return 0;
            auto lo = [](char ch) -> char { return (ch >= 'A' && ch <= 'Z') ? (char)(ch + 32) : ch; };
            char c1 = lo(seg[p + 1]);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
            if (p + 2 < n) {
                char c2 = lo(seg[p + 2]);
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
            }
            return 0;
        };
        while (i < n) {
            // 1. English contractions ('s, 't, 're, 've, 'm, 'll, 'd)
            if (size_t cl = match_contraction(i); cl > 0) {
                chunks.push_back(seg.substr(i, cl));
                i += cl;
                continue;
            }
            unsigned char c = (unsigned char)seg[i];
            // 2. [^\r\n\p{L}\p{N}]?\p{L}+
            if (is_letter(c)) {
                size_t j = i + 1;
                while (j < n && is_letter((unsigned char)seg[j])) ++j;
                chunks.push_back(seg.substr(i, j - i));
                i = j;
            } else if (!is_nl(c) && !is_digit(c) && i + 1 < n && is_letter((unsigned char)seg[i + 1])) {
                size_t j = i + 2;
                while (j < n && is_letter((unsigned char)seg[j])) ++j;
                chunks.push_back(seg.substr(i, j - i));
                i = j;
            // 3. \p{N} (single digit)
            } else if (is_digit(c)) {
                chunks.push_back(seg.substr(i, 1));
                ++i;
            // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
            } else if (is_punct(c) || (c == ' ' && i + 1 < n && is_punct((unsigned char)seg[i + 1]))) {
                size_t j = (c == ' ') ? (i + 2) : (i + 1);
                while (j < n && is_punct((unsigned char)seg[j])) ++j;
                while (j < n && is_nl((unsigned char)seg[j])) ++j;
                chunks.push_back(seg.substr(i, j - i));
                i = j;
            // 5. \s*[\r\n]+ | \s+(?!\S) | \s+
            } else if (is_ws(c)) {
                size_t j = i;
                size_t last_nl = std::string::npos;
                while (j < n && is_ws((unsigned char)seg[j])) {
                    if (is_nl((unsigned char)seg[j])) last_nl = j;
                    ++j;
                }
                if (last_nl != std::string::npos) {
                    chunks.push_back(seg.substr(i, last_nl + 1 - i));
                    i = last_nl + 1;
                } else {
                    if (j - i > 1 && j < n) --j; // \s+(?!\S)
                    chunks.push_back(seg.substr(i, j - i));
                    i = j;
                }
            } else {
                chunks.push_back(seg.substr(i, 1));
                ++i;
            }
        }
        return chunks;
    }

    void encode_segment(const std::string& seg, std::vector<int32_t>& out) const {
        auto chunks = pretokenize(seg);
        for (const auto& ch : chunks) {
            std::vector<std::string> syms;
            syms.reserve(ch.size());
            for (unsigned char b : ch) syms.push_back(byte_to_utf8_[b]);

            // Standard greedy BPE merge loop
            while (syms.size() >= 2) {
                int32_t best_rank = std::numeric_limits<int32_t>::max();
                size_t best_idx = std::string::npos;
                for (size_t i = 0; i + 1 < syms.size(); ++i) {
                    std::string key = syms[i] + " " + syms[i + 1];
                    auto it = merge_rank_.find(key);
                    if (it != merge_rank_.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_idx = i;
                    }
                }
                if (best_idx == std::string::npos) break;
                syms[best_idx] += syms[best_idx + 1];
                syms.erase(syms.begin() + (ptrdiff_t)(best_idx + 1));
            }
            for (const auto& s : syms) {
                auto it = piece_to_id_.find(s);
                if (it != piece_to_id_.end()) {
                    out.push_back(it->second);
                } else {
                    // Fallback byte-by-byte
                    for (unsigned char b : s) {
                        auto bi = piece_to_id_.find(byte_to_utf8_[b]);
                        if (bi != piece_to_id_.end()) out.push_back(bi->second);
                    }
                }
            }
        }
    }

    std::vector<std::string> id_to_piece_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<std::string, int32_t> merge_rank_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_;
    std::vector<int32_t> control_ids_;
    std::string byte_to_utf8_[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte_;
};

} // namespace squid
