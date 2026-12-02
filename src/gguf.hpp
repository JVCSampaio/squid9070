#pragma once
// SQUID9070 — Zero-Dependency Windows Memory-Mapped GGUF v2/v3 Reader (Read-Only)
#define NOMINMAX
#include <windows.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace squid {

enum class GgmlType : uint32_t {
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3,
    Q5_0 = 6, Q5_1 = 7, Q8_0 = 8, Q8_1 = 9,
    Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, Q8_K = 15,
    IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19,
    IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23,
    I8 = 24, I16 = 25, I32 = 26, I64 = 27, F64 = 28,
    IQ1_M = 29, BF16 = 30, TQ1_0 = 34, TQ2_0 = 35, MXFP4 = 39, NVFP4 = 40
};

inline void ggml_type_info(GgmlType t, uint32_t& block_size, uint32_t& type_bytes) {
    switch (t) {
        case GgmlType::F32:     block_size = 1;   type_bytes = 4;   return;
        case GgmlType::F16:     block_size = 1;   type_bytes = 2;   return;
        case GgmlType::BF16:    block_size = 1;   type_bytes = 2;   return;
        case GgmlType::Q4_0:    block_size = 32;  type_bytes = 18;  return;
        case GgmlType::Q4_1:    block_size = 32;  type_bytes = 20;  return;
        case GgmlType::Q5_0:    block_size = 32;  type_bytes = 22;  return;
        case GgmlType::Q5_1:    block_size = 32;  type_bytes = 24;  return;
        case GgmlType::Q8_0:    block_size = 32;  type_bytes = 34;  return;
        case GgmlType::Q8_1:    block_size = 32;  type_bytes = 36;  return;
        case GgmlType::Q2_K:    block_size = 256; type_bytes = 84;  return;
        case GgmlType::Q3_K:    block_size = 256; type_bytes = 110; return;
        case GgmlType::Q4_K:    block_size = 256; type_bytes = 144; return;
        case GgmlType::Q5_K:    block_size = 256; type_bytes = 176; return;
        case GgmlType::Q6_K:    block_size = 256; type_bytes = 210; return;
        case GgmlType::Q8_K:    block_size = 256; type_bytes = 292; return;
        case GgmlType::IQ2_XXS: block_size = 256; type_bytes = 66;  return;
        case GgmlType::IQ2_XS:  block_size = 256; type_bytes = 74;  return;
        case GgmlType::IQ3_XXS: block_size = 256; type_bytes = 98;  return;
        case GgmlType::IQ1_S:   block_size = 256; type_bytes = 50;  return;
        case GgmlType::IQ4_NL:  block_size = 32;  type_bytes = 18;  return;
        case GgmlType::IQ3_S:   block_size = 256; type_bytes = 110; return;
        case GgmlType::IQ2_S:   block_size = 256; type_bytes = 82;  return;
        case GgmlType::IQ4_XS:  block_size = 256; type_bytes = 136; return;
        case GgmlType::IQ1_M:   block_size = 256; type_bytes = 56;  return;
        default:                block_size = 1;   type_bytes = 1;   return;
    }
}

inline const char* ggml_type_name(GgmlType t) {
    switch (t) {
        case GgmlType::F32: return "F32"; case GgmlType::F16: return "F16"; case GgmlType::BF16: return "BF16";
        case GgmlType::Q4_0: return "Q4_0"; case GgmlType::Q8_0: return "Q8_0";
        case GgmlType::Q2_K: return "Q2_K"; case GgmlType::Q3_K: return "Q3_K";
        case GgmlType::Q4_K: return "Q4_K"; case GgmlType::Q5_K: return "Q5_K"; case GgmlType::Q6_K: return "Q6_K";
        case GgmlType::IQ1_M: return "IQ1_M"; case GgmlType::IQ2_XXS: return "IQ2_XXS"; case GgmlType::IQ2_XS: return "IQ2_XS";
        case GgmlType::IQ2_S: return "IQ2_S"; case GgmlType::IQ3_XXS: return "IQ3_XXS"; case GgmlType::IQ3_S: return "IQ3_S";
        case GgmlType::IQ4_XS: return "IQ4_XS"; case GgmlType::IQ4_NL: return "IQ4_NL";
        default: return "UNKNOWN";
    }
}

struct GgufTensorInfo {
    std::string name;
    uint32_t ndims = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
    GgmlType type = GgmlType::F32;
    uint64_t offset = 0;       // relative to data_offset
    uint64_t n_elements = 0;
    uint64_t n_bytes = 0;
    const uint8_t* data = nullptr;
};

struct GgufMetaVal {
    uint32_t vtype = 0;
    uint64_t u64 = 0;
    int64_t  i64 = 0;
    double   f64 = 0.0;
    bool     b   = false;
    std::string str;
    std::vector<int64_t> i64_arr;
    std::vector<std::string> str_arr;
    std::vector<int32_t> i32_arr;
    std::vector<bool> bool_arr;
};

class GgufFile {
public:
    GgufFile() = default;
    ~GgufFile() { close(); }
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    void open(const std::string& path) {
        close();
        path_ = path;
        h_file_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h_file_ == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("GgufFile: failed to open " + path);
        }
        LARGE_INTEGER sz{};
        if (!GetFileSizeEx(h_file_, &sz) || sz.QuadPart <= 24) {
            close();
            throw std::runtime_error("GgufFile: invalid file size for " + path);
        }
        file_size_ = (size_t)sz.QuadPart;
        h_map_ = CreateFileMappingA(h_file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!h_map_) {
            close();
            throw std::runtime_error("GgufFile: CreateFileMappingA failed");
        }
        base_ = (const uint8_t*)MapViewOfFile(h_map_, FILE_MAP_READ, 0, 0, 0);
        if (!base_) {
            close();
            throw std::runtime_error("GgufFile: MapViewOfFile failed");
        }
        parse();
    }

    void close() {
        if (base_) { UnmapViewOfFile(base_); base_ = nullptr; }
        if (h_map_) { CloseHandle(h_map_); h_map_ = nullptr; }
        if (h_file_ != INVALID_HANDLE_VALUE) { CloseHandle(h_file_); h_file_ = INVALID_HANDLE_VALUE; }
    }

    const GgufTensorInfo* find_tensor(const std::string& name) const {
        auto it = tensor_map_.find(name);
        return it == tensor_map_.end() ? nullptr : &tensors_[it->second];
    }

    const GgufTensorInfo& require_tensor(const std::string& name) const {
        const auto* t = find_tensor(name);
        if (!t) throw std::runtime_error("GgufFile: missing required tensor: " + name);
        return *t;
    }

    bool has_kv(const std::string& k) const { return kv_.find(k) != kv_.end(); }

    std::string get_str(const std::string& k, const std::string& def = "") const {
        auto it = kv_.find(k);
        return it == kv_.end() ? def : it->second.str;
    }
    int64_t get_int(const std::string& k, int64_t def = 0) const {
        auto it = kv_.find(k);
        if (it == kv_.end()) return def;
        const auto& v = it->second;
        if (v.vtype == 0 || v.vtype == 2 || v.vtype == 4 || v.vtype == 10) return (int64_t)v.u64;
        if (v.vtype == 1 || v.vtype == 3 || v.vtype == 5 || v.vtype == 11) return v.i64;
        if (v.vtype == 7) return v.b ? 1 : 0;
        return def;
    }
    double get_float(const std::string& k, double def = 0.0) const {
        auto it = kv_.find(k);
        if (it == kv_.end()) return def;
        if (it->second.vtype == 6 || it->second.vtype == 12) return it->second.f64;
        return (double)get_int(k, (int64_t)def);
    }
    const GgufMetaVal* get_kv(const std::string& k) const {
        auto it = kv_.find(k);
        return it == kv_.end() ? nullptr : &it->second;
    }

    const std::vector<GgufTensorInfo>& tensors() const { return tensors_; }
    size_t file_size() const { return file_size_; }
    size_t data_offset() const { return data_offset_; }

private:
    template <typename T>
    T read_pod(size_t& pos) {
        if (pos + sizeof(T) > file_size_) throw std::runtime_error("GgufFile: unexpected EOF");
        T v;
        memcpy(&v, base_ + pos, sizeof(T));
        pos += sizeof(T);
        return v;
    }

    std::string read_str(size_t& pos) {
        uint64_t len = read_pod<uint64_t>(pos);
        if (pos + len > file_size_) throw std::runtime_error("GgufFile: string EOF");
        std::string s((const char*)(base_ + pos), (size_t)len);
        pos += (size_t)len;
        return s;
    }

    GgufMetaVal read_val(size_t& pos, uint32_t vtype, const std::string& key) {
        GgufMetaVal mv;
        mv.vtype = vtype;
        switch (vtype) {
            case 0:  mv.u64 = read_pod<uint8_t>(pos);  break;
            case 1:  mv.i64 = read_pod<int8_t>(pos);   break;
            case 2:  mv.u64 = read_pod<uint16_t>(pos); break;
            case 3:  mv.i64 = read_pod<int16_t>(pos);  break;
            case 4:  mv.u64 = read_pod<uint32_t>(pos); break;
            case 5:  mv.i64 = read_pod<int32_t>(pos);  break;
            case 6:  mv.f64 = read_pod<float>(pos);    break;
            case 7:  mv.b   = read_pod<uint8_t>(pos) != 0; break;
            case 8:  mv.str = read_str(pos);           break;
            case 10: mv.u64 = read_pod<uint64_t>(pos); break;
            case 11: mv.i64 = read_pod<int64_t>(pos);  break;
            case 12: mv.f64 = read_pod<double>(pos);   break;
            case 9: { // ARRAY
                uint32_t etype = read_pod<uint32_t>(pos);
                uint64_t cnt   = read_pod<uint64_t>(pos);
                bool load_tokens = (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges" || key == "tokenizer.ggml.token_type");
                bool load_small  = (cnt <= 128);
                if (etype == 8) {
                    if (load_tokens || load_small) {
                        mv.str_arr.reserve((size_t)cnt);
                        for (uint64_t i = 0; i < cnt; ++i) mv.str_arr.push_back(read_str(pos));
                    } else {
                        for (uint64_t i = 0; i < cnt; ++i) {
                            uint64_t slen = read_pod<uint64_t>(pos);
                            pos += (size_t)slen;
                        }
                    }
                } else {
                    static const size_t sz_tbl[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
                    size_t esz = (etype < 13) ? sz_tbl[etype] : 0;
                    if (esz == 0) throw std::runtime_error("GgufFile: unsupported array elem type");
                    if ((load_tokens || load_small) && (etype == 4 || etype == 5)) {
                        mv.i32_arr.resize((size_t)cnt);
                        memcpy(mv.i32_arr.data(), base_ + pos, (size_t)cnt * 4);
                    } else if (load_small && etype == 7) {
                        mv.bool_arr.resize((size_t)cnt);
                        for (uint64_t i = 0; i < cnt; ++i) mv.bool_arr[i] = base_[pos + i] != 0;
                    }
                    pos += (size_t)cnt * esz;
                }
                break;
            }
            default:
                throw std::runtime_error("GgufFile: unsupported value type " + std::to_string(vtype));
        }
        return mv;
    }

    void parse() {
        size_t pos = 0;
        if (memcmp(base_, "GGUF", 4) != 0) throw std::runtime_error("GgufFile: bad magic");
        pos = 4;
        uint32_t ver       = read_pod<uint32_t>(pos);
        uint64_t n_tensors = read_pod<uint64_t>(pos);
        uint64_t n_kv      = read_pod<uint64_t>(pos);
        if (ver < 2 || ver > 3) throw std::runtime_error("GgufFile: unsupported version");

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k = read_str(pos);
            uint32_t vt   = read_pod<uint32_t>(pos);
            kv_[k] = read_val(pos, vt, k);
        }

        uint64_t align = (uint64_t)get_int("general.alignment", 32);
        if (align == 0) align = 32;

        tensors_.resize((size_t)n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            auto& t = tensors_[i];
            t.name  = read_str(pos);
            t.ndims = read_pod<uint32_t>(pos);
            t.n_elements = 1;
            for (uint32_t d = 0; d < t.ndims; ++d) {
                uint64_t dim = read_pod<uint64_t>(pos);
                if (d < 4) t.dims[d] = dim;
                t.n_elements *= dim;
            }
            t.type   = (GgmlType)read_pod<uint32_t>(pos);
            t.offset = read_pod<uint64_t>(pos);
            uint32_t bs = 1, tb = 1;
            ggml_type_info(t.type, bs, tb);
            t.n_bytes = (t.n_elements / bs) * tb;
            tensor_map_[t.name] = (size_t)i;
        }

        data_offset_ = (size_t)((pos + align - 1) / align * align);
        for (auto& t : tensors_) {
            if (data_offset_ + t.offset + t.n_bytes > file_size_) {
                throw std::runtime_error("GgufFile: tensor out of bounds: " + t.name);
            }
            t.data = base_ + data_offset_ + t.offset;
        }
    }

    std::string path_;
    HANDLE h_file_ = INVALID_HANDLE_VALUE;
    HANDLE h_map_  = nullptr;
    const uint8_t* base_ = nullptr;
    size_t file_size_ = 0;
    size_t data_offset_ = 0;
    std::unordered_map<std::string, GgufMetaVal> kv_;
    std::vector<GgufTensorInfo> tensors_;
    std::unordered_map<std::string, size_t> tensor_map_;
};

} // namespace squid
