#pragma once
// SQUID9070 — Static Zero-Fragmentation GPU VRAM Arena + DXGI Dedicated/Shared Residency Verifier
#define NOMINMAX
#include <windows.h>
#include <dxgi1_4.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#define SQUID_HIP_CHECK(call) do { \
    hipError_t _e = (call); \
    if (_e != hipSuccess) { \
        char _buf[512]; \
        snprintf(_buf, sizeof(_buf), "HIP error %d (%s) at %s:%d", (int)_e, hipGetErrorString(_e), __FILE__, __LINE__); \
        throw std::runtime_error(_buf); \
    } \
} while (0)

namespace squid {

struct DxgiVramSnapshot {
    uint64_t dedicated_used   = 0;
    uint64_t dedicated_budget = 0;
    uint64_t dedicated_total  = 0;
    uint64_t shared_used      = 0;
    uint64_t shared_budget    = 0;
    uint64_t hip_free         = 0;
    uint64_t hip_total        = 0;
};

inline DxgiVramSnapshot query_vram_snapshot() {
    DxgiVramSnapshot s{};
    IDXGIFactory4* fac = nullptr;
    if (SUCCEEDED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), (void**)&fac))) {
        IDXGIAdapter1* adp = nullptr;
        for (UINT i = 0; fac->EnumAdapters1(i, &adp) != DXGI_ERROR_NOT_FOUND; ++i) {
            DXGI_ADAPTER_DESC1 desc{};
            adp->GetDesc1(&desc);
            if (desc.VendorId == 0x1002) {
                s.dedicated_total = desc.DedicatedVideoMemory;
                IDXGIAdapter3* adp3 = nullptr;
                if (SUCCEEDED(adp->QueryInterface(__uuidof(IDXGIAdapter3), (void**)&adp3))) {
                    DXGI_QUERY_VIDEO_MEMORY_INFO local{}, nonlocal{};
                    adp3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local);
                    adp3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &nonlocal);
                    s.dedicated_used   = local.CurrentUsage;
                    s.dedicated_budget = local.Budget;
                    s.shared_used      = nonlocal.CurrentUsage;
                    s.shared_budget    = nonlocal.Budget;
                    adp3->Release();
                }
                adp->Release();
                break;
            }
            adp->Release();
        }
        fac->Release();
    }
    size_t f = 0, t = 0;
    if (hipMemGetInfo(&f, &t) == hipSuccess) {
        s.hip_free  = (uint64_t)f;
        s.hip_total = (uint64_t)t;
    }
    return s;
}

// Two-pass static GPU bump arena (inspired by squid5090's VRAMArena):
// Pass 1 (dry-run): measure exact total aligned bytes across all weights / KV / runtime buffers.
// Pass 2 (commit):  single hipMalloc + zero-overhead aligned bump sub-allocations + assert_exact_fill().
class VramArena {
public:
    explicit VramArena(std::string name) : name_(std::move(name)) {}
    ~VramArena() { release(); }
    VramArena(const VramArena&) = delete;
    VramArena& operator=(const VramArena&) = delete;

    void reset_measure() {
        measuring_ = true;
        offset_ = 0;
    }

    void commit(size_t max_budget_bytes = 0) {
        size_t need = align_up(offset_, 256);
        if (max_budget_bytes > 0 && need > max_budget_bytes) {
            char buf[256];
            snprintf(buf, sizeof(buf), "VramArena[%s]: requested %.3f GiB exceeds cap %.3f GiB",
                     name_.c_str(), need / (double)(1ULL << 30), max_budget_bytes / (double)(1ULL << 30));
            throw std::runtime_error(buf);
        }
        release();
        capacity_ = need;
        if (capacity_ > 0) {
            SQUID_HIP_CHECK(hipMalloc(&base_, capacity_));
            SQUID_HIP_CHECK(hipMemset(base_, 0, capacity_));
        }
        measuring_ = false;
        offset_ = 0;
    }

    template <typename T = void>
    T* alloc(size_t bytes, size_t align = 256) {
        size_t aligned = align_up(offset_, align);
        size_t end = aligned + bytes;
        if (measuring_) {
            offset_ = end;
            return nullptr;
        }
        if (end > capacity_) {
            char buf[256];
            snprintf(buf, sizeof(buf), "VramArena[%s]: overflow %zu > %zu", name_.c_str(), end, capacity_);
            throw std::runtime_error(buf);
        }
        offset_ = end;
        return reinterpret_cast<T*>(static_cast<uint8_t*>(base_) + aligned);
    }

    void assert_exact_fill() const {
        if (!measuring_ && align_up(offset_, 256) != capacity_) {
            char buf[256];
            snprintf(buf, sizeof(buf), "VramArena[%s]: fill mismatch used=%zu cap=%zu",
                     name_.c_str(), align_up(offset_, 256), capacity_);
            throw std::runtime_error(buf);
        }
    }

    void release() {
        if (base_) { (void)hipFree(base_); base_ = nullptr; }
        capacity_ = 0;
        offset_ = 0;
    }

    size_t used_bytes() const { return offset_; }
    size_t capacity_bytes() const { return capacity_; }
    bool is_measuring() const { return measuring_; }

private:
    static size_t align_up(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }
    std::string name_;
    void* base_ = nullptr;
    size_t capacity_ = 0;
    size_t offset_ = 0;
    bool measuring_ = true;
};

} // namespace squid
