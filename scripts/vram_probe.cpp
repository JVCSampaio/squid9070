// SQUID9070 — Windows 11 Dedicated VRAM & DXGI Budget Probe (works inside sandbox!)
#define NOMINMAX
#include <windows.h>
#include <dxgi1_4.h>
#include <cstdio>
#include <cstdint>

typedef int (*hipSetDevice_fn)(int);
typedef int (*hipMemGetInfo_fn)(size_t*, size_t*);

int main() {
    uint64_t ded_total = 0, ded_budget = 0, shr_budget = 0, ded_used = 0, shr_used = 0;
    IDXGIFactory4* fac = nullptr;
    if (SUCCEEDED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), (void**)&fac))) {
        IDXGIAdapter1* adp = nullptr;
        for (UINT i = 0; fac->EnumAdapters1(i, &adp) != DXGI_ERROR_NOT_FOUND; ++i) {
            DXGI_ADAPTER_DESC1 desc{};
            adp->GetDesc1(&desc);
            if (desc.VendorId == 0x1002) {
                ded_total = desc.DedicatedVideoMemory;
                IDXGIAdapter3* adp3 = nullptr;
                if (SUCCEEDED(adp->QueryInterface(__uuidof(IDXGIAdapter3), (void**)&adp3))) {
                    DXGI_QUERY_VIDEO_MEMORY_INFO local{}, nonlocal{};
                    adp3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local);
                    adp3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &nonlocal);
                    ded_budget = local.Budget;
                    shr_budget = nonlocal.Budget;
                    adp3->Release();
                }
                adp->Release();
                break;
            }
            adp->Release();
        }
        fac->Release();
    }
    // Load colocated ROCm 7.2 amdhip64_7.dll next to vram_probe.exe
    wchar_t exe_path[MAX_PATH];
    GetModuleFileNameW(nullptr, exe_path, MAX_PATH);
    wchar_t* slash = wcsrchr(exe_path, L'\\');
    if (slash) wcscpy(slash + 1, L"amdhip64_7.dll");
    HMODULE hip = LoadLibraryW(exe_path);
    if (hip) {
        auto fn_set = (hipSetDevice_fn)GetProcAddress(hip, "hipSetDevice");
        auto fn_mem = (hipMemGetInfo_fn)GetProcAddress(hip, "hipMemGetInfo");
        if (fn_set && fn_mem) {
            fn_set(0);
            size_t free_b = 0, tot_b = 0;
            if (fn_mem(&free_b, &tot_b) == 0 && tot_b >= free_b) {
                ded_used = (uint64_t)(tot_b - free_b);
                if (ded_total == 0) ded_total = (uint64_t)tot_b;
            }
        }
        FreeLibrary(hip);
    }
    printf("{\"dedicated_used_bytes\":%llu,\"dedicated_budget_bytes\":%llu,\"dedicated_total_bytes\":%llu,\"shared_used_bytes\":%llu,\"shared_budget_bytes\":%llu}\n",
           (unsigned long long)ded_used,
           (unsigned long long)ded_budget,
           (unsigned long long)ded_total,
           (unsigned long long)shr_used,
           (unsigned long long)shr_budget);
    return 0;
}
