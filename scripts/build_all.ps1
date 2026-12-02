# SQUID9070 — Reproducible Native Windows Build Script (ROCm 7.2 / gfx1201)
# Automatically resolves Windows 8.3 short paths so workspaces containing spaces or ';' build cleanly.
param(
    [switch]$RebuildGgmlHip,
    [switch]$CheckIsa,
    [string]$RocmPath = $(if ($env:ROCM_PATH) { $env:ROCM_PATH } else { "C:\Program Files\AMD\ROCm\7.2" })
)

$ErrorActionPreference = "Stop"

# Resolve 8.3 short paths to avoid ';' DLL-path and CMake list issues on Windows
$fso = New-Object -ComObject Scripting.FileSystemObject
if (-not (Test-Path $RocmPath)) {
    throw "ROCm SDK not found at '$RocmPath'. Set -RocmPath or ROCM_PATH to your ROCm 7.2 installation."
}
$ROCM = $fso.GetFolder((Resolve-Path $RocmPath).Path).ShortPath
$HIPCC = "$ROCM\bin\hipcc.exe"
$ROOT = $fso.GetFolder((Resolve-Path "$PSScriptRoot\..").Path).ShortPath

$CMAKE = if ($env:CMAKE_EXE) { $env:CMAKE_EXE } else { "cmake" }
if ($env:NINJA_DIR) { $env:PATH = "$env:NINJA_DIR;" + $env:PATH }
$env:PATH = "$ROCM\bin;" + $env:PATH

New-Item -ItemType Directory -Force -Path "$ROOT\bin" | Out-Null
Write-Host "[SQUID9070] Root=$ROOT  ROCm=$ROCM"

if ($CheckIsa) {
    Write-Host "[1/4] Checking gfx1201 ISA scratch spills..."
    & $HIPCC --offload-arch=gfx1201 -O3 -std=c++20 -S "$ROOT\kernels\hip\qwen3_kernels.hip" -o "$ROOT\tmp_q3.s"; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $HIPCC --offload-arch=gfx1201 -O3 -std=c++20 -S "$ROOT\kernels\hip\qwen35_kernels.hip" -o "$ROOT\tmp_q35.s"; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $HIPCC --offload-arch=gfx1201 -O3 -std=c++20 -S "$ROOT\kernels\hip\qwen35moe_kernels.hip" -o "$ROOT\tmp_q35moe.s"; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    python -c "
for p in [r'$ROOT\tmp_q3.s', r'$ROOT\tmp_q35.s', r'$ROOT\tmp_q35moe.s']:
    s = open(p).read()
    sp = [l.strip() for l in s.splitlines() if 'private_segment_fixed_size' in l and not l.strip().endswith(' 0')]
    print(p, 'spills:', len(sp), sp[:3])
    assert len(sp) == 0, f'VGPR scratch spill in {p}!'
"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Remove-Item "$ROOT\tmp_q3.s", "$ROOT\tmp_q35.s", "$ROOT\tmp_q35moe.s" -ErrorAction SilentlyContinue
}

Write-Host "[2/4] Compiling native gfx1201 kernels & squid9070.exe..."
& $HIPCC --offload-arch=gfx1201 -O3 -std=c++20 -c "$ROOT\kernels\hip\qwen3_kernels.hip" -o "$ROOT\build_q3.obj"; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $HIPCC --offload-arch=gfx1201 -O3 -std=c++20 -c "$ROOT\kernels\hip\qwen35_kernels.hip" -o "$ROOT\build_q35.obj"; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $HIPCC --offload-arch=gfx1201 -O3 -std=c++20 -c "$ROOT\kernels\hip\qwen35moe_kernels.hip" -o "$ROOT\build_q35moe.obj"; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $HIPCC --offload-arch=gfx1201 -O3 -std=c++20 "-I$ROCM\include" "-I$ROOT\src" -c "$ROOT\src\main.cpp" -o "$ROOT\build_main.obj"; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $HIPCC --offload-arch=gfx1201 "$ROOT\build_main.obj" "$ROOT\build_q3.obj" "$ROOT\build_q35.obj" "$ROOT\build_q35moe.obj" "-L$ROCM\lib" -lrocblas -ldxgi -lws2_32 -o "$ROOT\bin\squid9070.exe"; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[3/4] Compiling DXGI vram_probe.exe..."
& $HIPCC -O3 -std=c++20 "-I$ROCM\include" "$ROOT\scripts\vram_probe.cpp" -ldxgi -o "$ROOT\bin\vram_probe.exe"; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($RebuildGgmlHip -and (Test-Path "$ROOT\build-ggml-hip\build.ninja")) {
    Write-Host "[4/4] Rebuilding patched ggml-hip.dll (Levers D1+D3)..."
    & $CMAKE --build "$ROOT\build-ggml-hip" --target ggml-hip --config Release; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Copy-Item "$ROOT\build-ggml-hip\bin\ggml-hip.dll" "$ROOT\bin-llama-hip-opt\ggml-hip.dll" -Force
}

Write-Host "[SQUID9070] Build complete -> $ROOT\bin\squid9070.exe"
