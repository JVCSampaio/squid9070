# Run in an x64 Visual Studio Developer PowerShell with a shared llama.cpp build.
param(
    [Parameter(Mandatory)][string]$LlamaSource,
    [Parameter(Mandatory)][string]$LlamaBuild
)
$ErrorActionPreference = 'Stop'
$src = (Resolve-Path $LlamaSource).Path
$build = (Resolve-Path $LlamaBuild).Path
$probe = Join-Path $PSScriptRoot '..\tests\llama_parity_probe.cpp'
$bin = Join-Path $build 'bin'
$lib = Join-Path $build 'src\llama.lib'
if (!(Test-Path "$bin\llama.dll") -or !(Test-Path $lib)) {
    throw 'Expected a shared Ninja build with bin\llama.dll and src\llama.lib.'
}
& cl.exe /nologo /EHsc /std:c++17 /O2 /MD /utf-8 "/I$src\include" "/I$src\ggml\include" "$probe" "$lib" "/Fo$bin\llama_parity_probe.obj" "/Fe$bin\llama_parity_probe.exe"
if ($LASTEXITCODE -ne 0) { throw 'Parity probe compilation failed' }
Write-Output "$bin\llama_parity_probe.exe"
