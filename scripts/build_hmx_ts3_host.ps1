# Build the ts-3 HLOS host executable with the Android NDK clang.
#
# The HLOS stub is linked by directory + -lhexatrain_hmx_acc_residual (never by
# a relative Windows path) so DT_NEEDED is the bare basename
# "libhexatrain_hmx_acc_residual.so".  The stub itself is the unchanged
# build/n1host/libhexatrain_hmx_acc_residual.so.
#
# Usage:
#   pwsh -File scripts\build_hmx_ts3_host.ps1 -Stamp 0x0C2A6015 -Out build\n1host\ts3rev3\hexatrain_hmx_acc_residual_test
param(
    [Parameter(Mandatory = $true)][string]$Stamp,
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$StubDir = "build\n1host",
    [string]$Sdk = "C:\Qualcomm\Hexagon_SDK\6.6.0.0",
    [string]$Ndk = "$env:LOCALAPPDATA\Android\Sdk\ndk\27.2.12479018\toolchains\llvm\prebuilt\windows-x86_64\bin"
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root
try {
    $outPath = if ([System.IO.Path]::IsPathRooted($Out)) { $Out } else { Join-Path $Root $Out }
    $outDir = Split-Path -Parent $outPath
    New-Item -ItemType Directory -Force -Path $outDir | Out-Null
    $clang = Join-Path $Ndk "aarch64-linux-android28-clang.cmd"
    if (-not (Test-Path $clang)) { throw "NDK clang not found: $clang" }
    $stubDirAbs = if ([System.IO.Path]::IsPathRooted($StubDir)) { $StubDir } else { Join-Path $Root $StubDir }
    if (-not (Test-Path (Join-Path $stubDirAbs "libhexatrain_hmx_acc_residual.so"))) {
        throw "stub not found in $stubDirAbs"
    }
    & $clang -O2 -fPIE -pie "-DHMX_PROBE_BUILD_ID=$Stamp" `
        -I host_tests\hmx_acc_residual_rpc -I build\d8gen `
        -I "$Sdk\incs" -I "$Sdk\incs\stddef" `
        -o $outPath host_tests\hmx_acc_residual_rpc\probe_host.c `
        "-L$stubDirAbs" -lhexatrain_hmx_acc_residual `
        "-L$Sdk\ipc\fastrpc\remote\ship\android_aarch64" -lcdsprpc -lm -ldl -llog
    if ($LASTEXITCODE -ne 0) { throw "host compile failed" }
    $item = Get-Item $outPath
    $hash = (Get-FileHash $outPath -Algorithm SHA256).Hash.ToLower()
    Write-Host "built=$($item.Name) size=$($item.Length) sha256=$hash"
} finally { Pop-Location }