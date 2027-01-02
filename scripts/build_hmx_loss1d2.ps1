# Reproducible registered build recipe for loss1d-2 (mode 56, stamp 0x0C2A6018).
#
# 1. Generate the ignored private fixture headers/binary (reproducible):
#      python scripts\gen_loss1d2_fixture.py
#    -> build\loss1d2gen\hmx_loss1d2_cases.h (12 frozen inputs + pins)
#    -> build\loss1d2gen\hmx_loss1d2_expected.bin (frozen FP64 reference)
# 2. skel: Hexagon V81, non-diagnostic, via build_hmx_loss1d2_skel.ps1
#    (same recipe as build_hmx_d8_skel.ps1 with -I build\loss1d2gen added).
# 3. host: Android NDK clang, linked with -L <stub dir> -lhexatrain_hmx_acc_residual
#    so DT_NEEDED is the bare basename.
#
# Usage:
#   pwsh -File scripts\build_hmx_loss1d2.ps1
param(
    [string]$Stamp = "0x0C2A6018",
    [string]$SkelOut = "body-r1.so",
    [string]$HostOut = "build\n1host\loss1d2\hexatrain_hmx_acc_residual_test",
    [string]$Sdk = "C:\Qualcomm\Hexagon_SDK\6.6.0.0",
    [string]$Ndk = "$env:LOCALAPPDATA\Android\Sdk\ndk\26.2.11394342\toolchains\llvm\prebuilt\windows-x86_64\bin"
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root
try {
    & python (Join-Path $Root "scripts\gen_loss1d2_fixture.py")  # also emits the legacy loss1d1 cases header for the mode55 include
    if ($LASTEXITCODE -ne 0) { throw "loss1d-2 fixture generation failed" }
    & pwsh -NoProfile -File (Join-Path $PSScriptRoot "build_hmx_loss1d2_skel.ps1") -Stamp $Stamp -Out $SkelOut
    if ($LASTEXITCODE -ne 0) { throw "skel build failed" }
    $gen = Join-Path $Root "build\loss1d2gen"
    if (-not (Test-Path (Join-Path $Root "build\loss1d1gen\hmx_loss1d1_cases.h"))) { throw "legacy loss1d1 cases header missing (mode55 include)" }
    $outHost = if ([System.IO.Path]::IsPathRooted($HostOut)) { $HostOut } else { Join-Path $Root $HostOut }
    $outHostDir = Split-Path -Parent $outHost
    New-Item -ItemType Directory -Force -Path $outHostDir | Out-Null
    $clang = Join-Path $Ndk "aarch64-linux-android28-clang.cmd"
    if (-not (Test-Path $clang)) { throw "NDK clang not found: $clang" }
    $stubDir = Join-Path $Root "build\n1host"
    & $clang -O2 -fPIE -pie "-DHMX_PROBE_BUILD_ID=$Stamp" `
        -I host_tests\hmx_acc_residual_rpc -I build\d8gen "-I$gen" -I build\loss1d1gen `
        "-I$Sdk\incs" "-I$Sdk\incs\stddef" `
        -o $outHost host_tests\hmx_acc_residual_rpc\probe_host.c `
        "-L$stubDir" -lhexatrain_hmx_acc_residual `
        "-L$Sdk\ipc\fastrpc\remote\ship\android_aarch64" -lcdsprpc -lm -ldl -llog
    if ($LASTEXITCODE -ne 0) { throw "host compile failed" }
    Write-Host "built_host=$HostOut sha256=$((Get-FileHash $outHost -Algorithm SHA256).Hash.ToLower())"
    Write-Host "loss1d2_recipe=OK stamp=$Stamp skel=$SkelOut host=$HostOut"
} finally { Pop-Location }
