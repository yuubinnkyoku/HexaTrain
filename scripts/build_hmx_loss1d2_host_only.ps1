# Host-only packaging recipe for loss1d-2 rev2 (mode 56, stamp 0x0C2A6018).
#
# rev2 is a host-only packaging registration: it does NOT rebuild the DSP
# skel.  It reuses the exact pinned Mode56 skel from r1
#   build/d8skel/loss1d2-body-r1.so  sha256
#   0c426abf09b7e1ca3a249595d8f066188408c7c78cbc5a00ec68bb85b3bf08db
# (the r1 skel build succeeded; only the r1 host compile failed on a missing
# legacy include dir).  The stamp, protocol and fixtures are unchanged.
#
# 1. Generate the ignored private fixture headers/binary (reproducible):
#      python scripts\gen_loss1d2_fixture.py
#    -> build\loss1d2gen\hmx_loss1d2_cases.h (+ ref_embed.h, expected.bin)
#    -> build\loss1d1gen\hmx_loss1d1_cases.h (legacy mode55 include)
# 2. Verify the pinned skel exists and matches the r1 sha256 (no rebuild).
# 3. host: Android NDK clang, linked with -L <stub dir> -lhexatrain_hmx_acc_residual
#    (include dirs: host_tests/hmx_acc_residual_rpc, build/d8gen, build/loss1d2gen,
#    build/loss1d1gen, SDK incs).
#
# Usage:
#   pwsh -File scripts\build_hmx_loss1d2_host_only.ps1
param(
    [string]$Stamp = "0x0C2A6018",
    [string]$Skel = "build\d8skel\loss1d2-body-r1.so",
    [string]$SkelSha = "0c426abf09b7e1ca3a249595d8f066188408c7c78cbc5a00ec68bb85b3bf08db",
    [string]$HostOut = "build\n1host\loss1d2-rev2\hexatrain_hmx_acc_residual_test",
    [string]$Sdk = "C:\Qualcomm\Hexagon_SDK\6.6.0.0",
    [string]$Ndk = "$env:LOCALAPPDATA\Android\Sdk\ndk\26.2.11394342\toolchains\llvm\prebuilt\windows-x86_64\bin"
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root
try {
    & python (Join-Path $Root "scripts\gen_loss1d2_fixture.py")
    if ($LASTEXITCODE -ne 0) { throw "loss1d-2 fixture generation failed" }
    $gen = Join-Path $Root "build\loss1d2gen"
    if (-not (Test-Path (Join-Path $Root "build\loss1d1gen\hmx_loss1d1_cases.h"))) { throw "legacy loss1d1 cases header missing (mode55 include)" }
    $skelPath = Join-Path $Root $Skel
    if (-not (Test-Path $skelPath)) { throw "pinned Mode56 skel missing: $Skel" }
    $gotSkel = (Get-FileHash $skelPath -Algorithm SHA256).Hash.ToLower()
    if ($gotSkel -ne $SkelSha) { throw "pinned Mode56 skel sha mismatch: got $gotSkel want $SkelSha (no DSP rebuild in rev2)" }
    Write-Host "pinned_skel=$Skel sha256=$gotSkel (reused, no rebuild)"
    $outHost = if ([System.IO.Path]::IsPathRooted($HostOut)) { $HostOut } else { Join-Path $Root $HostOut }
    $outHostDir = Split-Path -Parent $outHost
    New-Item -ItemType Directory -Force -Path $outHostDir | Out-Null
    $clang = Join-Path $Ndk "aarch64-linux-android28-clang.cmd"
    if (-not (Test-Path $clang)) { throw "NDK clang not found: $clang" }
    $stubDir = Join-Path $Root "build\n1host"
    $stub = Join-Path $stubDir "libhexatrain_hmx_acc_residual.so"
    if (-not (Test-Path $stub)) { throw "stub missing: $stub" }
    & $clang -O2 -fPIE -pie "-DHMX_PROBE_BUILD_ID=$Stamp" `
        -I host_tests\hmx_acc_residual_rpc -I build\d8gen "-I$gen" -I build\loss1d1gen `
        "-I$Sdk\incs" "-I$Sdk\incs\stddef" `
        -o $outHost host_tests\hmx_acc_residual_rpc\probe_host.c `
        "-L$stubDir" -lhexatrain_hmx_acc_residual `
        "-L$Sdk\ipc\fastrpc\remote\ship\android_aarch64" -lcdsprpc -lm -ldl -llog
    if ($LASTEXITCODE -ne 0) { throw "host compile failed" }
    Write-Host "built_host=$HostOut sha256=$((Get-FileHash $outHost -Algorithm SHA256).Hash.ToLower())"
    Write-Host "loss1d2_rev2_recipe=OK stamp=$Stamp skel=$Skel host=$HostOut"
} finally { Pop-Location }
