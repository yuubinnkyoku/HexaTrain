# Reproducible registered build recipe for ts-3 rev3 (stamp 0x0C2A6015).
#
# 1. skel: Hexagon V81, non-diagnostic, via build_hmx_d8_skel.ps1
#    (reuses the unchanged build/d8gen IDL/skel objects and the unchanged stub
#    build/n1host/libhexatrain_hmx_acc_residual.so).
# 2. host: Android NDK clang, linked with -L <stub dir> -lhexatrain_hmx_acc_residual
#    so DT_NEEDED is the bare basename.
#
# Usage:
#   pwsh -File scripts\build_hmx_ts3_rev3.ps1
param(
    [string]$Stamp = "0x0C2A6015",
    [string]$SkelOut = "ts3-rev3-body-r1.so",
    [string]$HostOut = "build\n1host\ts3rev3\hexatrain_hmx_acc_residual_test"
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root
try {
    & pwsh -NoProfile -File (Join-Path $PSScriptRoot "build_hmx_d8_skel.ps1") -Stamp $Stamp -Out $SkelOut
    if ($LASTEXITCODE -ne 0) { throw "skel build failed" }
    & pwsh -NoProfile -File (Join-Path $PSScriptRoot "build_hmx_ts3_host.ps1") -Stamp $Stamp -Out $HostOut
    if ($LASTEXITCODE -ne 0) { throw "host build failed" }
    Write-Host "rev3_recipe=OK stamp=$Stamp skel=$SkelOut host=$HostOut"
} finally { Pop-Location }