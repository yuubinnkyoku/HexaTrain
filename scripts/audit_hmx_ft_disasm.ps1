# Disassembly audit wrapper for the full-tile rev1 (mode 49) stamped object.
param(
    [string]$ObjectPath = "build\d8skel\fulltile-body-r2.so",
    [string]$OutDirectory = "build\ftdisasm",
    [string]$Symbol = "run_mode49_fulltile"
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root
try {
    if (-not (Test-Path -LiteralPath $ObjectPath)) {
        Write-Host "ft_disasm_audit=FAIL (missing object $ObjectPath)"
        exit 1
    }
    $tools = "C:\Qualcomm\Hexagon_SDK\6.6.0.0\tools\HEXAGON_Tools\19.0.07\Tools\bin"
    $objdump = Join-Path $tools "hexagon-llvm-objdump.exe"
    $nm = Join-Path $tools "hexagon-nm.exe"
    if (-not (Test-Path -LiteralPath $objdump) -or -not (Test-Path -LiteralPath $nm)) {
        Write-Host "ft_disasm_audit=FAIL (hexagon toolchain missing)"
        exit 1
    }
    New-Item -ItemType Directory -Force -Path $OutDirectory | Out-Null
    $handler = Join-Path $OutDirectory "handler.txt"
    $nmFile = Join-Path $OutDirectory "nm.txt"
    & $objdump -d --no-show-raw-insn "--disassemble-symbols=$Symbol" $ObjectPath |
        Out-File -Encoding utf8 $handler
    if ($LASTEXITCODE -ne 0) { Write-Host "ft_disasm_audit=FAIL (objdump)"; exit 1 }
    & $nm -S --numeric-sort $ObjectPath | Out-File -Encoding utf8 $nmFile
    if ($LASTEXITCODE -ne 0) { Write-Host "ft_disasm_audit=FAIL (nm)"; exit 1 }
    & python (Join-Path $Root "scripts\audit_hmx_ft_disasm.py") `
        "--handler=$handler" "--nm=$nmFile"
    $auditExit = $LASTEXITCODE
    & python (Join-Path $Root "scripts\audit_hmx_ft_counters.py") `
        "--source=$(Join-Path $Root 'host_tests\hmx_acc_residual_rpc\hmx_mode49_ft.h')"
    $counterExit = $LASTEXITCODE
    Write-Host "ft_disasm_audit_scope=real_v81_object symbol=$Symbol object=$ObjectPath"
    Write-Host "ft_disasm_audit_evidence=$OutDirectory"
    if ($auditExit -ne 0 -or $counterExit -ne 0) { exit 1 }
    exit 0
} finally {
    Pop-Location
}
