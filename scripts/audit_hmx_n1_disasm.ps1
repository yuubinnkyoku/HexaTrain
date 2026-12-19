# Static disassembly audit wrapper for the N1 (Mode 48) stamped object.
param(
    [string]$ObjectPath = "build\d8skel\n1-body-r2.so",
    [string]$OutDirectory = "build\n1disasm",
    [string]$Symbol = "run_mode48_n1_batch"
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root
try {
    if (-not (Test-Path -LiteralPath $ObjectPath)) {
        Write-Host "n1_disasm_audit=FAIL (missing object $ObjectPath)"
        exit 1
    }
    $tools = "C:\Qualcomm\Hexagon_SDK\6.6.0.0\tools\HEXAGON_Tools\19.0.07\Tools\bin"
    $objdump = Join-Path $tools "hexagon-llvm-objdump.exe"
    $nm = Join-Path $tools "hexagon-nm.exe"
    if (-not (Test-Path -LiteralPath $objdump) -or -not (Test-Path -LiteralPath $nm)) {
        Write-Host "n1_disasm_audit=FAIL (hexagon toolchain missing)"
        exit 1
    }
    New-Item -ItemType Directory -Force -Path $OutDirectory | Out-Null
    $handler = Join-Path $OutDirectory "handler.txt"
    $nmFile = Join-Path $OutDirectory "nm.txt"
    & $objdump -d --no-show-raw-insn "--disassemble-symbols=$Symbol" $ObjectPath |
        Out-File -Encoding utf8 $handler
    if ($LASTEXITCODE -ne 0) { Write-Host "n1_disasm_audit=FAIL (objdump handler)"; exit 1 }
    & $nm -S --numeric-sort $ObjectPath | Out-File -Encoding utf8 $nmFile
    if ($LASTEXITCODE -ne 0) { Write-Host "n1_disasm_audit=FAIL (nm)"; exit 1 }

    & python (Join-Path $Root "scripts\audit_hmx_n1_disasm.py") `
        "--handler=$handler" "--nm=$nmFile"
    $auditExit = $LASTEXITCODE
    if ($auditExit -ne 0) {
        Write-Host "n1_disasm_audit_scope=real_v81_object symbol=$Symbol object=$ObjectPath"
        exit $auditExit
    }
    Write-Host "n1_disasm_audit_scope=real_v81_object symbol=$Symbol object=$ObjectPath"
    Write-Host "n1_disasm_audit_evidence=$OutDirectory"
    exit 0
} finally {
    Pop-Location
}
