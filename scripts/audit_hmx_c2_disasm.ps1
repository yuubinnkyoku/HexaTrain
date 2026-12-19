# Static disassembly audit wrapper for the C2 (Mode 47) stamped object.
# It calls the Python rule engine on the REAL V81 object's objdump text.
param(
    [string]$ObjectPath = "build\d8skel\c2-body-r4.so",
    [string]$OutDirectory = "build\c2disasm",
    [string]$Symbol = "run_mode47_c2_one_trial"
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root
try {
    if (-not (Test-Path -LiteralPath $ObjectPath)) {
        Write-Host "c2_disasm_audit=FAIL (missing object $ObjectPath)"
        exit 1
    }
    $tools = "C:\Qualcomm\Hexagon_SDK\6.6.0.0\tools\HEXAGON_Tools\19.0.07\Tools\bin"
    $objdump = Join-Path $tools "hexagon-llvm-objdump.exe"
    $nm = Join-Path $tools "hexagon-nm.exe"
    if (-not (Test-Path -LiteralPath $objdump) -or -not (Test-Path -LiteralPath $nm)) {
        Write-Host "c2_disasm_audit=FAIL (hexagon toolchain missing)"
        exit 1
    }
    New-Item -ItemType Directory -Force -Path $OutDirectory | Out-Null
    $handler = Join-Path $OutDirectory "handler.txt"
    $buildOps = Join-Path $OutDirectory "build-operands.txt"
    $packTile = Join-Path $OutDirectory "pack-tile.txt"
    $nmFile = Join-Path $OutDirectory "nm.txt"
    & $objdump -d --no-show-raw-insn "--disassemble-symbols=$Symbol" $ObjectPath |
        Out-File -Encoding utf8 $handler
    if ($LASTEXITCODE -ne 0) { Write-Host "c2_disasm_audit=FAIL (objdump handler)"; exit 1 }
    & $objdump -d --no-show-raw-insn --disassemble-symbols=hmx_c2_build_operands $ObjectPath |
        Out-File -Encoding utf8 $buildOps
    if ($LASTEXITCODE -ne 0) { Write-Host "c2_disasm_audit=FAIL (objdump build_operands)"; exit 1 }
    & $objdump -d --no-show-raw-insn --disassemble-symbols=hmx_c2_pack_tile $ObjectPath |
        Out-File -Encoding utf8 $packTile
    if ($LASTEXITCODE -ne 0) { Write-Host "c2_disasm_audit=FAIL (objdump pack_tile)"; exit 1 }
    & $nm -S --numeric-sort $ObjectPath | Out-File -Encoding utf8 $nmFile
    if ($LASTEXITCODE -ne 0) { Write-Host "c2_disasm_audit=FAIL (nm)"; exit 1 }

    & python (Join-Path $Root "scripts\audit_hmx_c2_disasm.py") `
        "--handler=$handler" "--build-operands=$buildOps" `
        "--pack-tile=$packTile" "--nm=$nmFile"
    $auditExit = $LASTEXITCODE
    if ($auditExit -ne 0) {
        Write-Host "c2_disasm_audit_scope=real_v81_object symbol=$Symbol object=$ObjectPath"
        exit $auditExit
    }
    Write-Host "c2_disasm_audit_scope=real_v81_object symbol=$Symbol object=$ObjectPath"
    Write-Host "c2_disasm_audit_evidence=$OutDirectory"
    exit 0
} finally {
    Pop-Location
}
