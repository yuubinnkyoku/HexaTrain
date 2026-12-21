param(
    [string]$ObjectPath = "build\d8skel\realshape-body-r2.so",
    [string]$OutDirectory = "build\rsdisasm",
    [string]$Source = "host_tests\hmx_acc_residual_rpc\hmx_mode50_rs.h"
)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root
try {
    if (-not (Test-Path -LiteralPath $ObjectPath)) {
        Write-Host "rs_disasm_audit=FAIL (missing object $ObjectPath)"
        exit 1
    }
    $tools = "C:\Qualcomm\Hexagon_SDK\6.6.0.0\tools\HEXAGON_Tools\19.0.07\Tools\bin"
    $objdump = Join-Path $tools "hexagon-llvm-objdump.exe"
    $nm = Join-Path $tools "hexagon-nm.exe"
    if (-not (Test-Path -LiteralPath $objdump) -or -not (Test-Path -LiteralPath $nm)) {
        Write-Host "rs_disasm_audit=FAIL (hexagon toolchain missing)"
        exit 1
    }
    New-Item -ItemType Directory -Force -Path $OutDirectory | Out-Null
    $symbols = @("run_mode50_realshape", "hmx_rs_plain_tile",
                 "hmx_rs_b3_tile", "hmx_rs_convert_and_read",
                 "run_mode49_fulltile")
    foreach ($sym in $symbols) {
        & $objdump -d --no-show-raw-insn "--disassemble-symbols=$sym" `
            $ObjectPath | Out-File -Encoding utf8 `
            (Join-Path $OutDirectory ($sym + ".txt"))
        if ($LASTEXITCODE -ne 0) {
            Write-Host "rs_disasm_audit=FAIL (objdump $sym)"
            exit 1
        }
    }
    & $nm -S --numeric-sort $ObjectPath | Out-File -Encoding utf8 `
        (Join-Path $OutDirectory "nm.txt")
    & python (Join-Path $Root "scripts\audit_hmx_rs_disasm.py") `
        "--dir=$OutDirectory"
    $disasmExit = $LASTEXITCODE
    & python (Join-Path $Root "scripts\audit_hmx_rs_counters.py") `
        "--source=$(Join-Path $Root $Source)"
    $counterExit = $LASTEXITCODE
    Write-Host "rs_disasm_audit_scope=real_v81_object object=$ObjectPath"
    Write-Host "rs_disasm_audit_evidence=$OutDirectory"
    if ($disasmExit -ne 0 -or $counterExit -ne 0) { exit 1 }
    exit 0
} finally {
    Pop-Location
}
