# Run one audit case and print only the verdict.
#
# Used by the C6 negative-control batch: each case is one disassembly file and
# one mode, and the caller compares the verdict with what the rule must say.
param(
    [Parameter(Mandatory = $true)][string]$Name,
    [Parameter(Mandatory = $true)][string]$DisasmPath,
    [Parameter(Mandatory = $true)][string]$ObjectPath,
    [switch]$DiagnosticBuild,
    [int[]]$ExpectVmem = @(),
    [string]$Condition = 'B'
)
$ErrorActionPreference = "Stop"
$sdk = "C:\Qualcomm\Hexagon_SDK\6.6.0.0"
$env:PATH = "$sdk\tools\HEXAGON_Tools\19.0.07\Tools\bin;$env:PATH"

$splat = @{
    DisasmPath   = $DisasmPath
    Condition    = $Condition
    Symbol       = 'run_mode46_d8_one_trial'
    BaseRegister = 'r0'
    ObjectPath   = $ObjectPath
    PackSymbol   = 'build_d8_operands'
}
if ($DiagnosticBuild) {
    $splat['DiagnosticBuild'] = $true
    $splat['ExpectSym'] = @{ 'run_mode46_d8_one_trial' = $ExpectVmem }
}
$out = Join-Path $PSScriptRoot "..\build\d8disasm\c6_$Name.txt"
& (Join-Path $PSScriptRoot "audit_hmx_d8_disasm.ps1") @splat *>&1 |
    Out-File -FilePath $out -Encoding utf8
$last = (Get-Content $out | Select-String -Pattern 'd8_disasm_audit=(PASS|FAIL)' |
        Select-Object -Last 1).Line
$failed = (Get-Content $out | Select-String -Pattern '^FAIL ' |
        ForEach-Object { $_.Line })
Write-Host ("C6{0} {1,-10} {2}" -f '', $Name, $last)
foreach ($f in $failed) { Write-Host ("C6    $Name  $f") }
