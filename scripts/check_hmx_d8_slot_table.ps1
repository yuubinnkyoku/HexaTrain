# Check the layout-5 slot table against the source.
#
# The pre-registration claims that all 1,024 result words are assigned exactly
# once, that no word has two owners, and that no word is written outside the
# table. That claim is only worth anything if something checks it, so this does.
#
# Two mechanical checks:
#
#   1. COVERAGE - the declared ranges tile 0..1,023 exactly. A gap means a word
#      the host would read without knowing its meaning; an overlap means a word
#      with two owners. Both fail.
#   2. USAGE - every `results[<literal>]` and `results[<literal> + ...]` write in
#      the handler and in run() has its literal base inside a declared range.
#      A write whose base falls outside is a write to a word nobody declared.
#
# This is a static check over the source, not a runtime check. A write computed
# entirely from variables would pass the base test while landing anywhere; the
# code does not do that, and the disassembly audit pins the counts, so the two
# together cover it. Say so rather than implying more.
[CmdletBinding()]
param(
    [string]$Root = (Split-Path -Parent $PSScriptRoot),
    [switch]$Quiet
)
$ErrorActionPreference = "Stop"

# Declared ranges, mirroring docs/hmx-v81-d8-diag4-prereg-rev9.md section 3.
# lo, hi inclusive; owner is informational but is printed on failure.
$Ranges = @(
    @{ Lo = 0;   Hi = 15;  Owner = 'run: attr after acquire';         Src = 'run' },
    @{ Lo = 16;  Hi = 19;  Owner = 'handler: operand FNVs';           Src = 'handler' },
    @{ Lo = 20;  Hi = 20;  Owner = 'run: context id';                 Src = 'run' },
    @{ Lo = 21;  Hi = 24;  Owner = 'handler: base&127, coh, inside';  Src = 'handler' },
    @{ Lo = 25;  Hi = 28;  Owner = 'handler: addrs and gate verdict'; Src = 'handler' },
    @{ Lo = 29;  Hi = 29;  Owner = 'run: &attr';                      Src = 'run' },
    @{ Lo = 30;  Hi = 34;  Owner = 'handler: poison, guard';          Src = 'handler' },
    @{ Lo = 35;  Hi = 35;  Owner = 'handler: poison frame address';   Src = 'handler' },
    @{ Lo = 36;  Hi = 51;  Owner = 'run: attr before acquire';        Src = 'run' },
    @{ Lo = 52;  Hi = 54;  Owner = 'run: poison liveness + handler class'; Src = 'mixed' },
    @{ Lo = 55;  Hi = 74;  Owner = 'handler: D1 FNVs and validity';   Src = 'handler' },
    @{ Lo = 75;  Hi = 122; Owner = 'handler: D1 Ahi 16 u16 x 3 paths'; Src = 'handler' },
    @{ Lo = 123; Hi = 126; Owner = 'handler: C2 calibration';         Src = 'handler' },
    @{ Lo = 127; Hi = 153; Owner = 'handler: D2 verdicts';            Src = 'handler' },
    @{ Lo = 154; Hi = 369; Owner = 'handler: D2 cells';               Src = 'handler' },
    @{ Lo = 370; Hi = 386; Owner = 'run: change mask and attr after'; Src = 'run' },
    @{ Lo = 387; Hi = 1023; Owner = 'handler: explicit zero';         Src = 'handler' }
)

$failed = 0
function Fail([string]$m) { Write-Host "FAIL $m"; $script:failed++ }

# ---------------------------------------------------------------- 1. coverage
$slots = @{}
foreach ($r in $Ranges) {
    for ($i = $r.Lo; $i -le $r.Hi; $i++) {
        if ($slots.ContainsKey($i)) {
            Fail ("slot_overlap: {0} is in both '{1}' and '{2}'" -f $i, $slots[$i], $r.Owner)
        } else {
            $slots[$i] = $r.Owner
        }
    }
}
if ($Ranges[-1].Hi -ne 1023) { Fail "slot_last_word: $($Ranges[-1].Hi)/1023" }
$missing = @()
for ($i = 0; $i -lt 1024; $i++) { if (-not $slots.ContainsKey($i)) { $missing += $i } }
if ($missing.Count -gt 0) {
    Fail ("slot_uncovered: {0} words, first {1}" -f $missing.Count, ($missing | Select-Object -First 8 -join ','))
}

# ------------------------------------------------------------------- 2. usage
$files = @(
    @{ Path = 'host_tests/hmx_acc_residual_rpc/hmx_mode46_d8.h'; Src = 'handler' },
    @{ Path = 'host_tests/hmx_acc_residual_rpc/probe_dsp.c';     Src = 'run' }
)
# Word 52..54 is written by both by design (liveness by run, class by handler);
# 370..386 likewise belongs to run. Anything else written by the "wrong" file is
# still legal as long as the base is inside some declared range.
$writes = 0
foreach ($f in $files) {
    $full = Join-Path $Root $f.Path
    if (-not (Test-Path -LiteralPath $full)) { Fail "source_missing: $($f.Path)"; continue }
    $text = Get-Content -LiteralPath $full -Raw
    foreach ($m in [regex]::Matches($text, 'results\[\s*([0-9]+)\s*(?:\+|\))')) {
        $base = [int]$m.Groups[1].Value
        $writes++
        if ($base -gt 1023) { Fail ("slot_write_out_of_range: {0} in {1}" -f $base, $f.Path); continue }
        if (-not $slots.ContainsKey($base)) {
            Fail ("slot_write_undeclared: {0} in {1}" -f $base, $f.Path)
        }
    }
}
if ($writes -eq 0) { Fail "slot_no_writes_found" }

Write-Host ("d8_slot_table ranges={0} covered={1}/1024 writes={2}" -f `
    $Ranges.Count, ($slots.Keys.Count), $writes)
if ($failed -gt 0) {
    Write-Host "d8_slot_table_check=FAIL checks_failed=$failed"
    exit 1
}
Write-Host "d8_slot_table_check=PASS"
exit 0
