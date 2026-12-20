# Full-tile realshape (mode 50) CPU gate: independent S0-S3 audit + host
# contract/classifier selftest + loop-aware counter audit.  No device, no SDK.
$ErrorActionPreference = "Stop"
if (Test-Path variable:PSNativeCommandUseErrorActionPreference) {
    $PSNativeCommandUseErrorActionPreference = $false
}
$Root = Split-Path -Parent $PSScriptRoot
$TempDir = Join-Path ([System.IO.Path]::GetTempPath()) `
    ("hmx-rs-cpu-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TempDir | Out-Null
Push-Location $Root
$failed = $false
$gcc = Get-Command gcc -ErrorAction SilentlyContinue
$python = Get-Command python -ErrorAction SilentlyContinue
try {
    if (-not $python) {
        Write-Host "rs_independent=FAIL (python not found on PATH)"
        $failed = $true
    } else {
        & $python.Source (Join-Path $Root "host_tests\hmx_acc_residual_rpc\hmx_rs_independent_test.py")
        $indExit = $LASTEXITCODE
        Write-Host "rs_independent_exit=$indExit"
        if ($indExit -eq 0) { Write-Host "rs_independent=PASS" }
        else { Write-Host "rs_independent=FAIL"; $failed = $true }
    }
    if (-not $gcc) {
        Write-Host "rs_host_selftest=FAIL (gcc not found on PATH)"
        $failed = $true
    } elseif ($failed) {
        Write-Host "rs_host_selftest=SKIP (independent audit did not pass)"
    } else {
        $hostExe = Join-Path $TempDir "probe_rs_host_selftest.exe"
        & $gcc.Source "-std=gnu11" "-O2" "-Wall" "-Wextra" "-Werror" `
            "-Wno-unused-function" "-I" (Join-Path $Root "host_tests\hmx_acc_residual_rpc") `
            "-o" $hostExe (Join-Path $Root "host_tests\hmx_acc_residual_rpc\probe_rs_host_selftest.c")
        if ($LASTEXITCODE -ne 0) {
            Write-Host "rs_host_selftest=FAIL (compile exit $LASTEXITCODE)"
            $failed = $true
        } else {
            $hostOut = & $hostExe *>&1 | Out-String
            $hostExit = $LASTEXITCODE
            $hostOut.TrimEnd().Split("`n") | ForEach-Object {
                if ($_ -match '^rs_host_selftest') { Write-Host $_.Trim() }
            }
            if ($hostExit -eq 0 -and $hostOut -match 'rs_host_selftest=PASS') {
                Write-Host "rs_host_selftest=PASS (contract and realshape classifier)"
            } else {
                Write-Host "rs_host_selftest=FAIL (exit $hostExit)"
                $failed = $true
            }
        }
    }
    if (-not $python) {
        Write-Host "rs_counter_audit=FAIL (python not found on PATH)"
        $failed = $true
    } else {
        & $python.Source (Join-Path $Root "scripts\audit_hmx_rs_counters.py")
        if ($LASTEXITCODE -eq 0) { Write-Host "rs_counter_audit=PASS" }
        else { Write-Host "rs_counter_audit=FAIL"; $failed = $true }
        foreach ($neg in @("extra-plus", "loop-offbyone")) {
            $negOut = & $python.Source (Join-Path $Root "scripts\audit_hmx_rs_counters.py") --negative $neg 2>&1 | Out-String
            $negExit = $LASTEXITCODE
            if ($negExit -ne 0 -and $negOut -match 'rs_counter_audit=FAIL') {
                Write-Host "rs_counter_negative_$neg=DETECTED"
            } else {
                Write-Host "rs_counter_negative_$neg=FAIL (not detected)"
                $failed = $true
            }
        }
    }
} finally {
    if (Test-Path -LiteralPath $TempDir) {
        Remove-Item -LiteralPath $TempDir -Recurse -Force -ErrorAction SilentlyContinue
    }
    Pop-Location
}
if ($failed) { Write-Host "rs_cpu=FAIL"; exit 1 }
Write-Host "rs_cpu=PASS"
exit 0
