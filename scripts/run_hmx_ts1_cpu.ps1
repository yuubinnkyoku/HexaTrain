# TS-1 (Mode 52) CPU gate: frozen fixture/oracle/prediction test, source
# counter enumeration, F1 diagonal-wlo semantic audit, and host contract.
$ErrorActionPreference = "Stop"
if (Test-Path variable:PSNativeCommandUseErrorActionPreference) {
    $PSNativeCommandUseErrorActionPreference = $false
}
$Root = Split-Path -Parent $PSScriptRoot
$TempDir = Join-Path ([System.IO.Path]::GetTempPath()) `
    ("hmx-ts1-cpu-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TempDir | Out-Null
Push-Location $Root
$failed = $false
$gcc = Get-Command gcc -ErrorAction SilentlyContinue
$python = Get-Command python -ErrorAction SilentlyContinue
try {
    if (-not $python) {
        Write-Host "ts1_cpu_test=FAIL (python not found on PATH)"; $failed = $true
    } else {
        & $python.Source (Join-Path $Root "host_tests\hmx_acc_residual_rpc\hmx_ts1_cpu_test.py")
        if ($LASTEXITCODE -eq 0) { Write-Host "ts1_cpu_test=PASS" }
        else { Write-Host "ts1_cpu_test=FAIL"; $failed = $true }
    }
    if ($failed) {
        Write-Host "ts1_counter_audit=SKIP (CPU test did not pass)"
        Write-Host "ts1_source_semantics_audit=SKIP (CPU test did not pass)"
    } else {
        & $python.Source (Join-Path $Root "scripts\audit_hmx_ts1_counters.py")
        if ($LASTEXITCODE -eq 0) { Write-Host "ts1_counter_audit=PASS" }
        else { Write-Host "ts1_counter_audit=FAIL"; $failed = $true }
        & $python.Source (Join-Path $Root "scripts\audit_hmx_ts1_source_semantics.py")
        if ($LASTEXITCODE -eq 0) {
            Write-Host "ts1_source_semantics_audit=PASS"
        } else {
            Write-Host "ts1_source_semantics_audit=FAIL"
            $failed = $true
        }
    }
    if (-not $gcc) {
        Write-Host "ts1_host_selftest=FAIL (gcc not found on PATH)"; $failed = $true
    } elseif ($failed) {
        Write-Host "ts1_host_selftest=SKIP (CPU test did not pass)"
    } else {
        $exe = Join-Path $TempDir "probe_ts1_host_selftest.exe"
        & $gcc.Source "-std=gnu11" "-O2" "-Wall" "-Wextra" "-Werror" `
            "-Wno-unused-function" "-I" (Join-Path $Root "host_tests\hmx_acc_residual_rpc") `
            "-o" $exe (Join-Path $Root "host_tests\hmx_acc_residual_rpc\probe_ts1_host_selftest.c") "-lm"
        if ($LASTEXITCODE -ne 0) {
            Write-Host "ts1_host_selftest=FAIL (compile exit $LASTEXITCODE)"; $failed = $true
        } else {
            $out = & $exe *>&1 | Out-String
            $ec = $LASTEXITCODE
            $out.TrimEnd().Split("`n") | ForEach-Object {
                if ($_ -match '^ts1_host_selftest') { Write-Host $_.Trim() }
            }
            if ($ec -eq 0 -and $out -match 'ts1_host_selftest=PASS') {
                Write-Host "ts1_host_selftest=PASS (contract and result-range checks)"
            } else {
                Write-Host "ts1_host_selftest=FAIL (exit $ec)"; $failed = $true
            }
        }
    }
} finally {
    if (Test-Path -LiteralPath $TempDir) {
        Remove-Item -LiteralPath $TempDir -Recurse -Force -ErrorAction SilentlyContinue
    }
    Pop-Location
}
if ($failed) { Write-Host "ts1_cpu=FAIL"; exit 1 }
Write-Host "ts1_cpu=PASS"
exit 0
