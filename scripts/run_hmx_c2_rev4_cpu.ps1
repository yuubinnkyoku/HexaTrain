# C2 revision 4 CPU gate: exact-double references, host digest self-test and
# the Mode 47 host contract/classifier self-test. No device, no SDK.
#
# Run after scripts/run_hmx_b3_r2_sim.ps1 (it writes the operand dump).
$ErrorActionPreference = "Stop"
if (Test-Path variable:PSNativeCommandUseErrorActionPreference) {
    $PSNativeCommandUseErrorActionPreference = $false
}
$Root = Split-Path -Parent $PSScriptRoot
$BuildDir = Join-Path $Root "build"
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null
$TempDir = Join-Path ([System.IO.Path]::GetTempPath()) `
    ("hmx-c2-rev4-cpu-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TempDir | Out-Null
Push-Location $Root
$failed = $false
$gcc = Get-Command gcc -ErrorAction SilentlyContinue
$python = Get-Command python -ErrorAction SilentlyContinue
try {
    $exactStatus = "SKIP (not evaluated)"
    if (-not $python) {
        $exactStatus = "SKIP (python not found on PATH)"
    } else {
        & $python.Source (Join-Path $Root "host_tests\hmx_acc_residual_rpc\hmx_c2_exact_refs_test.py")
        $exactExit = $LASTEXITCODE
        Write-Host "c2_exact_refs_exit=$exactExit"
        if ($exactExit -eq 0) {
            $exactStatus = "PASS"
        } else {
            $exactStatus = "FAIL (exit $exactExit)"
            $failed = $true
        }
    }
    Write-Host "c2_exact_refs=$exactStatus"

    $digestStatus = "SKIP (not evaluated)"
    if (-not $gcc) {
        $digestStatus = "SKIP (gcc not found on PATH)"
    } elseif ($exactStatus -notmatch '^PASS') {
        $digestStatus = "SKIP (exact reference derivation did not pass)"
    } else {
        $digestExe = Join-Path $TempDir "probe_c2_digest_selftest.exe"
        & $gcc.Source "-std=gnu11" "-O2" "-Wall" "-Wextra" "-Werror" `
            "-Wno-unused-function" "-I" (Join-Path $Root "host_tests\hmx_acc_residual_rpc") `
            "-o" $digestExe (Join-Path $Root "host_tests\hmx_acc_residual_rpc\probe_c2_digest_selftest.c")
        if ($LASTEXITCODE -ne 0) {
            $digestStatus = "FAIL (compile exit $LASTEXITCODE)"
            $failed = $true
        } else {
            $digestOut = & $digestExe (Join-Path $BuildDir "hmx_c2_exact_reference_arrays.txt") *>&1 | Out-String
            $digestExit = $LASTEXITCODE
            $digestOut.TrimEnd().Split("`n") | ForEach-Object {
                if ($_ -match '^c2_digest_selftest') { Write-Host $_.Trim() }
            }
            if ($digestExit -eq 0 -and $digestOut -match 'c2_digest_selftest=PASS') {
                $digestStatus = "PASS (decoded exact; raw-order negative control)"
            } else {
                $digestStatus = "FAIL (exit $digestExit)"
                $failed = $true
            }
        }
    }
    Write-Host "c2_digest_selftest=$digestStatus"

    $hostStatus = "SKIP (not evaluated)"
    if (-not $gcc) {
        $hostStatus = "SKIP (gcc not found on PATH)"
    } elseif ($exactStatus -notmatch '^PASS') {
        $hostStatus = "SKIP (exact reference derivation did not pass)"
    } else {
        $hostExe = Join-Path $TempDir "probe_c2_host_selftest.exe"
        & $gcc.Source "-std=gnu11" "-O2" "-Wall" "-Wextra" "-Werror" `
            "-Wno-unused-function" "-I" (Join-Path $Root "host_tests\hmx_acc_residual_rpc") `
            "-o" $hostExe (Join-Path $Root "host_tests\hmx_acc_residual_rpc\probe_c2_host_selftest.c")
        if ($LASTEXITCODE -ne 0) {
            $hostStatus = "FAIL (compile exit $LASTEXITCODE)"
            $failed = $true
        } else {
            $hostOut = & $hostExe *>&1 | Out-String
            $hostExit = $LASTEXITCODE
            $hostOut.TrimEnd().Split("`n") | ForEach-Object {
                if ($_ -match '^c2_host_selftest') { Write-Host $_.Trim() }
            }
            if ($hostExit -eq 0 -and $hostOut -match 'c2_host_selftest=PASS') {
                $hostStatus = "PASS (contract gates and section-9 classifier)"
            } else {
                $hostStatus = "FAIL (exit $hostExit)"
                $failed = $true
            }
        }
    }
    Write-Host "c2_host_selftest=$hostStatus"
} finally {
    if (Test-Path -LiteralPath $TempDir) {
        Remove-Item -LiteralPath $TempDir -Recurse -Force -ErrorAction SilentlyContinue
    }
    Pop-Location
}
if ($failed) {
    Write-Host "c2_rev4_cpu=FAIL"
    exit 1
}
Write-Host "c2_rev4_cpu=PASS"
exit 0
