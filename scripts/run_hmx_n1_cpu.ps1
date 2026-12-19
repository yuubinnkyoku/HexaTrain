# N1 (HMX single-MMA accumulator probe) CPU gate: independent Python
# battery/digest/boundary audit + Mode 48 host contract/classifier self-test.
# No device, no SDK.
$ErrorActionPreference = "Stop"
if (Test-Path variable:PSNativeCommandUseErrorActionPreference) {
    $PSNativeCommandUseErrorActionPreference = $false
}
$Root = Split-Path -Parent $PSScriptRoot
$TempDir = Join-Path ([System.IO.Path]::GetTempPath()) `
    ("hmx-n1-cpu-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TempDir | Out-Null
Push-Location $Root
$failed = $false
$gcc = Get-Command gcc -ErrorAction SilentlyContinue
$python = Get-Command python -ErrorAction SilentlyContinue
try {
    $indStatus = "SKIP (not evaluated)"
    if (-not $python) {
        $indStatus = "SKIP (python not found on PATH)"
    } else {
        & $python.Source (Join-Path $Root "host_tests\hmx_acc_residual_rpc\hmx_n1_independent_test.py")
        $indExit = $LASTEXITCODE
        Write-Host "n1_independent_exit=$indExit"
        if ($indExit -eq 0) { $indStatus = "PASS" }
        else { $indStatus = "FAIL (exit $indExit)"; $failed = $true }
    }
    Write-Host "n1_independent=$indStatus"

    $hostStatus = "SKIP (not evaluated)"
    if (-not $gcc) {
        $hostStatus = "SKIP (gcc not found on PATH)"
    } elseif ($indStatus -notmatch '^PASS') {
        $hostStatus = "SKIP (independent audit did not pass)"
    } else {
        $hostExe = Join-Path $TempDir "probe_n1_host_selftest.exe"
        & $gcc.Source "-std=gnu11" "-O2" "-Wall" "-Wextra" "-Werror" `
            "-Wno-unused-function" "-I" (Join-Path $Root "host_tests\hmx_acc_residual_rpc") `
            "-o" $hostExe (Join-Path $Root "host_tests\hmx_acc_residual_rpc\probe_n1_host_selftest.c")
        if ($LASTEXITCODE -ne 0) {
            $hostStatus = "FAIL (compile exit $LASTEXITCODE)"
            $failed = $true
        } else {
            $hostOut = & $hostExe *>&1 | Out-String
            $hostExit = $LASTEXITCODE
            $hostOut.TrimEnd().Split("`n") | ForEach-Object {
                if ($_ -match '^n1_host_selftest') { Write-Host $_.Trim() }
            }
            if ($hostExit -eq 0 -and $hostOut -match 'n1_host_selftest=PASS') {
                $hostStatus = "PASS (contract and N1 classifier)"
            } else {
                $hostStatus = "FAIL (exit $hostExit)"
                $failed = $true
            }
        }
    }
    Write-Host "n1_host_selftest=$hostStatus"
} finally {
    if (Test-Path -LiteralPath $TempDir) {
        Remove-Item -LiteralPath $TempDir -Recurse -Force -ErrorAction SilentlyContinue
    }
    Pop-Location
}
if ($failed) {
    Write-Host "n1_cpu=FAIL"
    exit 1
}
Write-Host "n1_cpu=PASS"
exit 0
