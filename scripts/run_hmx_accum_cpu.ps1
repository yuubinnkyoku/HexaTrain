# Accum-1 (Mode 50, N=8 seeds) CPU gate: policy/baseline consistency + host
# contract/classifier selftest. No device, no SDK.
$ErrorActionPreference = "Stop"
if (Test-Path variable:PSNativeCommandUseErrorActionPreference) {
    $PSNativeCommandUseErrorActionPreference = $false
}
$Root = Split-Path -Parent $PSScriptRoot
$TempDir = Join-Path ([System.IO.Path]::GetTempPath()) `
    ("hmx-accum-cpu-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TempDir | Out-Null
Push-Location $Root
$failed = $false
$gcc = Get-Command gcc -ErrorAction SilentlyContinue
$python = Get-Command python -ErrorAction SilentlyContinue
try {
    if (-not $python) {
        Write-Host "accum_cpu_test=FAIL (python not found on PATH)"; $failed = $true
    } else {
        & $python.Source (Join-Path $Root "host_tests\hmx_acc_residual_rpc\hmx_accum_cpu_test.py")
        $e = $LASTEXITCODE
        if ($e -eq 0) { Write-Host "accum_cpu_test=PASS" }
        else { Write-Host "accum_cpu_test=FAIL"; $failed = $true }
    }
    if (-not $gcc) {
        Write-Host "accum_host_selftest=FAIL (gcc not found on PATH)"; $failed = $true
    } elseif ($failed) {
        Write-Host "accum_host_selftest=SKIP (CPU test did not pass)"
    } else {
        $exe = Join-Path $TempDir "probe_accum_host_selftest.exe"
        & $gcc.Source "-std=gnu11" "-O2" "-Wall" "-Wextra" "-Werror" `
            "-Wno-unused-function" "-I" (Join-Path $Root "host_tests\hmx_acc_residual_rpc") `
            "-o" $exe (Join-Path $Root "host_tests\hmx_acc_residual_rpc\probe_accum_host_selftest.c")
        if ($LASTEXITCODE -ne 0) {
            Write-Host "accum_host_selftest=FAIL (compile exit $LASTEXITCODE)"; $failed = $true
        } else {
            $out = & $exe *>&1 | Out-String
            $ec = $LASTEXITCODE
            $out.TrimEnd().Split("`n") | ForEach-Object {
                if ($_ -match '^accum_host_selftest') { Write-Host $_.Trim() }
            }
            if ($ec -eq 0 -and $out -match 'accum_host_selftest=PASS') {
                Write-Host "accum_host_selftest=PASS (contract and accum G2/G3 classifier)"
            } else {
                Write-Host "accum_host_selftest=FAIL (exit $ec)"; $failed = $true
            }
        }
    }
} finally {
    if (Test-Path -LiteralPath $TempDir) {
        Remove-Item -LiteralPath $TempDir -Recurse -Force -ErrorAction SilentlyContinue
    }
    Pop-Location
}
if ($failed) { Write-Host "accum_cpu=FAIL"; exit 1 }
Write-Host "accum_cpu=PASS"
exit 0
