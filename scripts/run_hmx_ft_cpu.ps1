# Full-tile rev1 (mode 49) CPU gate: independent allowed-set audit + host
# contract/classifier selftest.  No device, no SDK.
$ErrorActionPreference = "Stop"
if (Test-Path variable:PSNativeCommandUseErrorActionPreference) {
    $PSNativeCommandUseErrorActionPreference = $false
}
$Root = Split-Path -Parent $PSScriptRoot
$TempDir = Join-Path ([System.IO.Path]::GetTempPath()) `
    ("hmx-ft-cpu-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TempDir | Out-Null
Push-Location $Root
$failed = $false
$gcc = Get-Command gcc -ErrorAction SilentlyContinue
$python = Get-Command python -ErrorAction SilentlyContinue
try {
    if (-not $python) {
        Write-Host "ft_independent=FAIL (python not found on PATH)"
        $failed = $true
    } else {
        & $python.Source (Join-Path $Root "host_tests\hmx_acc_residual_rpc\hmx_ft_independent_test.py")
        $indExit = $LASTEXITCODE
        Write-Host "ft_independent_exit=$indExit"
        if ($indExit -eq 0) { Write-Host "ft_independent=PASS" }
        else { Write-Host "ft_independent=FAIL"; $failed = $true }
    }
    if (-not $gcc) {
        Write-Host "ft_host_selftest=FAIL (gcc not found on PATH)"
        $failed = $true
    } elseif ($failed) {
        Write-Host "ft_host_selftest=SKIP (independent audit did not pass)"
    } else {
        $hostExe = Join-Path $TempDir "probe_ft_host_selftest.exe"
        & $gcc.Source "-std=gnu11" "-O2" "-Wall" "-Wextra" "-Werror" `
            "-Wno-unused-function" "-I" (Join-Path $Root "host_tests\hmx_acc_residual_rpc") `
            "-o" $hostExe (Join-Path $Root "host_tests\hmx_acc_residual_rpc\probe_ft_host_selftest.c")
        if ($LASTEXITCODE -ne 0) {
            Write-Host "ft_host_selftest=FAIL (compile exit $LASTEXITCODE)"
            $failed = $true
        } else {
            $hostOut = & $hostExe *>&1 | Out-String
            $hostExit = $LASTEXITCODE
            $hostOut.TrimEnd().Split("`n") | ForEach-Object {
                if ($_ -match '^ft_host_selftest') { Write-Host $_.Trim() }
            }
            if ($hostExit -eq 0 -and $hostOut -match 'ft_host_selftest=PASS') {
                Write-Host "ft_host_selftest=PASS (contract and full-tile classifier)"
            } else {
                Write-Host "ft_host_selftest=FAIL (exit $hostExit)"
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
if ($failed) { Write-Host "ft_cpu=FAIL"; exit 1 }
Write-Host "ft_cpu=PASS"
exit 0
