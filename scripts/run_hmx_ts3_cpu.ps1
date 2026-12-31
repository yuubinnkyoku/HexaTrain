# Offline Mode 54 registration checks. Never invoke the device runner here.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$rpc = Join-Path $Root 'host_tests/hmx_acc_residual_rpc'
$work = Join-Path $Root "build/ts3-cpu/$([guid]::NewGuid().ToString('N'))"
New-Item -ItemType Directory -Path $work -Force | Out-Null
Push-Location $Root
try {
    foreach ($test in @(
        "$rpc/hmx_ts3_cpu_test.py",
        'scripts/check_hmx_ts3_tiled_loop.py',
        'scripts/audit_hmx_ts3_counters.py',
        'scripts/audit_hmx_ts3_source_semantics.py'
        'scripts/check_hmx_ts3_handler_contract.py'
    )) {
        & python -B $test
        if ($LASTEXITCODE -ne 0) { throw "Failed $test ($LASTEXITCODE)" }
    }
    $exe = Join-Path $work 'probe_ts3_host_selftest.exe'
    & gcc -std=gnu11 -O2 -Wall -Wextra -Werror -Wno-unused-function -I $rpc -o $exe "$rpc/probe_ts3_host_selftest.c" -lm
    if ($LASTEXITCODE -ne 0) { throw 'Mode 54 selftest compilation failed' }
    $output = & $exe 2>&1
    $code = $LASTEXITCODE
    $output | Where-Object { $_ -match '^ts3_host_selftest' } | Write-Host
    if ($code -ne 0 -or -not ($output -match '^ts3_host_selftest=PASS')) {
        throw "Mode 54 selftest failed ($code)"
    }
    Write-Host 'ts3_cpu=PASS'
} finally {
    Pop-Location
}