# D8 minimal experiment — CPU model runner (CPU only).
#
# Source: host_tests/hmx_acc_residual_rpc/hmx_d8_min_sim.c
#         host_tests/hmx_acc_residual_rpc/hmx_d8_rev3_selftest.c
# Scope: D8a/D8b reference bits, access-trace and issued-order validators,
# order/guard fault cases, the metadata/q/failure contract self-test, the
# independent Python differentials, and the static implementation-feasibility
# audit. It never touches a device, adb, the Hexagon SDK, QAIRT or Mode 46.
#
# Exit-code policy (mirrors run_hmx_b3_r2_sim.ps1):
#   - gcc compile/run failure -> that exit code,
#   - clang run failure -> exit 1,
#   - missing clang / MSVC environment / python -> SKIP status only.
#
# Output contract (stable keys):
#   d8_sim_gcc_exit=<n>
#   d8_sim_gcc_checks=...
#   d8_sim_o0=PASS|FAIL|SKIP
#   d8_sim_clang=PASS|FAIL|SKIP ...
#   d8_rev3=PASS|FAIL|SKIP ...
#   d8_rev3_python=PASS|FAIL|SKIP ...
#   d8_disasm_rules=PASS|FAIL|SKIP ...
#   d8_feasibility=PASS|FAIL|SKIP ...
#   d8_python=PASS|FAIL|SKIP ...
#   d8_sim=PASS|FAIL
$ErrorActionPreference = "Stop"
if (Test-Path variable:PSNativeCommandUseErrorActionPreference) {
    $PSNativeCommandUseErrorActionPreference = $false
}

$Root = Split-Path -Parent $PSScriptRoot
$Source = Join-Path $Root "host_tests\hmx_acc_residual_rpc\hmx_d8_min_sim.c"
if (-not (Test-Path -LiteralPath $Source -PathType Leaf)) {
    Write-Host "d8_sim=FAIL (missing source $Source)"
    exit 1
}
$BuildDir = Join-Path $Root "build"
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null
$TempDir = Join-Path ([System.IO.Path]::GetTempPath()) `
    ("hmx-d8-sim-" + [Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TempDir | Out-Null

# The simulator writes its reference dump to the relative path
# "build/hmx_d8_reference_arrays.txt" (hmx_d8_min_sim.c), so the process working
# directory decides where the dump lands. Running this script from anywhere but
# the repository root used to scatter build/ into the caller's directory and
# made the Python audit skip, which then looked like a mutation failure. Pin the
# working directory to the repository root for the whole run.
$pushedLocation = $false
Push-Location $Root
$pushedLocation = $true

$gccExit = 1
$gccChecks = "unknown"
$o0Status = "SKIP (not evaluated)"
$clangStatus = "SKIP (not evaluated)"
$feasStatus = "SKIP (not evaluated)"
$pythonStatus = "SKIP (not evaluated)"
$failed = $false

try {
    # ---------------- gcc -O2 (gate owner) ----------------
    $gcc = Get-Command gcc -ErrorAction SilentlyContinue
    if (-not $gcc) {
        Write-Host "d8_sim_gcc=FAIL (gcc not found on PATH)"
    } else {
        $gccExe = Join-Path $BuildDir "hmx_d8_sim.exe"
        & $gcc.Source "-std=gnu11" "-O2" "-Wall" "-Wextra" "-Werror" `
            "-ffp-contract=off" "-I" (Join-Path $Root "host_tests\hmx_acc_residual_rpc") `
            "-o" $gccExe $Source "-lm"
        if ($LASTEXITCODE -ne 0) {
            Write-Host "d8_sim_gcc=FAIL (compile exit $LASTEXITCODE)"
        } else {
            $gccOut = & $gccExe 2>&1 | Out-String
            $gccExit = $LASTEXITCODE
            Write-Host "d8_sim_gcc_exit=$gccExit"
            $gccOut.TrimEnd().Split("`n") | ForEach-Object {
                if ($_ -match '^(d8_ref|d8_diff|d8_safe_vs|d8_fault=|d8_fill_mask|d8_checks=|d8_verdict=|d8_dump=)') {
                    Write-Host $_.Trim()
                }
            }
            $m = [regex]::Match($gccOut, 'd8_checks=(\d+) fail=(\d+)')
            if ($m.Success) { $gccChecks = $m.Value }
            if ($gccExit -ne 0 -or $gccOut -notmatch 'd8_verdict=D8_CPU_READY') {
                $failed = $true
            }
        }
    }

    # ---------------- gcc -O0 cross-check ----------------
    if ($gcc -and $gccExit -eq 0) {
        $o0Exe = Join-Path $TempDir "hmx_d8_sim_o0.exe"
        & $gcc.Source "-std=gnu11" "-O0" "-Wall" "-Wextra" "-Werror" `
            "-ffp-contract=off" "-I" (Join-Path $Root "host_tests\hmx_acc_residual_rpc") `
            "-o" $o0Exe $Source "-lm"
        if ($LASTEXITCODE -ne 0) {
            $o0Status = "FAIL (compile exit $LASTEXITCODE)"
            $failed = $true
        } else {
            $o0Out = & $o0Exe 2>&1 | Out-String
            $o0Exit = $LASTEXITCODE
            $same = $true
            foreach ($key in @("sha256=c9abf30e", "sha256=f0b3b4aa",
                               "sha256=b6328e88", "sha256=5285b463")) {
                if ($o0Out -notmatch [regex]::Escape($key)) { $same = $false }
            }
            if ($o0Exit -eq 0 -and $same -and $o0Out -match 'd8_verdict=D8_CPU_READY') {
                $o0Status = "PASS (same four reference digests)"
            } else {
                $o0Status = "FAIL (exit $o0Exit same_digests=$same)"
                $failed = $true
            }
        }
    }
    Write-Host "d8_sim_o0=$o0Status"

    # ---------------- clang -O2 (cross-compiler) ----------------
    $clang = Get-Command clang -ErrorAction SilentlyContinue
    if (-not $clang) {
        $clangStatus = "SKIP (clang not found on PATH)"
    } else {
        $vswhere = Join-Path ${env:ProgramFiles(x86)} `
            "Microsoft Visual Studio\Installer\vswhere.exe"
        $vcvars = $null
        if (Test-Path -LiteralPath $vswhere -PathType Leaf) {
            $vsInstall = & $vswhere -latest -prerelease `
                -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 `
                -property installationPath
            if ($vsInstall) {
                $candidate = Join-Path $vsInstall "VC\Auxiliary\Build\vcvars64.bat"
                if (Test-Path -LiteralPath $candidate -PathType Leaf) {
                    $vcvars = $candidate
                }
            }
        }
        if (-not $vcvars) {
            $clangStatus = "SKIP (MSVC environment not found)"
        } else {
            $clangExe = Join-Path $TempDir "hmx_d8_sim_clang.exe"
            $cmd = ('@echo off & call "{0}" >nul 2>&1 & "{1}" -std=gnu11 -O2 ' +
                    '-Wall -Wextra -Werror -ffp-contract=off -I "{2}" ' +
                    '-Wno-unused-command-line-argument -rtlib=compiler-rt -o "{3}" "{4}"') -f `
                $vcvars, $clang.Source, `
                (Join-Path $Root "host_tests\hmx_acc_residual_rpc"), `
                $clangExe, $Source
            $buildOut = & cmd.exe /c $cmd 2>&1
            if ($LASTEXITCODE -ne 0) {
                $clangStatus = "SKIP (clang build failed: $buildOut)"
            } else {
                $clangOut = & $clangExe 2>&1 | Out-String
                $clangExit = $LASTEXITCODE
                if ($clangExit -eq 0 -and $clangOut -match 'd8_verdict=D8_CPU_READY') {
                    $clangStatus = "PASS (exit 0)"
                } else {
                    $clangStatus = "FAIL (exit $clangExit)"
                    $failed = $true
                }
            }
        }
    }
    Write-Host "d8_sim_clang=$clangStatus"

    # ---------------- revision-3 contract self-test (CPU only) ----------------
    # The metadata layout, q selector, guard evidence and failure-state gate.
    # It does not replace the D8 numeric model; it tests the host contract.
    $rev3Status = "SKIP (not evaluated)"
    $rev3Checks = "unknown"
    $rev3Src = Join-Path $Root "host_tests\hmx_acc_residual_rpc\hmx_d8_rev3_selftest.c"
    if (-not (Test-Path -LiteralPath $rev3Src -PathType Leaf)) {
        $rev3Status = "FAIL (missing $rev3Src)"
        $failed = $true
    } elseif (-not $gcc) {
        $rev3Status = "SKIP (gcc not found on PATH)"
    } else {
        $rev3Exe = Join-Path $BuildDir "hmx_d8_rev3_selftest.exe"
        & $gcc.Source "-std=gnu11" "-O2" "-Wall" "-Wextra" "-Werror" `
            "-ffp-contract=off" "-I" (Join-Path $Root "host_tests\hmx_acc_residual_rpc") `
            "-o" $rev3Exe $rev3Src
        if ($LASTEXITCODE -ne 0) {
            $rev3Status = "FAIL (compile exit $LASTEXITCODE)"
            $failed = $true
        } else {
            $rev3Out = & $rev3Exe 2>&1 | Out-String
            $rev3Exit = $LASTEXITCODE
            $m = [regex]::Match($rev3Out, 'd8_rev3_checks=(\d+) fail=(\d+)')
            if ($m.Success) { $rev3Checks = $m.Value }
            $rev3Out.TrimEnd().Split("`n") | ForEach-Object {
                if ($_ -match '^(d8_rev3_|d8_contract_)') { Write-Host $_.Trim() }
            }
            $rev3GccOk = ($rev3Exit -eq 0) -and
                ($rev3Out -match 'd8_rev3_verdict=D8_REV3_CPU_CONTRACT_READY')
            $rev3O0Ok = $true
            if ($rev3GccOk) {
                $rev3O0 = Join-Path $TempDir "hmx_d8_rev3_o0.exe"
                & $gcc.Source "-std=gnu11" "-O0" "-Wall" "-Wextra" "-Werror" `
                    "-ffp-contract=off" "-I" (Join-Path $Root "host_tests\hmx_acc_residual_rpc") `
                    "-o" $rev3O0 $rev3Src
                if ($LASTEXITCODE -ne 0) {
                    $rev3O0Ok = $false
                } else {
                    $o0Out = & $rev3O0 2>&1 | Out-String
                    $rev3O0Ok = ($LASTEXITCODE -eq 0) -and
                        ($o0Out -match 'd8_rev3_checks=\d+ fail=0') -and
                        ($o0Out -match 'd8_rev3_verdict=D8_REV3_CPU_CONTRACT_READY')
                }
            }
            $rev3ClangOk = $true
            if ($rev3GccOk -and $clang -and $vcvars) {
                $rev3ClangExe = Join-Path $TempDir "hmx_d8_rev3_clang.exe"
                $cmd = ('@echo off & call "{0}" >nul 2>&1 & "{1}" -std=gnu11 -O2 ' +
                        '-Wall -Wextra -Werror -ffp-contract=off -I "{2}" ' +
                        '-Wno-unused-command-line-argument -rtlib=compiler-rt -o "{3}" "{4}"') -f `
                    $vcvars, $clang.Source, `
                    (Join-Path $Root "host_tests\hmx_acc_residual_rpc"), `
                    $rev3ClangExe, $rev3Src
                $buildOut = & cmd.exe /c $cmd 2>&1
                if ($LASTEXITCODE -ne 0) {
                    $rev3ClangOk = $false
                } else {
                    $cOut = & $rev3ClangExe 2>&1 | Out-String
                    $rev3ClangOk = ($LASTEXITCODE -eq 0) -and
                        ($cOut -match 'd8_rev3_checks=\d+ fail=0')
                }
            }
            if ($rev3GccOk -and $rev3O0Ok -and $rev3ClangOk) {
                $rev3Status = "PASS ($rev3Checks, gcc -O0/-O2, clang -O2)"
            } else {
                $rev3Status = "FAIL (gcc=$rev3GccOk o0=$rev3O0Ok clang=$rev3ClangOk)"
                $failed = $true
            }
        }
    }
    Write-Host "d8_rev3=$rev3Status"

    # ---------------- implementation feasibility (static, CPU only) ----------------
    # Independent of gcc: reads the D8 documents and the existing DSP/host
    # interface. It records the pre-implementation gaps; a non-zero exit is a
    # broken invariant (layout/mask/sequence/interface drift), not a device
    # result. See docs/hmx-v81-d8-implementation-feasibility-audit.md.
    $python = Get-Command python -ErrorAction SilentlyContinue
    if (-not $python) {
        $feasStatus = "SKIP (python not found on PATH)"
    } else {
        & $python.Source (Join-Path $Root "host_tests\hmx_acc_residual_rpc\hmx_d8_implementation_feasibility_test.py")
        $feasExit = $LASTEXITCODE
        Write-Host "d8_feasibility_exit=$feasExit"
        if ($feasExit -eq 0) {
            $feasStatus = "PASS (static audit)"
        } else {
            $feasStatus = "FAIL (exit $feasExit)"
            $failed = $true
        }
    }
    Write-Host "d8_feasibility=$feasStatus"

    # ---------------- independent Python differential ----------------
    $python = Get-Command python -ErrorAction SilentlyContinue
    if (-not $python) {
        $pythonStatus = "SKIP (python not found on PATH)"
    } elseif ($gccExit -ne 0) {
        $pythonStatus = "SKIP (gcc simulator run failed, no dump to audit)"
    } else {
        & $python.Source (Join-Path $Root "host_tests\hmx_acc_residual_rpc\hmx_d8_independent_test.py")
        $pyExit = $LASTEXITCODE
        Write-Host "d8_python_independent_exit=$pyExit"
        & (Join-Path $Root "scripts\run_hmx_d8_mutation_check.ps1")
        $mutExit = $LASTEXITCODE
        Write-Host "d8_mutation_exit=$mutExit"
        if ($pyExit -eq 0 -and $mutExit -eq 0) {
            $pythonStatus = "PASS (independent=exit0 mutation=exit0)"
        } else {
            $pythonStatus = "FAIL (independent=$pyExit mutation=$mutExit)"
            $failed = $true
        }
    }
    Write-Host "d8_python=$pythonStatus"

    # ---------------- revision-3 independent Python contract audit ----------------
    $rev3PyStatus = "SKIP (not evaluated)"
    $python = Get-Command python -ErrorAction SilentlyContinue
    if (-not $python) {
        $rev3PyStatus = "SKIP (python not found on PATH)"
    } elseif ($rev3Status -notmatch '^PASS') {
        $rev3PyStatus = "SKIP (C contract self-test did not pass)"
    } else {
        & $python.Source (Join-Path $Root "host_tests\hmx_acc_residual_rpc\hmx_d8_rev3_contract_test.py")
        $rev3PyExit = $LASTEXITCODE
        Write-Host "d8_rev3_python_exit=$rev3PyExit"
        if ($rev3PyExit -eq 0) {
            $rev3PyStatus = "PASS (independent contract audit)"
        } else {
            $rev3PyStatus = "FAIL (exit $rev3PyExit)"
            $failed = $true
        }
    }
    Write-Host "d8_rev3_python=$rev3PyStatus"

    # ---------------- D8 host gate and classifier (CPU only) ----------------
    # The device run is the only source of real arrays, but the gate and the
    # classifier are pure functions of (rpc_status, slots, meta). This drives
    # every branch with synthetic inputs so a defect is found here rather than
    # after the single registered device session has been spent.
    $hostGateStatus = "SKIP (not evaluated)"
    $hostGateSrc = Join-Path $Root "host_tests\hmx_acc_residual_rpc\probe_d8_host_gate_test.c"
    $gccForGate = Get-Command gcc -ErrorAction SilentlyContinue
    if (-not $gccForGate) {
        $hostGateStatus = "SKIP (gcc not found on PATH)"
    } elseif (-not (Test-Path -LiteralPath $hostGateSrc -PathType Leaf)) {
        $hostGateStatus = "FAIL (missing $hostGateSrc)"
        $failed = $true
    } else {
        $hostGateExe = Join-Path $TempDir "probe_d8_host_gate_test.exe"
        & $gccForGate.Source "-std=gnu11" "-O2" "-Wall" "-Wextra" "-Werror" `
            "-Wno-unused-function" `
            "-I" (Join-Path $Root "host_tests\hmx_acc_residual_rpc") `
            "-o" $hostGateExe $hostGateSrc
        if ($LASTEXITCODE -ne 0) {
            $hostGateStatus = "FAIL (compile exit $LASTEXITCODE)"
            $failed = $true
        } else {
            $hostGateOut = & $hostGateExe *>&1 | Out-String
            $hostGateExit = $LASTEXITCODE
            $hostGateOut.TrimEnd().Split("`n") | ForEach-Object {
                if ($_ -match '^(d8_host_gate)') { Write-Host $_.Trim() }
            }
            if ($hostGateExit -eq 0 -and $hostGateOut -match 'd8_host_gate=PASS') {
                $hostGateStatus = "PASS (gate and classifier, synthetic inputs)"
            } else {
                $hostGateStatus = "FAIL (exit $hostGateExit)"
                $failed = $true
            }
        }
    }
    Write-Host "d8_host_gate=$hostGateStatus"

    # ---------------- D8 operand fixture, reproduced on the CPU ----------------
    # The device run stopped at the operand-FNV gate. This program runs the same
    # generator on the CPU and compares against the registered constants, so the
    # next attempt knows whether the generation or the VTCM path is at fault.
    $fixtureStatus = "SKIP (not evaluated)"
    $fixtureSrc = Join-Path $Root "host_tests\hmx_acc_residual_rpc\probe_d8_fixture_cpu.c"
    if (-not $gccForGate) {
        $fixtureStatus = "SKIP (gcc not found on PATH)"
    } elseif (-not (Test-Path -LiteralPath $fixtureSrc -PathType Leaf)) {
        $fixtureStatus = "FAIL (missing $fixtureSrc)"
        $failed = $true
    } else {
        $fixtureExe = Join-Path $TempDir "probe_d8_fixture_cpu.exe"
        & $gccForGate.Source "-std=gnu11" "-O2" "-Wall" "-Wextra" "-Werror" `
            "-I" (Join-Path $Root "host_tests\hmx_acc_residual_rpc") `
            "-o" $fixtureExe $fixtureSrc
        if ($LASTEXITCODE -ne 0) {
            $fixtureStatus = "FAIL (compile exit $LASTEXITCODE)"
            $failed = $true
        } else {
            $fixtureOut = & $fixtureExe *>&1 | Out-String
            $fixtureExit = $LASTEXITCODE
            $fixtureOut.TrimEnd().Split("`n") | ForEach-Object {
                if ($_ -match '^(d8_fixture_cpu|d8_fixture |d8_vs_device)') { Write-Host $_.Trim() }
            }
            if ($fixtureExit -eq 0 -and $fixtureOut -match 'd8_fixture_cpu=PASS') {
                $fixtureStatus = "PASS (generator reproduces the registered FNVs)"
            } else {
                $fixtureStatus = "FAIL (exit $fixtureExit)"
                $failed = $true
            }
        }
    }
    Write-Host "d8_fixture_cpu=$fixtureStatus"

    # ---------------- D8 window model against every recorded device run ----------------
    # "The pack left no trace" and "the pack wrote a floored copy" produce the same
    # window bytes, so the two can only be told apart by computing the bytes. This
    # rebuilds the tiles and each recorded build's windows from that build's symbol
    # layout (shift = ahi_local % 128, prefix = the bytes just below the array) and
    # compares against what the device printed: six runs, thirteen values.
    $modelStatus = "SKIP (not evaluated)"
    $modelSrc = Join-Path $Root "host_tests\hmx_acc_residual_rpc\probe_d8_window_model_cpu.c"
    if (-not $gccForGate) {
        $modelStatus = "SKIP (gcc not found on PATH)"
    } elseif (-not (Test-Path -LiteralPath $modelSrc -PathType Leaf)) {
        $modelStatus = "FAIL (missing $modelSrc)"
        $failed = $true
    } else {
        $modelExe = Join-Path $TempDir "probe_d8_window_model_cpu.exe"
        & $gccForGate.Source "-std=gnu11" "-O2" "-Wall" "-Wextra" "-Werror" `
            "-I" (Join-Path $Root "host_tests\hmx_acc_residual_rpc") `
            "-o" $modelExe $modelSrc
        if ($LASTEXITCODE -ne 0) {
            $modelStatus = "FAIL (compile exit $LASTEXITCODE)"
            $failed = $true
        } else {
            $modelOut = & $modelExe *>&1 | Out-String
            $modelExit = $LASTEXITCODE
            $modelOut.TrimEnd().Split("`n") | ForEach-Object {
                if ($_ -match '^d8_window_model') { Write-Host $_.Trim() }
            }
            if ($modelExit -eq 0 -and $modelOut -match 'd8_window_model_cpu=PASS') {
                # Count only the per-run case lines ("... dev=... match"), not the
                # diag3 prefix controls, which also end in "match" but are
                # arrangement controls rather than device values.
                $hits = ([regex]::Matches($modelOut, ' dev=[0-9a-f]{8} match')).Count
                $modelStatus = "PASS ($hits recorded device values reproduced, one mechanism; prefix_independence + diag3_prefix_is_unique OK)"
            } else {
                $modelStatus = "FAIL (exit $modelExit)"
                $failed = $true
            }
        }
    }
    Write-Host "d8_window_model_cpu=$modelStatus"

    # ---------------- pack source alignment, measured on the Hexagon ISS ----------------
    # The operand-FNV gate failed on every D8 build because d8_pack_tile reads its
    # source through `const HVX_Vector *`: the load is the ALIGNED vmem form, and
    # that form floors a misaligned address to 128 B instead of using its low seven
    # bits. The four source arrays sat at 0x...20 (diag4) and 0x...28 (diag2), so
    # each tile was copied from 32 / 40 bytes BEFORE the array.
    #
    # This runs the rule on the v81 ISS so the mechanism stays visible in a fast
    # loop. It is a reproduction, not a device result, and it never touches adb.
    # The load-bearing regression check is the symbol-VMA rule in
    # scripts/audit_hmx_d8_disasm.ps1, which runs against the shipped object.
    $alignStatus = "SKIP (not evaluated)"
    $alignSrc = Join-Path $Root "host_tests\hmx_acc_residual_rpc\probe_d8_pack_align_sim.c"
    $hexRoot = "C:\Qualcomm\Hexagon_SDK\6.6.0.0\tools\HEXAGON_Tools\19.0.07\Tools"
    $hexClang = Join-Path $hexRoot "bin\hexagon-clang.exe"
    $hexSimExe = Join-Path $hexRoot "bin\hexagon-sim.exe"
    $hexInc = Join-Path $hexRoot "lib\clang\19\include"
    if (-not (Test-Path -LiteralPath $alignSrc -PathType Leaf)) {
        $alignStatus = "FAIL (missing $alignSrc)"
        $failed = $true
    } elseif (-not (Test-Path -LiteralPath $hexClang) -or -not (Test-Path -LiteralPath $hexSimExe)) {
        $alignStatus = "SKIP (Hexagon toolchain not installed)"
    } else {
        $alignElf = Join-Path $TempDir "d8_pack_align.elf"
        & $hexClang "-mv81" "-mhvx" "-mhvx-length=128b" "-O2" "-Wall" "-Wextra" "-Werror" `
            "-I" $hexInc "-o" $alignElf $alignSrc 2>&1 | Out-Null
        if ($LASTEXITCODE -ne 0) {
            $alignStatus = "FAIL (compile exit $LASTEXITCODE)"
            $failed = $true
        } else {
            $alignOut = & $hexSimExe "--mv81" $alignElf *>&1 | Out-String
            $alignExit = $LASTEXITCODE
            $alignOut.TrimEnd().Split("`n") | ForEach-Object {
                if ($_ -match '^d8_pack_align') { Write-Host $_.Trim() }
            }
            if ($alignExit -eq 0 -and $alignOut -match 'd8_pack_align_sim=PASS') {
                $mech = if ($alignOut -match 'mechanism=\(([a-z_0-9]+),([a-z_0-9]+)\)') {
                    "$($Matches[1]),$($Matches[2])"
                } else { "unknown" }
                $alignStatus = "PASS (v81 ISS: misaligned aligned-form vmem floors to 128 B: $mech)"
            } else {
                $alignStatus = "FAIL (exit $alignExit)"
                $failed = $true
            }
        }
    }
    Write-Host "d8_pack_align_sim=$alignStatus"

    # ---------------- D8 disassembly audit rules (synthetic text only) ----------------
    # No V81 binary exists here. This runs the rule engine on a synthetic
    # fixture and its mutations; it is not a passed audit of a real object.
    $disasmStatus = "SKIP (not evaluated)"
    $disasmTest = Join-Path $Root "scripts\test_hmx_d8_disasm_audit.ps1"
    if (-not (Test-Path -LiteralPath $disasmTest -PathType Leaf)) {
        $disasmStatus = "FAIL (missing $disasmTest)"
        $failed = $true
    } else {
        $disasmOut = & $disasmTest *>&1 | Out-String
        $disasmExit = $LASTEXITCODE
        $disasmOut.TrimEnd().Split("`n") | ForEach-Object {
            if ($_ -match '^(d8_disasm_audit_test)') { Write-Host $_.Trim() }
        }
        if ($disasmExit -eq 0 -and $disasmOut -match 'd8_disasm_audit_test=PASS') {
            $disasmStatus = "PASS (synthetic rules only, no real V81 object)"
        } else {
            $disasmStatus = "FAIL (exit $disasmExit)"
            $failed = $true
        }
    }
    Write-Host "d8_disasm_rules=$disasmStatus"

    # ---------------- D8 host digest self-test (re-analysis R-1 gate) ------------
    # c117515's host hashed the returned slots in raw crouton order while the
    # registered references are sha256 of the decoded cell order; a
    # declaration-vs-model check could not see it. This gate runs the
    # exact-double reference derivation and the host's own digest path, with the
    # raw-order array as a negative control. It would have caught R-1 without a
    # device.
    $digestSelfStatus = "SKIP (not evaluated)"
    $exactRefsSrc = Join-Path $Root "host_tests\hmx_acc_residual_rpc\hmx_d8_exact_refs_test.py"
    $digestSelfSrc = Join-Path $Root "host_tests\hmx_acc_residual_rpc\probe_d8_digest_selftest.c"
    $pyForDigest = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pyForDigest -or -not $gccForGate) {
        $digestSelfStatus = "SKIP (python or gcc not found on PATH)"
    } elseif (-not (Test-Path -LiteralPath $exactRefsSrc -PathType Leaf) -or
              -not (Test-Path -LiteralPath $digestSelfSrc -PathType Leaf)) {
        $digestSelfStatus = "FAIL (missing self-test source)"
        $failed = $true
    } else {
        $exactOut = & $pyForDigest.Source $exactRefsSrc *>&1 | Out-String
        $exactExit = $LASTEXITCODE
        $exactOut.TrimEnd().Split("`n") | ForEach-Object {
            if ($_ -match '^d8_exact_refs') { Write-Host $_.Trim() }
        }
        if ($exactExit -ne 0 -or $exactOut -notmatch 'd8_exact_refs=PASS') {
            $digestSelfStatus = "FAIL (exact reference derivation exit $exactExit)"
            $failed = $true
        } else {
            $digestSelfExe = Join-Path $TempDir "probe_d8_digest_selftest.exe"
            & $gccForGate.Source "-std=gnu11" "-O2" "-Wall" "-Wextra" "-Werror" `
                "-Wno-unused-function" `
                "-I" (Join-Path $Root "host_tests\hmx_acc_residual_rpc") `
                "-o" $digestSelfExe $digestSelfSrc
            if ($LASTEXITCODE -ne 0) {
                $digestSelfStatus = "FAIL (compile exit $LASTEXITCODE)"
                $failed = $true
            } else {
                $digestOut = & $digestSelfExe (Join-Path $Root "build\hmx_d8_exact_reference_arrays.txt") *>&1 | Out-String
                $digestExit = $LASTEXITCODE
                $digestOut.TrimEnd().Split("`n") | ForEach-Object {
                    if ($_ -match '^d8_digest_selftest') { Write-Host $_.Trim() }
                }
                if ($digestExit -eq 0 -and $digestOut -match 'd8_digest_selftest=PASS') {
                    $digestSelfStatus = "PASS (exact-double references; raw-order negative control)"
                } else {
                    $digestSelfStatus = "FAIL (exit $digestExit)"
                    $failed = $true
                }
            }
        }
    }
    Write-Host "d8_digest_selftest=$digestSelfStatus"
} finally {
    if (Test-Path -LiteralPath $TempDir) {
        Remove-Item -LiteralPath $TempDir -Recurse -Force -ErrorAction SilentlyContinue
    }
    if ($pushedLocation) {
        Pop-Location
    }
}

Write-Host "d8_sim_gcc_checks=$gccChecks"
Write-Host "d8_rev3_checks=$rev3Checks"
if ($gccExit -ne 0) { $failed = $true }
if ($failed) {
    Write-Host "d8_sim=FAIL (gcc=$gccExit o0='$o0Status' clang='$clangStatus' rev3='$rev3Status' rev3_python='$rev3PyStatus' host_gate='$hostGateStatus' disasm='$disasmStatus' feasibility='$feasStatus' python='$pythonStatus')"
    exit 1
}
Write-Host "d8_sim=PASS"
exit 0
