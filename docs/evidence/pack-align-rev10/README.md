# pack-align-rev10 — CPU / static evidence for the operand-FNV cause

Recorded 2026-11-30. **No device was touched.** This directory supports
`docs/hmx-v81-d8-pack-misalignment-cause.md`; it is not a device result and it
records no D8 observation.

## What was measured

`d8_pack_tile` reads its source through `const HVX_Vector *`, so the compiler
emits the ALIGNED `vmem` load form, and V81 floors that form's address to 128 B.
The four `*_local` source arrays were not 128 B aligned in any shipped build, so
every operand tile was copied from 32 B (diag4) or 40 B (diag2) before the array.

## Files

| file | what it is |
| --- | --- |
| `nm_shipped.txt` | `.bss` symbols of the shipped diag4 object (`sha256 1d45168f…`, `docs/evidence/diag4-0x0D1A6005/skel.bin`). The four sources are at `0xB320/0xBB20/0xC320/0xCB20`, all `% 128 = 32`. |
| `nm_fixed.txt` | same symbols after the `aligned(128)` fix: `0xB400/0xBC00/0xC400/0xCC00`, all `% 128 = 0`. |
| `d8_pack_tile_shipped.txt` | the helper's body in the shipped object: `v0 = vmem(r1++#0x1)` — the aligned form — and 16 stores. |
| `pack_sources_shipped.txt` | the shipped `build_d8_operands` pack section: four sources via `r18/r19/r17/r1 = add(pc,…)`, destinations `r2`, `r3+0x800`, `r3+0x1000`, `r3+0x1800` with `r3` = base. |
| `audit_shipped_diag4.txt` | the audit on the shipped object: **FAIL, 1 check** — `pack_source_misaligned`, and nothing else in that object fails. |
| `audit_fixed_diag5.txt` | the audit on the fixed diagnostic build `diag5align.so` (`sha256 939935af…`): **PASS**, `pack_source_align=PASS`. |
| `iss_pack_align.txt` | `probe_d8_pack_align_sim.c` on `hexagon-sim --mv81`: aligned source copies exactly; `+32` and `+40` both classify `floored_to_128`. |
| `iss_full_prologue.txt` | `probe_d8_pack_sim.c` on the same ISS: the whole prologue — generate, pack with 16 x 128 B vmem stores, hash VTCM — with the arrays carrying `aligned(128)`. The four FNVs are the registered ones, and the printed `sim_pack_head ahi` line is the expected `results[75..90]` of the confirmation run. |
| `window_model.txt` | `probe_d8_window_model_cpu.c`: the four windows rebuilt for **every recorded run** from that run's symbol layout. 13 distinct device values over 6 runs, all reproduced, plus the aligned case giving the four registered constants. |

## The six runs, one parameter each

| run | stamp | binary | `ahi_local` | s | prefix | reproduced |
| --- | --- | --- | --- | --- | --- | --- |
| session 3 | `0x4D8B1125` | here | `0xA320` | 32 | `e3c1_x` tail | 4/4 |
| diag1 | `0x0D1A6001` | in `docs/evidence/` | `0xA320` | 32 | `e3c1_x` tail | 4/4 |
| diag4 | `0x0D1A6005` | in `docs/evidence/` | `0xB320` | 32 | `e3c1_x` tail | 4/4 |
| diag2 | `0x0D1A6002` | in `docs/evidence/` | `0xA328` | 40 | x tail + `local0/1/fnv` | 1/1 (only window 1 recorded) |
| diag3 | `0x0D1A6004` | in `docs/evidence/` | `0xA3C0` | 64 | `hmx_d8_diag_attr` tail (zeros) + `local0/1` + pad | 4/4 |
| sessions 1, 2 | `0x4D8B1121` / `…23` | **not preserved** | *measured* from `alo/whi/wlo` | 64 | `e3c1_x` tail, 64 B (assumed, for `w0` only) | 4/4 (identical between the two) |

For `k >= 1` the window is `tile[k-1][2048-s:] ++ tile[k][:2048-s]`, so
`alo/whi/wlo` depend on `s` alone: `s = 32` gives `03091750 / C1AE2CA5 / 6AB603FA`,
`s = 64` gives `D0E0C444 / 9C9FE034 / 29A90A5C`, and `s = 40` would give
`D3CF8695 / 1C4D7F74 / 7A74D36C`, which no run has ever printed.

## Reproduce

```powershell
$env:PATH = "C:\Qualcomm\Hexagon_SDK\6.6.0.0\tools\HEXAGON_Tools\19.0.07\Tools\bin;$env:PATH"

# 1. the shipped object fails on exactly one rule
hexagon-llvm-objdump -d --no-show-raw-insn `
  --disassemble-symbols=run_mode46_d8_one_trial `
  docs\evidence\diag4-0x0D1A6005\skel.bin | Out-File build\d8disasm\diag4_shipped.txt
pwsh -File scripts\audit_hmx_d8_disasm.ps1 `
  -DisasmPath build\d8disasm\diag4_shipped.txt -DiagnosticBuild `
  -Symbol run_mode46_d8_one_trial -BaseRegister r0 `
  -ObjectPath docs\evidence\diag4-0x0D1A6005\skel.bin `
  -PackSymbol build_d8_operands `
  -ExpectSym @{ 'run_mode46_d8_one_trial' = @(16, 39) }

# 2. the fixed build passes
pwsh -File scripts\build_hmx_d8_skel.ps1 -Stamp 0x0D1A6006 -Out diag5align.so -Diag
hexagon-llvm-objdump -d --no-show-raw-insn `
  --disassemble-symbols=run_mode46_d8_one_trial build\d8skel\diag5align.so |
  Out-File build\d8disasm\diag5align.txt
pwsh -File scripts\audit_hmx_d8_disasm.ps1 `
  -DisasmPath build\d8disasm\diag5align.txt -DiagnosticBuild `
  -Symbol run_mode46_d8_one_trial -BaseRegister r0 `
  -ObjectPath build\d8skel\diag5align.so -PackSymbol build_d8_operands `
  -ExpectSym @{ 'run_mode46_d8_one_trial' = @(16, 39) }

# 3. the hardware rule, on the ISS
hexagon-clang -mv81 -mhvx -mhvx-length=128b -O2 `
  -I "C:\Qualcomm\Hexagon_SDK\6.6.0.0\tools\HEXAGON_Tools\19.0.07\Tools\lib\clang\19\include" `
  -o build\d8pack\pack_align.elf host_tests\hmx_acc_residual_rpc\probe_d8_pack_align_sim.c
hexagon-sim --mv81 build\d8pack\pack_align.elf

# 4. the whole prologue with the fixed arrays, on the ISS
hexagon-clang -mv81 -mhmx -mhvx -mhvx-length=128b -O2 `
  -I "C:\Qualcomm\Hexagon_SDK\6.6.0.0\tools\HEXAGON_Tools\19.0.07\Tools\lib\clang\19\include" `
  -I host_tests\hmx_acc_residual_rpc `
  -o build\d8pack\pack_sim.elf host_tests\hmx_acc_residual_rpc\probe_d8_pack_sim.c
hexagon-sim --mv81 build\d8pack\pack_sim.elf

# 5. every recorded run's windows, rebuilt from that run's symbol layout
gcc -std=gnu11 -O2 -Wall -Wextra -Werror -Ihost_tests\hmx_acc_residual_rpc `
  -o build\d8pack\window_model.exe `
  host_tests\hmx_acc_residual_rpc\probe_d8_window_model_cpu.c
build\d8pack\window_model.exe
```

`nm_all_builds.txt` is the symbol layout of every preserved binary, read with
`hexagon-nm -S`; it is what the layout column of the table above comes from.

The audit writes through `Write-Host`, so redirecting it needs `*>&1`: `| Out-File`
alone captures nothing.

## Why the shipped value is `0x6EC2C551` and not the tile

The floored slice at `0xB300` is 32 bytes of `e3c1_x[1020..1023]` followed by
`ahi_local`. Its FNV over 2048 bytes is `0x6EC2C551`; the tile's own FNV is the
registered `0xC6231266`. The window content is therefore the pack's output, not
unwritten `.bss` and not a memory the VTCM pointer aliased.

## Structural assertions added 2026-12-06

Two properties that the model relies on are now checked, not asserted:

```
d8_window_model prefix_independence=OK (windows 1..3 depend on s only)
d8_window_model diag3_prefix attr0+locals   w0=e54264bf want=e54264bf match
d8_window_model diag3_prefix zero           w0=7da6892f want=7da6892f match
d8_window_model diag3_prefix x              w0=57a0ec09 want=57a0ec09 match
d8_window_model diag3_prefix_is_unique=OK
```

`prefix_independence` re-hashes every case's windows 1..3 with `prefix ^ 0xFF` and requires identical digests. That is why sessions 1/2's `s = 64` is *measured*: `alo/whi/wlo` contain no prefix, so three device numbers fix `s` without any layout assumption. Only window 1's prefix is inferred for those two runs.

`diag3_prefix_is_unique` pins the arrangement around diag3's arrays from one measured digest: three candidate prefixes at `s = 64` give `E54264BF` (the measured value), `7DA6892F` (locals absent) and `57A0EC09` (arrays adjacent to `e3c1_x`).
