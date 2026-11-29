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
```

The audit writes through `Write-Host`, so redirecting it needs `*>&1`: `| Out-File`
alone captures nothing.

## Why the shipped value is `0x6EC2C551` and not the tile

The floored slice at `0xB300` is 32 bytes of `e3c1_x[1020..1023]` followed by
`ahi_local`. Its FNV over 2048 bytes is `0x6EC2C551`; the tile's own FNV is the
registered `0xC6231266`. The window content is therefore the pack's output, not
unwritten `.bss` and not a memory the VTCM pointer aliased.
