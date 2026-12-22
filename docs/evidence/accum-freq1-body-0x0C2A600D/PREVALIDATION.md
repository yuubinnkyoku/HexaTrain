# ACCUM-FREQ1 — Phase B independent pre-validation record

Date: 2026-12-23 JST. Validated branch `codex/hmx-accum-freq1-20261222`,
commit `4327ba5` (base `17ce7fa`). Mode50 q6, schema `0x0C2A5010`,
stamp `0x0C2A600D`. **Result: Phase B PASS — no blocker. No device
contact.**

## Verified

- Lineage `17ce7fa → 4327ba5` (proposal included in trial branch).
  The only runtime change is `hmx_mode50_accum.h` (+29/−17): `readout`
  flag guards only `hmx_rs_convert_and_read`; fresh-chain double loop
  clears only at j==0 and reads only at j==n−1; no other cvt in the
  handler; slot expression/operands identical to accum-f1.
- Counts independently re-enumerated and match contract exactly:
  mma {136,408}=Σ1..16×{1,3}; sync {168,850} =
  {136×1+16×2, 408×2+16×2+guard2}; prologue680=136×5; mid408;
  **total8146=8×1018+2**. This is the exact extension of f1's per-step
  rates to 136 steps/16 readouts. `mx=16` per variant.
- policy cases/expected untouched (blob-identical), policy-digests.csv
  lists the same frozen 5 sha values; boundary/allowed/oracle copied
  byte-identically. Stub remains `04539410…`.
- disasm cvt#1=0x0001 then cvt#2=0x1001; only unrelated
  `#-0x1000` address offset exists; disasm audit11 PASS. The five
  `0x5a5a5a5a` sites (was3) were disclosed in prereg/contract as
  compiler branch structuring; sentinel semantics unchanged.
- CPU baseline equals accum-1/f1 exactly (max0.020212888093, delta
  −0.000141246317) → fixture unchanged. CPU test12/host selftest26/
  counter27 PASS.
- preflight fail-closed: exact `6 50` only, old arguments synthesized
  by printf so cannot self-match; FAIL stops before gate. PASS and
  bad47/48/49 records match.
- runner new in `4327ba5` (absent in `d478059`): project
  `hexatrain-accum-freq1`, `--min-mem 1`, no timeout, NPU_ADB_SERIAL,
  3 device digest checks, retry0. The API files preview omitted this
  file; branch existence and new-vs-parent were confirmed directly
  (difference +251 lines consistent with the runner).
- prereg §0 verbatim and all four review notes reflected (no claim of
  a 37-bit model, all 786,432 ints comparison, correct terminology,
  hypothesis-specific terminal prediction). worklog §125/priorities
  agree. The worklog ±order change was disclosed as restoration of
  §122–124 misplaced by the previous patch; content unchanged and
  §120→§125 now ordered correctly.

Phase B PASS record: worklog §126. Single session is permitted:
`bash scripts/run_accum_freq1_body.sh`, project
`hexatrain-accum-freq1`, `--min-mem 1`, no timeout, budget
1 build /1 gate /1 session /1 identity /1 body /0 retry. Use a live
`NPU_ADB_SERIAL` endpoint.
