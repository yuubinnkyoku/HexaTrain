# Realshape stage 1 rev 2 — Phase B independent pre-validation record

Date: 2026-12-22. Validated branch `codex/hmx-realshape-2-20261221`,
commit `b92c671` (parent `fcb578e`). Mode 50, q=6, schema
`0x0C2A500C`, stamp `0x0C2A6009`. **Result: Phase B PASS — no blocker.
No device was touched.**

## Verified (Vibe independent, PC real files and real disasm)

- **Minimal normalized diff:** handler has exactly two changed regions:
  removal of the two `tmp_ft` GUARD_ECHO copy lines, and addition of the
  18-line guard protocol (syncht → self echo×4 → pack_pair16 →
  `hmx_c2_scalar_refill_guard`×2 → syncht). `hmx_rs_contract.h` changes
  only schema `0x0C2A500C` and sync values `{14,78,11,11}`/114.
  Selftest, two audit scripts, runner all as specified.
- **Frozen data byte-identical:** evidence 6 files (allowed-sets,
  boundary-band, oracle, policy-digests, plus CSVs) sha256 equal
  realshape-1; source headers/policy generator also identical after EOL
  normalization. The 55-check independent reconstruction from realshape-1
  carries over unchanged.
- **Counter re-enumeration:** S1 = 4 plain×5 + 4 B3×14 + guard2 = 78;
  total = 114; contract-2 word placement (S1 sync word 73, TOTAL_SYNC
  word36) matches.
- **Protocol in actual disasm:** `45c0 r2=#0x5a5a` → vmem×2 → syncht →
  echo memuh×4 (VTCM +0x2a00/+0x2f80, L2 +0x1800/+0x1880=6144/6272) →
  refill constant `##0x5a5a5a5a`×2 → syncht; exactly the Mode49 order.
  audit.txt disasm17 PASS + counter37 PASS, static syncht=26.
- **New refill negative is real:** removed-refill object fails exactly the
  two new checks and leaves other15 PASS. Old3 negatives and preflight
  (`6 50` exactly once) re-recorded.
- **Binaries/docs:** skel 138,648 B `15cd9bea…`, host 504,952 B
  `05793e81…`, stub unchanged; prereg-2, contract-2, worklog §107,
  research-priorities consistent; echo is non-gate diagnostic, guard bits
  are the gate; labels correct.

## Non-blocking comment fix in this record commit

`run_realshape_body.sh` leading comment said "revision 1"; it is corrected
to "revision 2" (stamp and SKEL filename were already right). No
functional change.

Phase B PASS record: worklog §108. The one registered session is permitted
after this record: `bash scripts/run_realshape_body.sh`, project
`hexatrain-realshape-2`, `--min-mem 1`, no timeout, budget
1 build /1 gate /1 session /1 identity /1 body /0 retry.
