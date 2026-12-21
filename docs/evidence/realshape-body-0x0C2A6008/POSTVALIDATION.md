# Realshape stage 1 — Phase E independent post-validation record

Date: 2026-12-21. Validated branch `codex/hmx-realshape-1-20261220`,
commit `9c20f2c` (chain `9c20f2c → 647870a → 0d0adc9 → 2918362 → 45d866c`).
**Result: Phase E PASS for the failed-contract evidence and
classification. Root cause of the L2 guard failure identified: the
Mode50 L2 guard initialization protocol omitted the scalar refill.**
No device was contacted in Phase E.

## Verified

1. **Evidence measurement:** the six run-file sha256 values equal
   [READINGS.md](READINGS.md): stdout `eb5fced8…`、slots `d57d4204…`、
   meta `ba9d1a6a…`、session、gate_status、gate_audit. The 40 `rs_` lines
   of stdout are verbatim equivalent and `exit_code=8`. `body-slots.csv`
   has 43,008 values (structure only; no numerical interpretation because
   the contract failed).
2. **Metadata 112 words:** L2 guard 0, failure 1 (FAIL_GUARD), VTCM guard
   3, untouched 1, address gate0x1F, selector1586 (mode50/q6), schema/stamp
   echo, sync 14/76/11/11=112, and **all 16 FNV values** match the prereg table.
3. **Classification:** guard is not in the supply set
   (operand_log/restore_checksum/stream_counts/operand_fnv) and not
   sync_count; first-match therefore gives
   **`B3_R2_REALSHAPE_HOST_CONTRACT_FAILED`** — correct. No numeric
   interpretation.
4. **Records/push:** PREVALIDATION (Phase B PASS plus LF blob digest note),
   worklog §105, research-priorities match; GitHub head `9c20f2c`, parent
   chain as above; labels (run-pre `B3_R2_REALSHAPE_SYNC_UNPROVEN`,
   historical labels, no PROVEN) correct.

## Root cause (source and real disasm)

- Mode50 fills the new L2 guards with **only two HVX vmem stores**
  (`45d0-45f0`: vsplat + vmem×2). It has **no scalar refill, no self echo,
  and no immediately following syncht**.
- Modes 47/48/49 registered the sequence **vmem fill → syncht → echo →
  scalar 32×memw refill** (`hmx_c2_scalar_refill_guard`; C2 rev4 lesson:
  only scalar memw is proven to land). Mode49 disasm confirms four refill
  loops with `0x5A5A5A5A`. **Mode50 alone omitted this protocol for the
  new `hmx_rs_l2_arena`.**
- Overwrite hypothesis excluded: stage writes are fixed 2048 B at offsets
  0/2048/4096 with guards at 6144/6272 (no overlap); sentinel_hits=0,
  restore match=1 and all FNV values match, with no evidence of
  out-of-range writes.
- `first_bad_word=0x00000000` = guards are BSS zero = the vmem fill did not
  land (same class as C2 rev3). The `rs_guard_echo l2=0x5a5a5a5a` is NOT
  a Mode50 readback: source copies it from `tmp_ft` (the Mode49 S0 path);
  it is not proof that the Mode50 fill landed.

## Prescription for a future realshape-2 registration

1. Apply the Mode49-identical protocol to `hmx_rs_l2_arena` guards:
   vmem fill → syncht → **self echo** → `hmx_c2_scalar_refill_guard` ×2 →
   syncht.
2. Set GUARD_ECHO words from Mode50's own read, not from `tmp_ft`.
3. The refill syncht additions change the sync counter table (e.g. S1
   76→78); re-enumerate the counter table, audit and prereg.
4. This is a handler change: new Phase A registration and new
   schema/stamp; the failed rev1 record remains historical and unchanged.

The realshape mission question (real-shape supply/sync and numeric gate)
is carried forward to a future realshape-2; this terminal remains
**`B3_R2_REALSHAPE_HOST_CONTRACT_FAILED`**. Phase E PASS is a verification
PASS, not a numerical PASS. `PROVEN` remains unused.
