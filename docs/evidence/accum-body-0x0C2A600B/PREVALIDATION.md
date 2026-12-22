# ACCUM-1 — Phase B independent pre-validation record

Date: 2026-12-22. Validated branch `codex/hmx-accum-1-20261222`, commit
`2d0e56c` (parent `d63b7b9`). Mode 50, q6, schema `0x0C2A500E`,
stamp `0x0C2A600B`. **Result: Phase B PASS — no blocker. No device was
touched.**

## Verified by Vibe independent rebuild

- Lineage `2d0e56c ← d63b7b9`; worktree and docs actual checks passed.
  Vibe's independent fixture regeneration matched **all registered
  digests and all statistics exactly**. The per-step FNV table matched
  **512/512** (one transcription omission was confirmed against the
  actual file value `0x066DF76C`).
- Both audit scripts were re-run unmutated: **output reproduced exactly
  (21/7 checks PASS)**. Preflight positives and 47/48/49 negatives
  (exit90) matched.
- Host selftest 25 checks verified against prereg §3: 10 contract
  mutations rejected, baseline → `ROUNDING_DOMINATED`, boundary unique
  65761, G2 out-of-set, all five terminals synthetic and precedence
  (contract > G2 > G3).
- Evidence contract, README, worklog §117, research-priorities, and
  audit/preflight files all matched.

## Negative-control sensitivity (Vibe proxy run)

Vibe transferred the DSH audits, handler/contract and disasm text and
applied **15 mutations**: **14 DETECTED**. Counter audit detected
mxclracc-guard removal both sides / site removal, K16→17, NSEEDS8→7,
total_sync1426→1425, boundary131522→131521, B3 sync130→129, B3 MMA48→47.
Disasm audit detected each of mxclracc / convert call / syncht /
sentinel / hvx_lock / memuh removal.

**Single static blind spot (non-blocking):** changing only one of the
two `if (first)` guards to `if (1)` satisfies the counter audit's `in`
test via the other site. But `++c->mx` is inside the guard: the mutation
makes the device-contract `mx` value 16 instead of expected 1/1
(`CONTRACT_FAILED`), and clearing acc every step would also fail
G2/G3. This is fully surrounded by the device-side contract. Together
with the four not-built accum-specific negatives (acc clear, K
off-by-one, stale operands, missing prefix store) this is accepted as
**non-blocking**, analogous to bias-1: stale operands are covered by
512 per-step FNVs and store loss by store/recon counts plus G2.

Phase B PASS record: worklog §118. The single registered session is now
permitted: `bash scripts/run_accum_body.sh`, project
`hexatrain-accum-1`, `--min-mem 1`, no timeout, budget
1 build /1 gate /1 session /1 identity /1 body /0 retry. Use a currently
live `NPU_ADB_SERIAL` endpoint (bias-1's endpoint was proven stale).
