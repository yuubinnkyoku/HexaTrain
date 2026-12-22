# Bias-1 — Phase B independent pre-validation record

Date: 2026-12-22. Validated branch `codex/hmx-bias-1-20261222`,
commit `5bdb172` (parent `962f978`). Mode 50, q=6, schema
`0x0C2A500D`, stamp `0x0C2A600A`. **Result: Phase B PASS.** No device
was touched.

## Verified

- Lineage: `5bdb172` ← `962f978` ← `25c443d`; GitHub says 30 files in the
  API preview but the huge-diff file list is truncated; actual change
  set was checked: 7 new source files + two probe edits + docs/evidence.
  Realshape assets unchanged.
- Frozen sha256: oracle 917,504 B `9cf77a9f…`, allowed-sets 458,752 B
  `28d21a2b…`, boundary-band `0f277411…`, skel `15ccf824…`, host
  `68922281…` all match.
- **Seed0 S1 oracle = realshape-2 S1 oracle byte-identical** (the
  previous oracle-layout uncertainty is resolved); S0/S2/S3 differ as
  intended because they are newly seeded. r0 is in the q=6 scaled
  domain (64×oracle).
- G2 structure: every one of 114,688 entries has high−low=2 and r0
  nonzero normal. G3 independent recalculation from oracle+r0:
  all 32 seed×sub B3 means |mean|<0.05; maximum **0.012537158 at
  (seed1,S2)** matches registered digits.
- Contract/runner: schema0x0C2A500D; 688 words =48+8×80;
  EXPECT_SYNC {11,78,11,11}; total_sync890; exact one `6 50`;
  old 47/48/49 exit90; four terminal labels; audit36/8/9/21 PASS;
  two old counter negatives FAIL re-recorded; preflight4 controls all
  recorded.
- Docs README/prereg/worklog §111/research-priorities agree.

## Non-blocking wording fix (in this record commit)

prereg §6 had listed unimplemented optional new negatives (seed-loop-1
and stale-operand). It now says they were not implemented and were
accepted as non-blocking: fixed 344,064 results + per-seed FNV +
total_sync890 catch seed-loop-1; stale operands trigger G2 out-of-set
and guard-protocol sync failures. README had already noted this.

Phase B PASS record: worklog §112. The single session is permitted:
`bash scripts/run_bias_body.sh`, project `hexatrain-bias-1`,
`--min-mem 1`, no timeout, budget 1 build /1 gate /1 session /
1 identity /1 body /0 retry.
