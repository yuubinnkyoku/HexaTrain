# Full-tile rev 1 — Phase E independent post-validation record

Date: 2026-12-20. Validated branch `codex/hmx-fulltile-rev1-20261220`,
commit `f258e52` (Phase D record `cfdac63`; Phase B record `de03978`).
Scope: the failed-contract terminal and its evidence. **Result: Phase E
PASS — all items agree.** No device was contacted in Phase E.

## Verified

- **Failure signature and classification.** `ft_contract=FAIL
  first_bad=stream_counts`, `midkernel_tiles=4` vs registered 3,
  vectors=48, prologue 5/80, sync 14. The other gates (counts, identity,
  guards/echo, untouched, sentinel_hits=0, address gate, operand_log,
  restore FNV match=1, all six FNVs, schema/stamp double echo) display
  PASS. By prereg §9/§6, the first contract failure in operand_log /
  restore_checksum / stream_counts / operand_fnv gives
  **`B3_R2_OPERAND_SUPPLY_BLOCKED`** — correct. The host did not compute
  observation (`ft_subcase`/`ft_numeric` are zero-initialized, not data).
- **Cause in code.** After the Wlo copy, `hmx_mode49_ft.h` has
  `++midkernel_tiles` (→1); after the Alo+Whi restores it has
  `++midkernel_tiles; midkernel_tiles += 2;` (→4) instead of
  `+= 2` only (→3). Actual transfers are Wlo/Alo/Whi =3 and the vector
  count 48 is correct. DSH's cause description is accurate.
- **Boundary/budget.** Phase B PASS record `de03978` is 03:44:04Z, 34 s
  before gate ACQUIRE 03:44:38Z. Budget consumed: build1/gate1/session1/
  identity1/body1/retry0; STOP_STATUS=1; no GATE_LOST.
- **Evidence consistency (three points).** After PC recovery, local
  sha256sum and GitHub content hashes for `body-slots.csv` and
  `body-meta.csv` are byte-identical. The four READINGS hashes
  (`body-stdout`, `body-slots`, `body-meta`, `session`) match local
  measurement. `body-slots.csv` contains 6,144 values; its LE-packed
  sha256 matches all six `ft_sha` values in stdout. Records (READINGS,
  worklog §97, PREVALIDATION/§96, README host-size correction to 221,992 B,
  research-priorities) have no transcription errors.

## Offline census (§78.8 type — NOT the registered classification)

Because the contract failed, numerical interpretation is forbidden; this
census is for planning the next registration only:

| half | mismatches | observation |
| --- | ---: | --- |
| P pos | 1/1024 | cell260 `0x27D5→0x27D6`: registered allowed +1 ULP alt (in-set) |
| P neg | 0/1024 | strict exact |
| P recon | 1/1024 | cell260 → `0x27D6`: registered recon alt (in-set) |
| B pos/neg/recon | 0/1024 | strict exact, including cell260 `0x26BC` |

Non-band mismatches 0, out-of-set 0. All captured cell values lie inside
the registered policy, consistent with the N1 rev3 prediction (positive
branch only, +1 direction). This does **not** rescue the run: the
registered classification remains
**`B3_R2_OPERAND_SUPPLY_BLOCKED`**; no post-hoc exception is allowed.

## Next-step note (not a result)

The only fix is removing the extra `++midkernel_tiles;` at the Alo+Whi
restore site (1→3). Scientific data, policy, layout and audits are reusable.
A rev2 would be a new registration with its own Phase A budget.

Lesson for future registrations: runtime counter arithmetic is not caught
by static instruction-count audits. Add a CPU-side unit check on the
counter arithmetic or a negative control for `stream_counts`.

Labels: full-tile rev1 terminal **`B3_R2_OPERAND_SUPPLY_BLOCKED`**;
`B3_R2_SYNC_UNPROVEN` remains the pre-run label (the supply/sync gate was
never passed); C2 `C2_MINIMAL_SEQUENCE_SUPPORTED`, D8
`D8_NO_VIOLATION_OBSERVED`, N1 rev1–3 unchanged. `PROVEN` remains forbidden.
