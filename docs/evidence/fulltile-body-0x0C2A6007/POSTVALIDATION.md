# Full-tile rev 2 — Phase E independent post-validation record

Date: 2026-12-20. Validated branch `codex/hmx-fulltile-rev2-20261220`,
commit `a2f5f41` (parent `ac68412`, whose parent is `28e7e8b`, whose parent
is rev1 `86727d8`). **Result: Phase E PASS — all seven items agree.
rev2 terminal `B3_R2_FULL_TILE_SUPPORTED` is confirmed.** No device contact
during Phase E.

## Verified (seven items)

1. **Process chain:** `86727d8 → 28e7e8b` (Phase A) `→ ac68412` (Phase B
   PASS record, 04:31:45Z) `→ a2f5f41` (run record, 04:35:01Z) = branch
   head, clean. Gate ACQUIRE 04:32:51Z is 66 s after the Phase B record;
   run 04:32:53Z→04:33:19Z lies inside the gate window and
   `stop_status=0`. Rev1 evidence (6006) and frozen files are absent from
   both commits' diffs.
2. **Three-point hash comparison:** GitHub `body-slots.csv` / `body-meta.csv`
   sha256 equal the PC measurement (`a67f1e02…`, `13d892ab…`).
3. **slots ↔ stdout:** the six half arrays (P/B × pos/neg/recon, 1,024
   values each) pack (LE u16) to the six `ft_sha` values exactly; inline
   `ft_slots` equals the CSV.
4. **Reproducibility observation (non-binding):** rev2 `body-slots.csv`
   is byte-identical to rev1's file (same sha). Two builds/two runs
   produced identical numeric data. Rev1's numeric interpretation remains
   forbidden by its contract failure; this is only an observation.
5. **Metadata 56 words:** all gated words match (stamp double echo, schema,
   stream counts 3/48/5/80, sync14, six FNVs, operand log, echo, address
   gate, Rs, bias, trailing six zeros). `body-meta.csv` equals inline
   `ft_meta`.
6. **Independent census / numeric recomputation:** `allowed-sets.csv` ↔
   expected.h arrays 2,048 rows 0 differences; boundary mask P423/B523.
   `observed-vs-allowed.csv` 2,048 rows 0 transcription differences,
   `uses_alt=1` only at P260. Counts match the host's `ft_subcase`/
   `ft_observation` exactly: only P cell260 pos/recon is the registered
   alt `0x27D5→0x27D6`, +1 ULP, d=0.1875, in-set; B all exact. Numeric
   gate re-derived from the host MAE definition (recon half decoded /64
   vs oracle_y, tolerance 1e-9): plain `0.001307244671105`, B3
   `0.0007084098271763`, ratio `1.8453226098`, improved/equal/worsened
   427/597/0 — matches stdout digits and passes ratio≥1.80 / worsened0.
7. **Record comparison:** READINGS.md, worklog §101, research-priorities
   and commit message all equal measurement; no transcription error.

## Labels / closure

- **rev2 terminal: `B3_R2_FULL_TILE_SUPPORTED`** (final decision-tree
  branch; `PROVEN` not used).
- Pre-run `B3_R2_SYNC_UNPROVEN` advanced past the supply/sync gate as the
  registered decision tree says.
- Historical labels unchanged: rev1 `B3_R2_OPERAND_SUPPLY_BLOCKED`, C2
  `C2_MINIMAL_SEQUENCE_SUPPORTED`, D8 `D8_NO_VIOLATION_OBSERVED`, N1
  rev1 `N1_CONTRACT_FAILED`, rev2 `N1_ACC_UNMODELED`, rev3
  `N1_ACC_BOUNDARY_DEVIATION_UNMODELED`.
- The **§83.6 full-tile mission is complete** at rev2 terminal. No
  equipment contact after the record; no extra research-priorities update
  was required by Vibe.
