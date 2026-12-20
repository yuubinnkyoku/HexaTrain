# N1 rev 3 — Phase E independent post-validation record

Date: 2026-12-20. Validated branch `codex/hmx-n1-rev3-20261220`, commit
`9e39b83` (Phase D record), with Phase B PASS record `9371a7a` made before
the gate. **Result: Phase E PASS.** `N1_ACC_BOUNDARY_DEVIATION_UNMODELED`
is confirmed. No device was contacted in Phase E.

## §78 transcription-free verification chain

- Local evidence: `body-slots.csv` 51,349 B, SHA-256 `801e7f72…f67969b9`
  (14,336 values, max 26,468). `body-meta.csv` has 32 words and differs
  from rev2 only at w9/w24 (stamp `0x0C2A6005`) and w23 (schema
  `0x0C2A5008`); the other 29 words are identical. `session.txt` shows
  preflight PASS, STOP_STATUS=0. The 14 observed digests match stdout.
- GitHub: Phase B PASS commit `9371a7a` is timestamped **00:15:04Z**, 20
  seconds before gate ACQUIRE (09:15:24 JST = 00:15:24Z). `9e39b83` is the
  branch head and contains the 16 expected evidence/doc files.
- GitHub blob text SHA-256 of `body-slots.csv` equals the local measured
  hash; local == GitHub == server analysis. `cases.h`/`expected.h` differ
  only by local CRLF ↔ GitHub blob LF: after LF normalization the hashes
  match (`b7e2e83d…` / `564e781c…`), confirming byte-level content twice.
- Independent server-side model reconstruction from the GitHub-pinned
  `9e39b83` artifacts: all **57,344/57,344 expected values** and
  **7,168/7,168 boundary-mask values** match, and all 56 expected digest
  values match. All 14 observed digests match stdout.
- Per-cell: mismatch slots **[28,28,57,61]** for M0..M3, `matching_models=0`,
  M0 boundary/non-boundary **28/0**. The negative half matches M0 on
  **7,168/7,168 slots**; all 28 deviations are positive-half +1 ULP
  (`0x27D5→0x27D6`), boundary mask set, d=0.1875 ULP. They are B1 cell260
  plus 27/32 B6 diagonals; the five B6 diagonals s=1,5,11,15,24 match M0.
  Control cells at the same d (B2 128, B3 256, B7 256 cells) all match M0:
  **an order-dependent boundary deviation was numerically confirmed**.
- §8 classification: not exact (M0 mismatches 28) → not one model
  (`matching_models=0`) → all M0 mismatches boundary → **`N1_ACC_BOUNDARY_DEVIATION_UNMODELED`**.

## Phase E findings for full-tile design

- B1 positive half equals **M3 (f32 pair-tree) 1024/1024**, including cell
  260 `0x27D6`. B6 positive-half matches are M0/M1 997, M2 1000, M3 996
  of 1024; B7 positive matches only M0/M1. Thus no single registered model
  describes all conditions (`matching_models=0`), consistent with the
  registered terminal class.
- A simple boundary-distance tolerance set cannot represent the deviation:
  same-d cells elsewhere match M0 and the outcome differs across
  same-multiset orderings.

## Implementation notes

- The Phase E validator's prior SHA issue was a signed `Int32Array` compare
  for K values ≥2^31, not cbrt precision. The K table was rebuilt with
  exact BigInt integer cube roots (`icbrt(p<<96) − (icbrt(p)<<32)`) and
  compared with `>>> 0`; the 506 KB expected-header hash match verified all
  64 constants.
- No code, evidence, or label from rev1/rev2/rev3 was changed by Phase E.

Labels confirmed: `B3_R2_SYNC_UNPROVEN`, C2
`C2_MINIMAL_SEQUENCE_SUPPORTED`, D8 `D8_NO_VIOLATION_OBSERVED`, rev1 N1
`N1_CONTRACT_FAILED`, rev2 N1 `N1_ACC_UNMODELED`, **rev3 N1
`N1_ACC_BOUNDARY_DEVIATION_UNMODELED`**. Rev3 budget is fully consumed;
no additional device contact was made.
