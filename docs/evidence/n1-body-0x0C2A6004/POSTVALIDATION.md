# N1 rev 2 — Phase E independent post-validation record

Date: 2026-12-19. Validated branch `codex/hmx-n1-rev2-20261219`, commit
`a47ac86` (Phase D record) with Phase B record `ac6d10d` before the run.
**Result: Phase E PASS. `N1_ACC_UNMODELED` is confirmed.**

## Verification chain (§78, transcription-free)

- Local user-PC evidence: `body-slots.csv` 40,164 B, SHA-256
  `adf12f4899a7f23ccd1c5270007142745f83d56030f4ebb435dd0c1a6ceb934c`
  (CR-free), equals the `n1_slots` line in stdout. `body-meta.csv` has all
  32 expected words (stamp `0x0C2A6004` twice, schema `0x0C2A5007`,
  guards 3/3, untouched=1, W-tail pre/post `0xA7B537C5`, address gate 31,
  act/wgt FNV `0xB750A99E`/`0x4003881F`, echo `0x5A5A5A5A`).
- `session.txt` shows the preflight PASS at L183 (`6 48`; old argument
  absent), IDENTITY OK and STOP_STATUS=0.
- GitHub: `a47ac86` is the pushed branch head including the evidence;
  `ac6d10d` is the Phase B PASS record. GitHub blob text sha256 equals the
  local sha256sum measurement → local == GitHub == server-analysis chain.
- Independent server-side per-cell reconstruction from GitHub-pinned
  evidence: mismatch slots `[6879,6879,6847,6848]`, mismatch cells
  `[6879,6879,6847,6847]`, M0 boundary/non-boundary `3550/3329`,
  `matching_models=0`, boundary-mask counts `[423,576,640,1024,0,535,512]`,
  all 14 observed half-digests and the per-condition breakdown exactly match
  `model-match-summary.csv`.
- §8 classification: not exact (m0>0), not a single model (0 matching), not
  boundary-only (non-boundary 3329>0) → **`N1_ACC_UNMODELED`**.

## Structural observation confirmed (outside classification)

For all seven conditions, both halves equal each other and the M0
negative-branch array in **14,336/14,336 slots**. The positive payload does
not appear in the positive half. The cause is not asserted here; the next
full-tile registration design should consider a control separating the
positive-half store/readback path. This does not change the registered
terminal class.

## Validator implementation note

The Phase E validator's own JavaScript SHA-256 initially had a corrupted
hard-coded K constant table (entries 18+). It was rebuilt from cube roots of
primes at runtime and passed self-tests; the re-run reproduced every hash,
digest, per-cell count and the classification. This was a bug in the
validator, not the registration or N1 evidence. The Phase B implementation,
which passed its own SHA self-test, is unaffected.

Labels confirmed: `B3_R2_SYNC_UNPROVEN`, C2
`C2_MINIMAL_SEQUENCE_SUPPORTED`, D8 `D8_NO_VIOLATION_OBSERVED`, rev1 N1
`N1_CONTRACT_FAILED`, **rev2 N1 `N1_ACC_UNMODELED`**. N1 rev2 budget remains
fully consumed; no further device contact was made in Phase E.
