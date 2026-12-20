# Full-tile rev 1 — Phase B independent pre-validation record

Date: 2026-12-20. Validated branch `codex/hmx-fulltile-rev1-20261220`,
commit `913466e` (parent `401da92`, 36 files +8051/−7). Mode 49, schema
`0x0C2A5009`, stamp `0x0C2A6006`. **Result: Phase B PASS — all gate items.**
No device was touched for this validation.

## Verified

- Frozen data verified by two paths (PC dump and server-independent
  reconstruction): input_truth `49b0c69c…`, oracle `5f61ff94…`, operands
  `e5193d99…`, plain expected `0e58d8f8…`, b3 expected `687509a2…`,
  boundary-band `e251d3aa…`, allowed-sets `ce89e427…`; every row of
  `policy-digests.csv` is correct.
- Independent reconstruction of the allowed-set policy from scratch:
  both serialized digests, six `hmx_ft_expected.h` arrays over 2,048 cells,
  counts P=423/B=523, overlap=226, P-only=197, B-only=297, recon-two-candidate
  P=211/B=283, no candidate overflow, all CSV rows match; P and B bands differ.
- Cell260 supersession proved cryptographically: restoring only old recon
  values (P=0x27D4, B=0x26BA) yields the frozen plain/b3 digests exactly;
  the new arrays differ from the old only at cell260 plus the four known
  subnormal reconstruction values ((s3,o30),(s3,o31) × 2 subcases).
  New P260=0x27D5 (boundary, alt 0x27D6), B260=0x26BC (strict).
- Disasm/preflight controls: audit 25 checks PASS (mxclracc=2, mma=4,
  convert=4, store=4, vsub=2, syncht=14, bias_loads=2, real V81 object);
  negative bias audit has exactly `FAIL bias1_set_index_setbit_0`;
  preflight PASS (6 49, old args absent); bad 47/48 copies fail with exit
  90 before gate; runner preserves evidence on failure; independent
  negative control DETECTED differences=1; both `|1u` locations and all
  layout constants agree.
- Binaries: skel 84,856 B `7e774389…`, stub 8,128 B `04539410…`, host
  sha256 `50f6de46…` match. **README host-size typo corrected from 222,040
  to 221,992 B in this record commit** (the .sha256 file already recorded
  the actual size; runner gates on sha256).
- Eight "one-character-difference" files in Vibe's view were transcription
  gaps on the record side; GitHub actual 64-char digests are authoritative
  and the content checks pass. Local↔GitHub identity is established by
  clean worktree + complete content check (local remeasurement to be
  repeated in Phase E if the PC is available).

Phase B PASS record: worklog §96. The one full-tile session is now permitted
under §0 (project `hexatrain-fulltile-rev1`, `--min-mem 1`, no timeout),
1 build / 1 session / 1 attempt / 0 retry. Pre-run label
`B3_R2_SYNC_UNPROVEN` is retained for the decision tree.
