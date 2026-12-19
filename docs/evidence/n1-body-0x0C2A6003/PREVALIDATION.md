# N1 — Phase B independent pre-validation record

Date: 2026-12-19. Validated branch `codex/hmx-n1-20261219`, commit
`4fd0e2c` (parent C2 rev4 head `59c0d3b`, unchanged). **Result: PASS —
24/24 checks**. No device was touched for this validation.

## Verified

- GitHub `4fd0e2c` is the branch head and already pushed; C2 rev4 branch is
  still `59c0d3b` and C2 evidence unchanged. All 19 changed-file blob SHAs
  agree with GitHub (CSV/header files differ only by CRLF→LF normalization
  on the local mount). The validation used the GitHub-pinned commit after a
  temporary D-drive mount loss; blob-SHA identity made this equivalent.
- **56 digest values** and all **57,344 expected array values**
  (4 models × 7 conditions × 2 halves × 1024) were independently rebuilt
  from the frozen `hmx_n1_cases.h`; cell-by-cell equality with
  `hmx_n1_expected.h`.
- B1 was rebuilt from the frozen fixture seed `0xE3C0117E5EEDF00D` and
  anchors: 0 difference. B1 M0 positive/negative equal the C2 exact P / X
  digests. B1 M3 positive equals the C2 observed P; B1 M3 negative differs
  from the observed X only at cell 267 (as registered in the prereg).
- Boundary mask and counts `[423,576,640,1024,0,535,512]` and the B2–B7
  battery constructions (same-multiset diagonal for B6, single-product B5,
  etc.) were independently reproduced.
- FNV contract constants verified independently after using `Math.imul`:
  aggregate act `0xB750A99E`, wgt `0x4003881F`, B7 W-tail-128
  `0xA7B537C5`. The earlier discrepancy was a JavaScript 53-bit
  multiplication precision bug in the validator, not a registration
  inconsistency. The registration and independent Python test agreed.
- The "combined M0 digest" convention was resolved: it is the double digest
  `SHA-256( raw-SHA-256(pos half) || raw-SHA-256(neg half) )`, and it matched
  all 7 B1..B7 values.
- The B6 wording was corrected (contract-neutral):
  permutation selection used the f32 **accumulator** difference
  (`s_acc != t_acc`), not final output bits. After final RN16, 26 of the 32
  diagonal cells also differ in positive output bits. This note is recorded
  in the prereg and generator comments.

The §15 condition (second-reader PASS recorded in the repository) is met by
worklog §84. The single N1 run is now permitted under the standing owner
approval; no per-run approval is needed. Tier 2 and the §0 gate remain
mandatory.
