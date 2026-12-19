# C2 rev 4 — Phase B independent pre-validation record

Date: 2026-12-19. Validated branch `codex/hmx-c2-rev4-20261219`,
commits `3998de8` (rev4 registration) and `76aae74` (contract-record
follow-up). **Result: PRE-VALIDATION PASS — 34 checks, 0 fail.**
No device was touched for this validation.

## Verified

- Independent reconstruction of every §4 digest from the frozen fixture:
  exact P `f0d5969d…`, f32 history P `82107d6e…`, X `3fcddb24…`,
  recon f32 `0e58d8f8…`, recon exact `52ca149a…`, raw-order negative
  controls `f16b548e…` / `0e908149…`.
- Cell 260: exact `0x27D5`, f32 `0x27D4`, X `0x0000`; exact 64×acc is
  +0.3125 ULP from `0x27D5` and −0.6875 ULP from `0x27D6` (consistent with
  worklog §78). Census 1,023 / 475 / 546 / 2, `both_nonzero=0`, FNV
  act/wgt/wtail (`0xC6231266` / `0x8B88609F` / `0xA141C3C9`) reproduced.
- Allowed-set classification both ways: `0x27D5`/`0x27D6` in-set (does not
  reach §6 row 8), `0x27D4`/`0x27D7`/zero out-of-set, no widening to any
  other cell. The rev3 observation (`0x27D6`) is in-set for rev4; its digest
  is reported p=0 but digest is not a gate.
- Implementation/disassembly: echo = 4 scalar reads + 2 metadata writes
  (w29/w31) with the correct combine hi/lo semantics; refill = 4 regions ×
  32 `memw` of `0x5A5A5A5A`; order is
  `vmem fill → syncht → echo → refill → syncht → mxclracc`. w29/w31 are
  confirmed non-gate in the contract header (`reserved_ok` unconditional).
  `audit.txt` = 85 checks, fail 0.
- §5.2 metadata (schema `0x0C2A5005`, stamp `0x0C2A6002` twice, echo
  expectations, other 28 words unchanged), §9 classifier order, §11/§15
  budget 1 build / 1 session / 1 attempt / 0 retry within standing approval.
- SHA-256 measured equal: skel `bf456532…` 34,936 B, host `008495c1…`,
  unchanged stub `04539410…`; §12 CPU validation record matches the Phase A
  report.

The §15 condition (second-reader PASS recorded in the repository) is met by
worklog §80. The single rev4 run is now permitted under the standing owner
approval; no per-run approval is needed. The runner must still respect all
Tier 2 and §0 gate conditions.
