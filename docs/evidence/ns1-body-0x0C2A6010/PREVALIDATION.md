# ns-1 rev2 — Phase B pre-validation: PASS (run authorized)

Date: 2026-12-26 JST. Vibe independently re-validated rev2 commit
`53c3603` and recorded the result in HexaTrain Knowledge §119 (and
retained §118 for rev1/Phase B history). **Verdict: Phase B rev2 PASS;
device run authorized, subject to the registered budget.**

## Independently confirmed

- **Diff `3bbc985` (rev1) ↔ `53c3603` (rev2)**: handler change is the
  minimal F1 fix only — comment + `hmx_ns1_zero[1024]` declaration +
  zero initializer + the three diagonal wlo `ident→zero` replacements.
  read_pair's plain `−h·I` with ident and arm P are unchanged; six
  b3_add calls; mma_b3=90 unchanged. Contract changes only schema
  `0x0C2A5013` / stamp `0x0C2A6010`; runner changes STAMP/SKEL/
  EXPECT_SHA/DEVDIR (`ns1rev2`)/PROJECT (`hexatrain-ns1-rev2`) and
  prereg binding. Branch HEAD `53c3603`; +7,960/−19, 42 files.
- **Fixture/digests**: seed reconstruction reproduces x0_p and
  x0_b_lo sha256, cases.h `b7d43ef7…`, expected.h `43303822…`;
  fixture digest and stub hash unchanged.
- **Predictions**: pred_p, pred_b, pred_b_ftz match frozen expected.h to
  all digits; low census k0..k5 matches; b-sign-flip negative control
  rejects (nan). F1 as-written reproduces
  `0.328258318642, 2.13968471387, 7000.14813923, nan, nan` (outside
  band), while rev2 as-written zero-wlo equals the intended model.
- **Hash measurements on Vibe's side**: skel 1,146,872B
  `b07c68162feeec97f057b678038ce3b8c61f67d145ec880ddd6e4c07ce04ac1e`;
  host 3,206,400B
  `8d43153130ad5e3127fe24b97ea008a6db99d1d425cb54cd7d0fee31a1f70913`;
  stub `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1`
  unchanged.
- **Audit substance**: the new source-semantics audit compares all six
  b3_add operand lists; CPU 12 PASS, counter 27 PASS, disasm 13 PASS,
  host selftest 16 PASS, preflight PASS (6 51; old modes exit90),
  verify Fast PASS. Two negative controls now pass (b sign flip and
  F1-rev1-as-written rejected).
- **Band**: Vibe's independent recomputation reproduced DSH's numbers
  and reconfirmed the final band unchanged from rev1:
  P each k `[pred_p/3,3·pred_p]` and relP5<0.026; B all five k in one
  complete normal branch or one complete FTZ branch, report observed
  branch.
- **Non-finding**: Vibe's scratch `payload-shortfields.json` had known
  b64 transcription damage (prefix match, sha256 mismatch); digest
  anchor recomputation is authoritative. No effect on rev2 registration.

## Run authorization

With this repo record committed and pushed, the boundary "no device
contact until Phase B PASS recorded" is lifted for the single registered
rev2 body run. Budget **1 build / 1 gate / 1 session / 1 identity /
1 body / 0 retry**; gate project `hexatrain-ns1-rev2`, `--min-mem 1`,
no timeout. Command:

```bash
bash scripts/run_ns1_body.sh > docs/evidence/ns1-body-0x0C2A6010/session.txt 2>&1
```

Phase E (readout three-way comparison, relL2 recomputation, band
judgement, observed branch) is Vibe's.
