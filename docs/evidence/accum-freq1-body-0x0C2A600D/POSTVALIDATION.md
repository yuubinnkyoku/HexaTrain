# ACCUM-FREQ1 — Phase E independent post-validation record

Date: 2026-12-23. Validated branch `codex/hmx-accum-freq1-20261222`,
commits `c25e4f7` (Phase B) and `df19afe` (Phase D). **Result: Phase E
PASS — all items agree. H_intrinsic confirmed. accum-freq1 is closed.
No device contact.**

## Verified

- Order: Phase B PASS `c25e4f7` (15:41Z) → run (17:18Z) → Phase D record
  `df19afe` (17:19Z), correct.
- Evidence sha256 match READINGS (identity/gate-audit have CRLF blob
  bytes, so hashes match after CR restoration; 162+2=164, 757+16=773).
- **diff0 mechanically proven**: all **768/768 `accum_sha` blocks**
  equal accum-f1's session (whose raw-slot independent recomputation
  passed Phase E). **129/129 stats/pooled lines** identical, and
  G2/G3/boundary/label lines identical. No 3.67MB retransfer needed.
- **All 896 metadata words compared** to f1: **exactly 101 words
  differ** — 96 counter words (8 seeds×{plain4,B3 8}; all match Phase B
  independent arithmetic: mma136/408, sync168/850, mx16, prologue
  680/10880, mid408/6528), schema/stamp/build_id, total_sync1426→8146,
  and word3 (run-varying non-contract framework word: accum-1=51007,
  f1=52182, freq1=195383). All other words identical: word28=0x10010001,
  guards, sentinel, operand log, FNV triple, restore, seed echo,
  **FNV512** (f1 unchanged + accum-f1 Phase E zero-diff to expected.h),
  tail zeros.
- identity build_id0x0c2a600d MATCH; ACQUIRE02:18:18→RELEASE02:18:47
  JST pid1348; retry0; budget consumed.
- Terminal `B3_R2_ACC_CELL_OUT_OF_SET` follows from byte/block-identical
  data + policy + deterministic first-match.

## Conclusion

**H_intrinsic confirmed.** Changing readout frequency from every-prefix
to fresh chain/final-only left ACC values bit-identical; repeated
readout side effect is refuted. The six outliers are intrinsic to
accumulation/conversion. The 0.3–0.5% relative deviation is not explained
by a 37-bit rounding model (prereg stated this), so the generation
mechanism remains open. A separate registration is required for the
next discriminator (convert bias/scaling, bank/swap state, operand
delivery, ...).
