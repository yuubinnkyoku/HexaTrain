# Next proposal — accum-cvt1: multi-scale conversion probe for the six
# intrinsic boundary outliers

Status: design proposal only, 2026-12-23, after accum-freq1 Phase E PASS
(`bd69c0d`). No code/device change.

## Why this is the next discriminator

accum-freq1 gave diff=0 over all 786,432 result ints vs accum-f1:
readout frequency is not the cause. The six outliers (obs−baseline
−5,+6,+2,+2,+2,+2 ULP; three boundary-mask) are intrinsic to the
accumulation/conversion path. G3a/b/c all pass; only these six fail G2.
The deviation (0.3–0.5% relative to the final value) is far larger than
an ordinary 37-bit accumulator rounding error, and the six include
non-boundary cells (d 0.297/0.321/0.431), so neither a simple rounding
model nor the boundary mask explains them.

The remaining cheap distinction is **whether the final accumulator
value itself differs from the exact double oracle, or whether the
sign-split conversion (bias shape0/shape4 + scale64) maps an otherwise
correct accumulator to a value several ULP away.**

## Proposed trial: read the same retained ACC at two scales

Keep accum-f1's 8 seeds ×16 prefixes, S0-shaped tile, operands, oracle,
retained CVT2 0x1001, and every-prefix readout. Add a second bias pair:

- set 0: scale **64**, shape0; set 1: scale64, shape4 (unchanged)
- set 2: scale **32**, shape0; set 3: scale32, shape4 (new; fp16 scale
  value 32 = bits 0x5000)

At every prefix, after the normal scale64 pos/neg readouts (retain),
issue two more retained converts using set2 and set3 and store the
extra `pos32`/`neg32`; `recon32 = pos32 − neg32`. All conversions use
Rs[0]=1 so the same ACC is read four times and is never cleared.
The four-bias-set layout fits the existing bias register bank (4 sets;
current code uses only sets0/1). No operand/oracle changes.

The scale32 expectation is derived from the same exact oracle:
`baseline32 = RN16(32 · oracle)`, with the same ±1 ULP registered band
(and same sign-split construct). Both variants and all seeds/prefixes
are recorded for every readout.

### Pre-registered discriminator

Compare, per cell, whether the existing scale64 outlier and the
independent scale32 readout (after normalizing to its own ULP grid)
agree on the same cell being an outlier:

- **Scale-dependent** (six disappear / different cells fail at32) →
  the conversion/scale path is responsible; next isolate shape0/4 vs
  scale rounding (e.g. alternate shapes/scales) — accumulation not
  blamed.
- **Scale-independent same six** (same cells exceed their ±1 band in
  both scales) → the retained ACC value before conversion differs from
  the exact oracle; conversion is not the source. Next test accumulation
  ordering/operand delivery/37-bit state.
- Mixed/report-only otherwise; accum-f1 terminal is unchanged.

No new numeric model is assumed. The original G2/G3/gates are reported
unchanged; the scale32 arm is diagnostic (its independent ±1 census
and mean/meanabs per prefix are recorded). If the owner prefers no
further run, the alternative is to accept accum-f1 as boundary-limited
and proceed to stage④ with the six-cell caveat; this proposal is
recommended because it directly separates the remaining two classes.

## Provisional registration shape

Proposed branch `codex/hmx-accum-cvt1-20261223` from `bd69c0d`,
Mode50/q6, next schema/stamp `0x0C2A5011`/`0x0C2A600E`. Same 8×16 data;
result layout extended to 6 arrays per prefix:
pos64,neg64,recon64,pos32,neg32,recon32 (1,572,864 ints total).
Metadata same 896 structure with a second output block/index rule to be
specified in Phase A; counts must include four converts per prefix at
both scales (recount from source, not a simple scale of f1). Budget
1 build/1 gate/1 session/1 identity/1 body/0 retry; gate project
`hexatrain-accum-cvt1`, `--min-mem 1`, no timeout; pre-run label
`B3_R2_ACC_UNPROVEN`.
