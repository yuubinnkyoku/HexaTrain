# Next design proposal — accum-freq1: read-frequency control for the six
# boundary outliers after the accum-f1 retained-convert fix

Status: **design proposal only; not a registration, no code/device
change.** Date 2026-12-22, based on accum-f1 Phase E PASS `d478059`.

## What is established / what remains

accum-f1 changed only the second convert 0x1000→0x1001 (Rs[0]=1 retain)
and reversed the accum-1 readout pattern from near_step99.94% to
near_cum99.995%. **The clear-bit root cause is confirmed.** G3a/G3b/G3c
all pass. The terminal is still `B3_R2_ACC_CELL_OUT_OF_SET` only because
6/131,072 B3 cells exceed G2's ±1 band:

| seed | prefix | cell | obs−baseline | d_ulp (exact oracle) | boundary mask d≤0.25 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 8 | 114 | −5 ULP | 0.0035 | 1 |
| 4 | 9 | 322 | +6 ULP | 0.4311 | 0 |
| 5 | 8 | 424 | +2 ULP | 0.0620 | 1 |
| 6 | 3 | 841 | +2 ULP | 0.2973 | 0 |
| 7 | 13 | 76 | +2 ULP | 0.3212 | 0 |
| 7 | 16 | 443 | +2 ULP | 0.0295 | 1 |

All six have only one sign half active (pos or neg); the recon equals
that half. They are near — but not exclusively inside — the boundary
mask. Three are boundary, three have d_ulp 0.30–0.43. The open question
is: are these six caused by the **repeated per-prefix cvt/readout** even
with retain (a cvt side effect), or by **accumulator rounding over the
16-step chain** independent of read frequency?

Do not widen the allowed set or call them ROUNDING_DOMINATED before this
is separated: that would be post-hoc.

## Proposed minimal discriminator: accum-freq1

Use the **same** fixture, 8 seeds, K16, same layout/scoring as accum-f1;
change only the **read schedule**. All computation is independent,
fresh-chain runs:

For every seed, every variant, and every prefix n=1..16:
1. `mxclracc` once;
2. run the first n registered steps with the retained convert path
   (no intermediate prefix readout — no `cvt.hf=acc`, no store/readback
   until the end);
3. at step n do the normal retained two-convert readout and store the
   recon for (seed,variant,prefix n,cell).

The result array has the same 786,432 raw ints /262,144 logical slots as
accum-f1. Only the read frequency differs: accum-f1 read every prefix on
one chain; accum-freq1 reads once at the end of each fresh n-step chain.
There is no conditional data-dependent branch; reads occur only at the
end of each fresh chain. Per-step operands/FNV/oracle/allowed data are
byte-identical to accum-1/f1.

### Discriminator (pre-register before the run)

Compare per-cell B3 recon **accum-freq1 vs accum-f1** (same fixtures):

- **DIFF=0 (all 786,432 recon ints equal, especially the six)** →
  repeated readout/convert with retain does not alter the accumulator;
  the six outliers are intrinsic to the accumulation/precision path.
  Then a boundary-tolerance/37-bit accumulation model is a separate new
  registration; do not change this terminal.
- **six become in-band / any per-cell diff appears** → the readout
  sequence itself perturbs the accumulator or its rounding; this
  confirms a cvt-side effect despite retain and requires a sequence
  isolation trial before further accumulation work.
- Otherwise report the diff set without relabelling accum-f1.

This trial has no new numeric threshold; terminal labels are the same
accum-1 first-match gates. It answers the unresolved question directly
with the fewest assumptions and no operand/oracle change.

## Estimated scope / budget (for the eventual registration)

- Proposed branch `codex/hmx-accum-freq1-20261222` from `d478059`,
  Mode50/q6, next schema/stamp `0x0C2A5010`/`0x0C2A600D` (DSH
  provisional).
- Same 8 seeds × 16 prefixes × 1024 cells; fresh chains total
  136 steps per seed/variant instead of 16 — ~8.5× accum-f1 compute.
  This is still one body; likely a few-minute gate hold.
- Same retained CVT2 0x1001, same RS_PAIR0x10010001, same 5 policy
  digests, same G2±1 and G3a/b/c bands, same guards/FNV; counts need
  re-enumeration for 136 steps/chain (fresh `mxclracc` once per fresh
  chain, per-prefix readout only once); DSH would design the metadata.
- Budget 1 build /1 gate /1 session /1 identity /1 body /0 retry;
  gate project `hexatrain-accum-freq1`, `--min-mem 1`, no timeout;
  pre-run label `B3_R2_ACC_UNPROVEN`.

If the user prefers no new device run, the alternative is to accept the
accum-f1 terminal as "in-acc chain is rounding-dominated except six
boundary outliers", record that as a boundary-policy limitation, and
proceed to stage④. That choice would not resolve the cvt-vs-intrinsic
question; the proposal above is recommended because it is a single,
clean, same-data discriminator.
