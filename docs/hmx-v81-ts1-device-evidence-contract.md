# TS-1 device evidence contract — Mode 52

Companion to [hmx-v81-ts1-device-prereg.md](hmx-v81-ts1-device-prereg.md).
Phase A, 2026-12-28 JST. No device output yet.

Mode **52**, q6, schema **`0x0C2A5014`**, stamp **`0x0C2A6011`**,
trials1. Results **73,728 ints**; metadata **1024 words**.

## Result layout

All values are raw f16 bits in the low 16 bits of a non-negative
`int`; every value must be in `[0, 65535]`. Rows are the 32×32
matrix in row-major order. Steps are t=1..24.

| slot range | content |
| --- | --- |
| 0..24575 | arm P `W_t` |
| 24576..49151 | arm B `W_t` high |
| 49152..73727 | arm B `W_t` low |

Within each range, step t occupies `(t-1)*1024 .. t*1024-1`.
Arm P runs all 24 steps before arm B. ACC is cleared at the start
of each output and is never carried across steps. W and buf are
persistent VTCM state; `buf_0=0`; `W_0` is the frozen fixture.
Only final `W_t` is output; buf/G/G2/Bm/NS5 intermediates are not.

## Frozen model and band

The fixture is exactly section 2 of the prereg (six SHA-256 values in
`hmx_ts1_cases.h` and `fixture-digests.csv`). FP64 oracles are
`hmx_ts1_oracle_p[24][1024]` and `hmx_ts1_oracle_b[24][1024]`.

For each t and arm:

```
relL2(W_dev_t, W_oracle_t) = sqrt(sum((d)^2) / sum(ref^2))
```

prediction vectors are `hmx_ts1_pred_rel_p[t-1]`,
`hmx_ts1_pred_rel_b[t-1]`, `hmx_ts1_pred_rel_b_ftz[t-1]`,
`hmx_ts1_pred_rel_f32[t-1]` (the f32 vector is report-only).

The registered band is `[pred/3, 3*pred]` for **every** t. Arm P
must pass all 24 P bands and final `relL2 < 0.05`. Arm B must pass
**all 24** normal-branch bands or **all 24** FTZ-branch bands, not
a mixture, and reports `b_branch=1` for normal
(subnormal-preserving), 2 for FTZ, 0 for neither.

The FTZ branch is the corrected 2026-12-28 definition: flush every
subnormal low at load (`w0_l,a2_l,nca_l`, highs preserved) and at
every pair split (`buf,G,G2,Bm,X',W`) flush only a subnormal low
to zero; highs are preserved. Its frozen endpoints are
`t1=3.091315e-4` and `t24=1.793771e-3`; normal-vs-FTZ separation
is 187.7×. The initial draft numbers are superseded.

PASS = contract PASS + all P bands + one complete B branch + P
ceiling. The only success label is
**`B3_R2_TRAINSTEP_WITHIN_PREREG_BAND`**; numeric failure is
`B3_R2_TRAINSTEP_OUT_OF_BAND`; contract failure is
`B3_R2_TRAINSTEP_CONTRACT_FAILED` (fail closed, no numeric
interpretation, retry0). Unproven pre-run state:
`B3_R2_TRAINSTEP_UNPROVEN`.

## Metadata contract (1024 words)

Words 0..8 are the shared probe header (magic, arch, VTCM bytes,
unused, unused, unused, unused, hmx_executed=1, trials=1).
Indices 9..40 are:

| index | field |
| ---: | --- |
| 9 / 12 | build id / build id echo (both `HMX_PROBE_BUILD_ID`) |
| 10 | selector `pack(mode=52,q=6)` |
| 11 | schema `0x0C2A5014` |
| 13..22 | sentinel hits, failure, first_bad, address_gate, cleanup, vtcm/l2 guard, untouched, two guard echoes |
| 23..26 | operand log 0,1,2 + length3 |
| 27..31 | bias loads, RS pair, bias sets, bias0/bias1 addresses |
| 32..35 | restore FNV pre/post/weight + match |
| 36 / 37 | total sync / init sync |
| 38 / 39 / 40 | iters / completed_iters / gate points = 24 |

The exact operand-log values and guard words are checked in
`hmx_ts1_contract.h` (same values as ns-1: 0x46543001,0x46543002,
0x46543003, length3; address gate0x1f; guards3; untouched1;
restore match1; bias loads2; RS pair0x10010001; bias sets0x00000100;
echo0x5a5a5a5a).

Count blocks (same 13 fields in order: MMA, CVT, STORE, SYNC, MX,
RECON_LOOPS, RECON_VECTORS, PRO_TILES, PRO_VECTORS, MID_TILES,
MID_VECTORS, MMA_PLAIN, MMA_B3):

- 64..76 arm P cumulative 24-step counts.
- 80..92 arm B cumulative 24-step counts.
- 96..479: P per-step blocks, 16 words each (13 fields + 3 zeros).
- 480..863: B per-step blocks, 16 words each (13 fields + 3 zeros).
- 864..1023 unused/zero.

Per-step expected values:

| field | P | B |
| --- | ---: | ---: |
| MMA | 35 | 127 |
| CVT | 44 | 88 |
| STORE | 44 | 88 |
| SYNC | 114 | 342 |
| MX | 22 | 22 |
| RECON_LOOPS | 22 | 44 |
| RECON_VECTORS | 352 | 704 |
| PRO_TILES | 0 | 175 |
| PRO_VECTORS | 0 | 2800 |
| MID_TILES | 0 | 105 |
| MID_VECTORS | 0 | 1680 |
| MMA_PLAIN | 35 | 22 |
| MMA_B3 | 0 | 105 |

Cumulative P: 840,1056,1056,2736,528,528,8448,0,0,0,0,840,0.
Cumulative B: 3048,2112,2112,8208,528,1056,16896,4200,67200,
2520,40320,528,2520. Total sync=10944+2=10946.

All 24×2 step blocks are checked against these constants. A block
for step t is at base + (t-1)*16. Counts must also be consistent
with sum-of-deltas and the cumulative block; any mismatch fails
the contract. The per-step residual V is not inferred from a
self-reported summary.

Failure classification follows the common fail-closed gate: any
non-zero RPC/close status, missing capture, out-of-range result,
metadata shape/schema/build mismatch, nonzero sentinel hits, guard
damage, untouched violation, nonzero failure/first_bad, address
gate other than0x1f, operand-log/bias/restore mismatch, sync/iters
mismatch, counter mismatch, or selector/q mismatch is
`B3_R2_TRAINSTEP_CONTRACT_FAILED`. No numeric band interpretation
is made in that case. Retry count is zero.

## Phase E requirements

Vibe independently obtains results + metadata from the run, checks
this contract and the fixture/oracle headers at the run commit,
recomputes relL2 for all 24 steps and both arms, verifies the
complete branch, P ceiling, observed branch and counts, then records
the terminal. Report format: contract verdict, per-step relL2 for P
and B, band results, observed branch, P final, count/sentinel/guard
verdict, identity/digest verdict, and final terminal label.
