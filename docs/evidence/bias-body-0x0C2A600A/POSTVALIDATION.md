# Bias-1 — Phase E independent post-validation record

Date: 2026-12-22. Validated branch `codex/hmx-bias-1-20261222`, commit
`e4b362d` (Phase D success record). **Result: Phase E PASS — all items
agree, no mismatch. The terminal is confirmed:**
**`B3_R2_BIAS_WITHIN_PREREG_BAND`. Bias-1 (stage②) is closed.**
No device contact was made by this validation.

## 1. Evidence and extraction

READINGS.md, worklog §115, research-priorities, identity (build_id
0x0c2a600a MATCH) and gate records agree. All 9 file sha256 values match.
`body-slots.csv` ≡ stdout `bias_slots=` and `body-meta.csv` ≡
`bias_meta=`; metadata all 688 words were independently verified against
contract: schema, guard echo, total_sync890, 8 seed echoes, per-sub sync
{11,78,11,11}, and all FNV values.

## 2. Slot reconstruction

Four base64 chunks reconstruct `body-slots.csv` at 1,605,626 bytes;
sha256 `6ed80a0c…` matches; 344,064 slots and per-seed 43,008 confirmed.

## 3. G2 three-way comparison — all agree

| census | −1 ULP | exact | +1 ULP | out-of-set |
| --- | ---: | ---: | ---: | ---: |
| B3 recon | 3 | 57,341 | 0 | **0** |
| plain recon | 3 | 57,339 | 2 | **0** |

Structure checks pass: oracle plain==B3 duplicated with 0 mismatches;
all 114,688 allowed records have high−low=2; every r0 is nonzero normal.

## 4. G3 independent recalculation — all agree

32/32 |mean| < 0.05, fail_count0. Worst −0.012537158 at (seed1,S2);
range −0.012537158 … +0.009969202. Pooled B3 means:
S0 −0.000428277, S1 −0.000989793, S2 −0.002480886,
S3 −0.002304561 ULP. Per (seed,sub) mean|e| range
0.238918–0.254820 (DSH rounded 0.239–0.255). All match.

## 5. Boundary-band census (bonus) — all agree

The serialized boundary-band is a mask of 114,688 cells ×1 byte
(combined plain+B3), not per-variant policy lengths. Total 57,222; per
sub 8137/32859/8099/8127; per seed
7077/7106/7211/7117/7201/7169/7128/7213 — all registered values.

## Non-blocking technical notes

- The PC-emulated shell `tail -c +N` behaves as "last N bytes", not a
  start offset; this fully explains the temporary chunk-offset search.
  `head -c` and awk substr are normal (awk print adds newline).
- Pooled means are **B3 recon based**. Do not use plain for these
  constants (plain gives e.g. S2 −1.36 ULP). Stage③ must use the B3
  definition.

## Closure

Stage② (systematic bias) is complete: B3 systematic bias is within the
pre-registered band, machine-verified (|mean|<0.05; worst0.0125 ULP).
Stage③ (error-accumulation analytic model) can next use the confirmed
per-sub pooled means and mean|e| range as input constants.
