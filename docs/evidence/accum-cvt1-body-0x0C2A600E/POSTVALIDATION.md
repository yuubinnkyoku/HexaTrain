# ACCUM-CVT1 — Phase E independent post-validation record

Date: 2026-12-24 JST. Validated branch
`codex/hmx-accum-cvt1-20261223`, commit `f3fb4e4`. **Result: Phase E
PASS — accum-cvt1 is closed. Terminal
`B3_R2_ACC_CELL_OUT_OF_SET` unchanged. No further device contact.**

## Verified

| target | result |
| --- | --- |
| free reproduction | scale64 arm `accum_sha` **768/768** equals accum-f1; scale64 diagnostics identical (only registered build_id/schema/counters differences) |
| metadata 896 words | differences only word3 (run-varying), word9/11/12 build/schema, word27 2→4, word29 0x03020100, word36 8658, words41–43 0x30012001/4096/6144, and 96 counter words. All others include word28 unchanged. |
| scale32 arm | cvt32_g2 out6, first (3,8,114) obs0xa402 band0xa406–0xa408 (−5 ULP); cvt32_g3 equals scale64 (delta0.000079584575, worst seed4 prefix14); boundary 65761/66/35068 same. |
| six-cell table | `obs32 == obs64 − 0x0400` for all six exactly; ULP deltas −5,+6,+2,+2,+2,+2 identical. |
| evidence hash | 6 points verified after CR restoration; session(+1,940CR), identity(+16CR), gate-audit(+8CR), gate_status/run_utc/body-meta direct LF match. |
| gate/budget | two earlier gate aborts consumed **0 sessions**; this run 1 session/1 identity/1 body/retry0; snapshot coherent. |
| repo | PREVALIDATION, worklog §130–132, README, GATE_BLOCKED all accurate. |

## Findings

### 1. Registration erratum — schedule prose contradicted the binding counts

`prereg §2` (and the similarly-worded sentence in the evidence
contract) said "keep accum-f1's read schedule: one chain per
seed/variant, mxclracc once, not fresh chains". The actual implementation
and run use **accum-freq1's fresh-chain schedule**: each seed/variant has
n=1..16 fresh chains, mx=16, mma136/408, and the rest of the §5
counts/audits. The binding counts contract, counter audit and device
counters are all fresh-chain and match. This is a documentation erratum,
not a data/contract failure. Scientific impact is zero: freq1 already
proved read-schedule diff0, and this run's scale64 arm independently
reproduces accum-f1 768/768 `accum_sha` blocks. Both Vibe Phase B and
DSH missed the prose mismatch; the phase D registered counts remain
authoritative. Erratum notes are added to the prereg and evidence
contract without rewriting their original wording.

### 2. PC-resumed verification closes the two pending raw hashes

After the PC recovered, DSH computed them directly (pure Python, not
awk):

- `body-stdout.txt` **0eb64e80…e72972** matches READINGS.
- `body-slots.csv` **b80615ed…6be6cf** matches READINGS.
- Raw scale32 census: out-of-set cells are the **same six**, and
  **131,072/131,072** B3 recon32 values satisfy
  `recon32 = recon64 − 0x0400`. This is consistent with the
  `accum_sha` session comparison.

## Scientific conclusion

The six outliers are scale-invariant: halving the conversion scale
leaves the same cells with the same signed ULP deltas
(`obs32=obs64−0x0400`). This strongly supports an ACC value error, but
as pre-registered, **a conversion error proportional to scale cannot
be excluded**. The next discriminator is a third scale or a direct
ACC probe. Primary terminal stays `B3_R2_ACC_CELL_OUT_OF_SET`.

## Addendum — offline mechanism resolution (same date)

[OFFLINE_ANALYSIS.md](OFFLINE_ANALYSIS.md): Vibe's offline Model D and
DSH's independent full census show the six outliers are the expected
near-zero visibility of the registered B3 three-term approximation
gap. Model D reproduces the six positions and pattern (three exact,
three same-sign +1 ULP; all other 131,066 in band). This supersedes the
pre-registered "scale-proportional conversion error cannot be excluded"
limit; no further scale/ACC probe is needed. The terminal label remains
`B3_R2_ACC_CELL_OUT_OF_SET`.
