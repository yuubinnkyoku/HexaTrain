# ns-1 rev2 — Phase E independent post-validation: PASS (closed)

Date: 2026-12-26 JST. Vibe independently re-derived Phase E from GitHub
commit `7b31ce2` and recorded the result in HexaTrain Knowledge §120.
**Result: Phase E PASS — `B3_R2_NS_PRECISION_WITHIN_PREREG_BAND`;
ns-1 is closed (A → B → D → E). No further device contact.**

The independent computation was completed inside a TypeScript sandbox
from GitHub-pulled files with SHA-256 verification against
`body-digests.csv`; f16 conversion used a self-tested implementation
and no hand transcription. (One Vibe f16 self-test expectation was
corrected — 3×2⁻²⁵ = 1.5 quantum, RN-even → `0x0002` — before the
final run; this was a test-vector typo, not a result change.)

## Independent relL2 (matches DSH report)

| k | arm P relL2 | arm B relL2 |
| --- | ---: | ---: |
| 1 | 2.0635803451e-4 | 2.5667610690e-7 |
| 2 | 3.5804706274e-4 | 3.5769230462e-7 |
| 3 | 1.1758338520e-3 | 9.1402391126e-7 |
| 4 | 1.7777257188e-3 | 1.1938060370e-6 |
| 5 | 2.4900052121e-3 | 1.7015592479e-6 |

- **P**: all five k inside `[pred_p/3, 3·pred_p]`; relP5 =
  2.490e-3 < 0.026 hard ceiling.
- **B**: all five k inside the normal (subnormal-preserving) branch,
  model ratio 1.05–1.47×; FTZ branch does not hold. **Observed branch
  = 1.** Observed lo census:
  `[5/1010, 3/938, 3/955, 3/949, 4/969]`, measuring subnormal
  preservation.
- TS path checks: TS model reproduces frozen pred_p/pred_b within
  1e-9; TS oracle matches the frozen Phase B spot samples.

## Evidence-integrity and redaction accounting

- Raw digest matches: `body-slots.csv`, `body-meta.csv`,
  `gate_status.txt`, `run_utc.txt`.
- Declared endpoint-redacted copies: `body-stdout.txt` −48B,
  `session.txt` −108B, `identity.txt` −16B, `device_dir.txt` −3B.
  Session has two `<redacted-endpoint>` replacements; stdout has one
  removed line. Vibe checked the differences. `body-stdout.txt`'s
  15,360 ints agree with `body-slots.csv`, 0 mismatches (transcription
  also checked).
- Fixture: cases.h at `7b31ce2` reproduced x0_p / x0_b_lo digests.
- Lineage: PASS record `5bcd926` at 17:13:36Z is 48s before the run
  start 17:14:24Z; single run, one `NS1_BODY_SESSION_COMPLETE`,
  STOP_STATUS=0.
- Metadata 128 words: schema 0x0C2A5013, build_id 0x0C2A6010, guards
  3/3, untouched 1, restore FNV 0xD237A362×3 + match, total_sync 402,
  count words 64–76 exact, all remaining words 0 — all PASS.

## Three-way observations (k5; reported for the record)

| comparison | P | B |
| --- | ---: | ---: |
| oracle ↔ model | 2.416e-3 | 1.157e-6 |
| oracle ↔ device | 2.490e-3 | 1.702e-6 |
| model ↔ device | 7.76e-4 | 1.936e-6 |

Device P is bit-identical to the CPU model at k1/k2 (0 differing
cells); divergence concentrates in late iterations (k4/k5, 181/640
cells). B hi differs in 0–13 cells; B lo in ~900 cells, but its
contribution stays at subnormal scale.

## Scientific conclusion

NS5 iteration on B3/R2 (three-term hi/lo pair matmul on HMX) achieves
**relL2 ≈ 1.7e-6**, about 3×10⁴ times better than the QNN graph path's
failure value 5.2e-2. This answers the core §97 question for embedding
B3+R2 in training on device, while remaining worse than HVX FP32's
4.4e-8. ACC internal rounding stays within the registered 3× slack,
as predicted by §118 observation ③.

Terminal label remains `B3_R2_NS_PRECISION_WITHIN_PREREG_BAND`.
ns-1 is closed; the next experiment selection awaits owner direction.
