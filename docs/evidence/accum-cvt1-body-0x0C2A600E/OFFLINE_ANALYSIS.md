# ACCUM-CVT1 Phase E addendum — offline mechanism resolution

Date: 2026-12-24 JST. No new device run. Based on Knowledge §115
(Vibe offline analysis) and DSH's independent full census re-check.

**The six outliers are the expected near-zero visibility of the
registered B3 three-term approximation gap, not a hardware defect.**
The registered terminal remains `B3_R2_ACC_CELL_OUT_OF_SET`; this
addendum explains its origin.

## Mechanism: Model D (B3's registered three-term dot)

Device source (`host_tests/hmx_acc_residual_rpc/hmx_mode50_accum.h`):

- plain control arm: one MMA, `ahi·whi`;
- B3 arm: three MMAs, `ahi·whi + ahi·wlo + alo·whi` (LOG_LEN=3),
  therefore omitting the `alo·wlo` term plus split residual.
- the oracle is the exact double dot of the original operands.

Model D computes those three terms in exact double and then rounds
`64*sum` to fp16. DSH independently re-ran Model D over all 131,072 B3
slots with NumPy: **exactly the same six slots are out of band and all
other 131,066 are in band**.

| cell | baseline | Model D rounded | observed | relation |
| --- | ---: | ---: | ---: | --- |
| seed3,prefix8,cell114 | 0xa807 | 0xa802 | 0xa802 | exact |
| seed4,prefix9,cell322 | 0xa355 | 0xa35c | 0xa35b | same sign, +1 ULP |
| seed5,prefix8,cell424 | 0x2a06 | 0x2a08 | 0x2a08 | exact |
| seed6,prefix3,cell841 | 0x257b | 0x257e | 0x257d | same sign, +1 ULP |
| seed7,prefix13,cell76 | 0xabd6 | 0xabd9 | 0xabd8 | same sign, +1 ULP |
| seed7,prefix16,cell443 | 0xb4c6 | 0xb4c8 | 0xb4c8 | exact |

The three ±1-ULP gaps between Model D and observation are ≤~3.2e-7
absolute (relative to chain peak ~24, ~2^-26.5), consistent with the
HMX ACC internal extended rounding, not a hardware defect.

## Why only six: near-zero ACC

All six trigger prefixes pass near zero (`|64a|` =0.014–0.30); five
are the five smallest in all 131,072 slots (the sixth 0.298). Because
fp16 ULP shrinks with value, the ~1e-6-scale approximation gap is
visible as 2–6 ULP only there; elsewhere it remains inside the
registered ±1 band. The signed gaps agree with the observed deltas.

## Consequences

- The earlier pre-registered limit ("cannot exclude a scale-proportional
  conversion error") is resolved offline: a multiplicative conversion
  error would produce a broad value-dependent deviation, not a
  concentrated six-slot set with the Model D sign pattern. Model D is
  the positive explanation. **H_convert is ruled out as the primary
  cause.**
- A third scale or ACC-direct probe is **not required** for this
  question.
- Future fixtures should precompute the near-zero approximation gap and
  incorporate it in the band or exclude such slots as registered.
- The primary terminal is unchanged; field/artifacts remain as
  registered.
