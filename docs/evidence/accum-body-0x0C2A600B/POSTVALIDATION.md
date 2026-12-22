# ACCUM-1 — Phase E independent post-validation record

Date: 2026-12-22. Validated branch `codex/hmx-accum-1-20261222`, commit
`fdcce94` (Phase D terminal record). **Result: Phase E PASS — all 63
checks, 0 FAIL.** Terminal **`B3_R2_ACC_CELL_OUT_OF_SET`** is confirmed
unchanged. No device contact / push; `PROVEN` unused.

## Independent verification results

| target | result |
| --- | --- |
| raw data / frozen 3 (oracle, allowed, boundary) | sha256 match; plain==B3 duplicates; all 786,432 values in [0,65535] |
| baseline independent recompute vs allowed | **byte-exact at all 262,144 slots, 0 mismatch** |
| metadata 896 words | all spot checks PASS (build/schema double, guards, sentinel, operand log, restore, total_sync1426, seed echo, 8×32 counters, tail zero) |
| per-step FNV | **512/512 match expected.h** |
| G2 census | 122,848; first (seed0,prefix2,cell0, obs0x47c7, band0xe30f..0xe311); per-prefix table; plain ref (prefix1=1334, others8188–8192) all match |
| G3 | 128 stats lines (max diff 9.1e-13); pooled16; g3a_fail32; g3b_bad1; delta29442.625961; g3c_fail1; worst_abs464493.339280 (seed0,prefix2) all match |
| boundary census | 65,761 / b3_dev61,664 / plain_dev63,847; all per-prefix entries match |
| classification | contract PASS + out_of_set>0 → `B3_R2_ACC_CELL_OUT_OF_SET` independently reproduced |

## Confirmed interpretation notes

- Baseline is the **pos/neg split half-value** convention:
  `p=fp16_rn(64·a)` zeroed if negative, `n=fp16_rn(−64·a)` zeroed if
  positive, `r0=fp16_rn(f16v(p)−f16v(n))`. This interpretation first
  makes the allowed file byte-exact. As a value, `r0 == fp16_rn(64·a)`
  is bit-exact by RN symmetry (confirmed all 262,144 slots). What is
  wrong is deriving p/n from an un-split pair and taking `p−n`, which
  reads as ~2×64·a and fails. The split/zeroing convention is mandatory
  for the p/n path; the direct-rounding shortcut is valid only for r0
  itself.
- The verifier's initial two FNV mismatches were **transcription
  errors** (`0x62EC5F14` and `0x468EBA49`). The PC file is correct:
  **512/512 match**, so the device output is entirely correct.

## Independent check of the DSH observation — PASS

B3 prefix n≥2 recon matches the single-step rounding
`RN16(64·(oracle_n−oracle_{n−1}))` at **122,808/122,880 =99.94%**
(same value independently recomputed).

**New Phase F evidence:** Vibe also checked pos/neg halves. They do NOT
match the cumulative baseline (~84,000/131,072 mismatch) but match the
per-step hypothesis at 99.97% (pos 38/122,880 mismatch, neg 34/122,880).
Thus **all readouts pos/neg/recon reflect only the last step** — the
accumulator reset happens before readout, not specifically at recon.
Prefix1 recon matches `RN16(64·oracle_1)` at 8188/8192 (remaining 4 are
±1-band in-set). The 38/34 residual mismatches are interpreted as HMX
MMA rounding vs ideal RN16. Plain reference's out distribution
(prefix1=1334, rest nearly all fail) indicates the reset is common to
both variants.

## Next

Phase F root-cause design: mxclracc is contract-correct (once at chain
start, mx=1) yet acc resets every step. Candidate locations: convert_and_read
clears acc, HMMA implicit clear, missing VTCM save/restore, etc. The
terminal remains `B3_R2_ACC_CELL_OUT_OF_SET`; this PASS validates the
result, not a successful in-acc accumulator.
