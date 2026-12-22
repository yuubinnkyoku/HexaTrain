# ACCUM-F1 — Phase E independent post-validation record

Date: 2026-12-22. Validated branch `codex/hmx-accum-f1-20261222`, commits
`94e1d87` (Phase D) + `4beca5e` (slot chunks). **Result: Phase E PASS —
all items agree. Terminal `B3_R2_ACC_CELL_OUT_OF_SET` unchanged.
accum-f1 is closed. No device contact.**

## Independent full-data verification

| target | result |
| --- | --- |
| chunk concat | 5 chunk sha256 match manifest; concat `3e41ae76…` = body-slots.csv (3,670,006 B) exactly |
| `accum_sha` 768 blocks | all 768/768 seed×variant×prefix×half sha256 match independently |
| baseline | sign-split law, allowed byte-exact (0/262,144 mismatch) |
| G2 | out-of-set6, first (seed3,prefix8,cell114, obs0xa802, lo0xa806, hi0xa808) match |
| G3 | 128 stats lines match 12-digit strings; pooled16 match; delta0.000079584575; worst0.022403423 (seed4,prefix14); G3a/b/c all pass |
| near_cum | **131,066/131,072=99.9954%**; min per seed×prefix n≥2 **1023/1024** (all120 ≥90%) |
| near_step | **32/122,880=0.026%** (old single-step band nearly gone) |
| boundary dev | b3_dev66, plain_dev35,068; all16 per-prefix rows match |
| classification | contract ok → out_of_set>0 → **`B3_R2_ACC_CELL_OUT_OF_SET`** independently reproduced |

## Conclusion

**Root cause confirmed:** the second convert in
`hmx_rs_convert_and_read()` used `0x1000` (Rs[0]=0 clear+swap), clearing
ACC after every readout. Changing it to `0x1001` (retain) restored
cumulative prefix n≥2: the accum-1 near_step99.94% pattern is reversed
to near_cum99.995% dominance, while G3 remains fully within the
rounding-dominated band. Only six boundary-adjacent cells remain outside
G2's ±1 band (3 boundary mask, max base+6), so the first-match terminal
is unchanged. **Phase E PASS closes accum-f1.**

Transfer chunks (`body-slots.chunk-a..e` + manifest, commit `4beca5e`)
are **retained** as an auditable transfer record; they are duplicates of
`body-slots.csv` and are not needed for normal reading.

The observed `accum_sha`/meta/G2/G3 numbers in READINGS.md remain
correct; no rerun or device contact occurred.
