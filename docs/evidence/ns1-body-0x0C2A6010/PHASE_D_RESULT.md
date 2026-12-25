# ns-1 rev2 — Phase D body run result

Date: 2026-12-26 JST. One authorized run; **no retry**.
Run start `2026-12-25T17:14:24Z`, end `2026-12-25T17:15:49Z`.
Runner exit `STOP_STATUS=0` / `NS1_BODY_SESSION_COMPLETE STOP_STATUS=0`.
Device serial `324753221196`; endpoint selected via `NPU_ADB_SERIAL`
`<redacted-endpoint>` (two online endpoints existed).
The raw ADB endpoint string was redacted to `<redacted-endpoint>` in
this committed copy per the repository secret-path policy; the run
result was not altered. Raw output digests are in `body-digests.csv`.

## Host terminal label (software classifier)

**`B3_R2_NS_PRECISION_WITHIN_PREREG_BAND`**

- contract **PASS** (first_bad=ok), schema `0x0C2A5013`,
  selector mode51 q6 iters5.
- guards vtcm=0x3 l2=0x3 untouched=1 sentinel_hits=0; echo
  0x5a5a5a5a both; address_gate=0x1f; failure=0; results_ok=1.
- build_id match `0x0C2A6010`; restore FNV match `0xd237a362`;
  total_sync402 init_sync2.
- counts: mma140, cvt120, store120, sync400, mx40, recon60/960,
  prologue150/2400, stream90/1440, mma_plain50, mma_b3 90.
- band summary: all_p_band_ok=1, b_norm_all=1, b_ftz_all=0,
  **b_branch=1 (subnormal-preserving normal branch)**,
  hard_lim=1, p_ns5=0.00249000521214 < 0.026 ceiling.

## Observed relL2 (host report; Vibe Phase E is authoritative)

| k | arm P relL2 | arm B relL2 |
| --- | ---: | ---: |
| 1 | 0.000206358034511 | 2.56676106901e-07 |
| 2 | 0.000358047062744 | 3.57692304611e-07 |
| 3 | 0.00117583385203 | 9.14023911319e-07 |
| 4 | 0.00177772571877 | 1.19380603703e-06 |
| 5 | 0.00249000521214 | 1.701559248e-06 |

All five P and all five B normal-branch rows were `ok=1`. The B FTZ
branch was not selected (`ok_ftz=0` rows, `b_ftz_all=0`).

## Files from the run

`session.txt` is the complete runner log including gate lock/nonce and
identity/digest sections. `body-stdout.txt` is the raw host stdout.
`body-slots.csv` has 15,360 result ints; `body-meta.csv` has 128 words;
slot/meta shape was checked. `identity.txt`, `gate_status.txt`,
`device_dir.txt`, `run_utc.txt` are copied by the runner.

This record is a Phase D result only. **Vibe Phase E** (three-way
readout comparison, independent relL2 recomputation, band judging and
observed-branch report) is pending.
