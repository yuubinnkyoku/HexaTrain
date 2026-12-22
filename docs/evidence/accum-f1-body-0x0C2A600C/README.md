# accum-f1-body-0x0C2A600C — Phase F retained-second-convert confirmation (Phase A)

Status (2026-12-22): **Phase E PASS; accum-f1 closed. Phase D terminal
`B3_R2_ACC_CELL_OUT_OF_SET` (6/131,072 B3 cells). Root cause CONFIRMED:
retained second convert restores cumulative behavior (near_cum99.995%
vs old near_step0.026%; G3 all pass). No retry.** See
[READINGS.md](READINGS.md) and [POSTVALIDATION.md](POSTVALIDATION.md).
Binding prereg:
[docs/hmx-v81-accum-f1-device-prereg.md](../../hmx-v81-accum-f1-device-prereg.md);
contract:
[docs/hmx-v81-accum-f1-device-evidence-contract.md](../../hmx-v81-accum-f1-device-evidence-contract.md).

**Mode50 / q6 / schema `0x0C2A500F` / stamp `0x0C2A600C`**, branch
`codex/hmx-accum-f1-20261222` from proposal `05bd37b`. Same 8 seeds ×
K16, same 32×32 S0-shaped tile, same layout (786,432 raw ints /262,144
logical slots /896 metadata words), same thresholds as accum-1.

## Sole change: second convert retains ACC

The reused realshape readout helper used `cvt.hf=acc(0x0001)` (retain)
then `cvt.hf=acc(0x1000)` (bias set1, Rs[0]=0, **clear+swap**). That
cleared the accumulator after every prefix readout and exactly matches
the accum-1 terminal. In accum-f1 the second selector is **0x1001**
(bias set1, Rs[0]=1 retain); the first remains 0x0001. `mxclracc` is
still issued once per variant at chain start. No other algorithm change.

- `hmx_accum_contract.h`: schema0x0C2A500F; `HMX_ACCUM_RS_CVT1=0x0001`,
  `HMX_ACCUM_RS_CVT2=0x1001`; **`HMX_ACCUM_EXPECT_RS_PAIR=0x10010001`**;
  metadata[28] thus the actual convert pair.
- `hmx_mode50_accum.h` overrides `HMX_RS_RS_CVT2` to 0x1001 before
  including the shared helper; `probe_dsp.c` was fixed to not include
  the shared helper earlier (which had pinned 0x1000).
- All five accum-1 policy artifacts copied byte-identically (not
  regenerated): boundary `83e04a0d…`, allowed `d1dc5b0b…`, oracle
  `43bf3169…`, cases `4c56c6a6…`, expected `4583ac59…`.
- Counts/sync unchanged: plain sync48, B3 sync130, total1426, init2,
  mx1; per-step FNV512.

## Binaries

| item | value |
| --- | --- |
| skel.bin | **1,137,784 B**, sha256 `fa5bd1a52e0e559a2830c1762e03ad6790a3a8eb321029654d00e31c4967f5c3` |
| host exe | **4,166,336 B**, sha256 `de7f3d7d52c49fdf564c03800ac85b951eb018823c966fa69fb23243d0c09a96` |
| stub | unchanged `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1` |

## Validation

- `hmx_accum_cpu_test.py`: **12 PASS** (same accum-1 baseline gate stats).
- `probe_accum_host_selftest.c`: **26 PASS** (includes
  `EXPECT_RS_PAIR==0x10010001`, `RS_CVT2==0x1001`, and old tests).
- `audit_hmx_accum_counters.py`: **23 PASS**; it now also requires the
  RS_PAIR and CVT2 override strings.
- `audit_hmx_accum_disasm.py`: **11 PASS**; actual disasm has
  `r6=#0x1; cvt.hf=acc(r6); r7=#0x1001; cvt.hf=acc(r7)` and no old
  0x1000 in the helper; new rs pair present/old absent.
- preflight PASS at exact `6 50`, bad 49/48/47 exit90 before gate.
- `verify.ps1 -Profile Fast`: PASS.

The root-cause confirmation criterion is in prereg §2 (dominant
cumulative `near_cum` for n≥2 vs old single-step `near_step`), separate
from the terminal label. **Phase D confirmed it:** near_cum99.995%
(min 99.90% per seed×prefix n≥2), near_step0.026%. G3 all pass; six G2
out-of-set cells remain, so terminal is `B3_R2_ACC_CELL_OUT_OF_SET`.
See [READINGS.md](READINGS.md).

**Phase B pre-validation: PASS** — see [PREVALIDATION.md](PREVALIDATION.md)
(GitHub-only review; no device contact). Two non-blocking wording fixes
were made in the same record commit: stub hash is unchanged (not "new"),
and runner line2 comment now says accum-f1.
