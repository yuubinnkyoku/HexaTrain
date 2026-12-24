# ACCUM-CVT1 Phase D run — scale32 reproduces the same six outliers

Run 2026-12-24 15:22:08–15:22:32 JST (`run_utc` 06:22:08Z–06:22:32Z),
after Phase B PASS `8b1b8e7` and after the device/ADB outage was
resolved by USB serial `324753221196`. The orphan llada token was
cleared at 15:21:56 JST; gate ACQUIRE 15:22:07 → RELEASE 15:22:33
(pid1736). **One session, one identity, one body; retry0. The earlier
gate-only aborts are recorded in GATE_BLOCKED.md and reached no inner
session.**

**Terminal: `B3_R2_ACC_CELL_OUT_OF_SET` (6/131,072 B3 cells).**
**The scale32 arm shows the exact same six cells with the same signed
ULP deltas** — the scale-invariant result predicted for a
scale-invariant error source.

## Raw summary / contract

```text
accum_contract=PASS first_bad=ok first_bad_seed=-1 first_bad_variant=-1
accum_schema=0x0c2a5011 expected=0x0c2a5011
accum_guards vtcm=0x3 l2=0x3 untouched=1 sentinel_hits=0
accum_guard_echo vtcm=0x5a5a5a5a l2=0x5a5a5a5a
accum_restore match=1 total_sync=8658 init_sync=2
accum_operand_log ... len=3 bias_loads=4 rs_pair=0x10010001 bias_sets=0x03020100
accum_cvt32_meta rs_pair=0x10010001 rs_pair32=0x30012001 bias2_addr=4096 bias3_addr=6144
accum_g2 out_of_set_cells=6 first_seed=3 first_prefix=8 first_cell=114 first_obs=0xa802 low=0xa806 high=0xa808
accum_cvt32_g2 out_of_set_cells=6 first_seed=3 first_prefix=8 first_cell=114 first_obs=0xa402 low=0xa406 high=0xa408
accum_g3 g3a_fail=0 g3b_bad=0 g3c_fail=0 delta=0.000079584575 worst_abs=0.022403423 worst_seed=4 worst_prefix=14
accum_cvt32_g3 g3a_fail=0 g3b_bad=0 g3c_fail=0 delta=0.000079584575 worst_abs=0.022403423 worst_seed=4 worst_prefix=14
accum_label=B3_R2_ACC_CELL_OUT_OF_SET
accum_cvt32_label=B3_R2_ACC_CELL_OUT_OF_SET
```

Counters match contract: plain mma136,cvt64,store64,sync200,mx16,
recon32/512,mma_plain136; B3 mma408,cvt64,store64,sync882,mx16,
recon32/512,prologue680/10880,mid408/6528,mma_b3 408.
metadata word28=0x10010001, word41=0x30012001, word42=4096,
word43=6144, total_sync=8658, init2; identity build_id0x0c2a600e MATCH.
Boundary total 65,761, B3 dev66, plain dev35,068 (same at both scales).

## Discriminator results

1. **Free reproduction check PASS:** the first 786,432 result ints
   (scale64) equal accum-f1's body-slots byte-for-byte (diff 0;
   body-slots64 equals f1's `3e41ae76…` value).
2. **Scale32 equalises the same six:**

| cell | obs64/base64 | obs32/base32 | ULP delta |
| --- | --- | --- | ---: |
| seed3,prefix8,cell114 | 0xa802/0xa807 | 0xa402/0xa407 | −5 |
| seed4,prefix9,cell322 | 0xa35b/0xa355 | 0x9f5b/0x9f55 | +6 |
| seed5,prefix8,cell424 | 0x2a08/0x2a06 | 0x2608/0x2606 | +2 |
| seed6,prefix3,cell841 | 0x257d/0x257b | 0x217d/0x217b | +2 |
| seed7,prefix13,cell76 | 0xabd8/0xabd6 | 0xa7d8/0xa7d6 | +2 |
| seed7,prefix16,cell443 | 0xb4c8/0xb4c6 | 0xb0c8/0xb0c6 | +2 |

The six cell coordinates and signed ULP deltas are identical at
scale32; only the exponent shifts by one. No other B3 cell is outside
the ±1 band at either scale. G3 diagnostics are identical at both
scales (all pass); mean/meanabs/pooled and boundary census are also
identical.

**Interpretation (pre-registered limit):** the residual error is
scale-invariant. This supports a scale-invariant accumulator value
error; it does **not** distinguish a wrong accumulator from a
conversion error that is proportional to scale. A third scale or an
ACC-direct probe is needed to separate those. The primary terminal is
decided on the scale64 arm only and remains
`B3_R2_ACC_CELL_OUT_OF_SET`; no relabelling.

## Gate / budget / hashes

- gate ACQUIRE 15:22:07 → RELEASE 15:22:33 JST (pid1736);
  snapshot 15:22:29: HELD project=hexatrain-accum-cvt1,
  token held, MemAvailable=4 GB (5005640 kB).
- run 06:22:08–06:22:32Z, stop0, runner0. **1 session /1 identity /
  1 body /0 retry consumed.** The previous gate-only aborts executed
  0 sessions.
- session endpoint is the USB serial, no network endpoint in this log.

```
0eb64e8017bc7fda44f70fc3cb1d41b648237fe69758e4901a926cb0e7e72972  body-stdout.txt 7557093
b80615edc7b6f54208aa4fdb1fdd3b843ab2a461ec84a0e81d9fe05dd06be6cf  body-slots.csv 7340007
4dc251789a1633fecb749c0620073b86a77bc1954468a8f74620239b3d11a6c9  body-meta.csv 7099
2f0b4cc5f41a38c3cbcdd5d314e7746f4f0bf3bdbb205fe240214b42680596d3  session.txt 243439
b33bfccbe3e3b3ce0f6cc0e52a28b6e3da4a426e334b0cfe8df57e010f3e8482  gate_status.txt 240
4a0da54a6214324722983c6f9fe95a71e8017c45d3eaafc72ef34fd50b3c84d3  identity.txt 773
48239a2aefc70c41fd8da13ce3936c3ebd84a53463af46ed557e1890d4b68c80  run_utc.txt 91
01bae52b9971fc7d17f23afe3ea0aaea6e39a89e893ff198c9a84a26f6b392d9  gate-audit-excerpt.txt 669
```

Phase E independent post-validation: **PASS** — see
[POSTVALIDATION.md](POSTVALIDATION.md). accum-cvt1 is closed.
After PC recovery the two remaining large-file hashes were independently
verified; all 131,072 B3 recon32 values equal recon64−0x0400, including
the same six outliers.
