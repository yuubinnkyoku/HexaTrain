# accum-freq1-body-0x0C2A600D — read-frequency control (Phase A)

Status (2026-12-23 JST): **Phase E PASS; accum-freq1 closed. Phase D — terminal
`B3_R2_ACC_CELL_OUT_OF_SET` (same6 cells). Discriminator diff0 across all
786,432 ints vs accum-f1 → repeated readout does not alter ACC; six
outliers intrinsic. G3 all pass. No retry.** See [READINGS.md](READINGS.md).
and [POSTVALIDATION.md](POSTVALIDATION.md).
Binding prereg:
[docs/hmx-v81-accum-freq1-device-prereg.md](../../hmx-v81-accum-freq1-device-prereg.md);
contract:
[docs/hmx-v81-accum-freq1-device-evidence-contract.md](../../hmx-v81-accum-freq1-device-evidence-contract.md).

Branch `codex/hmx-accum-freq1-20261222` from proposal `17ce7fa`;
Mode50/q6, schema **`0x0C2A5010`**, stamp **`0x0C2A600D`**. Same
8 seeds ×16 prefixes, same 32×32 S0-shaped tile, same 5 policy files
(byte-identical to accum-1/f1), same gates/labels, same retained
second convert 0x1001 and RS_PAIR0x10010001.

## Sole change: read frequency

For every `(seed,variant,prefix n=1..16)`: fresh `mxclracc`, then n
steps with **no intermediate convert/store/readback**, and exactly one
retained readout at step n. accum-f1 prefix n had n steps plus n−1
readouts on one chain. This isolates repeated-readout side effect vs
intrinsic accumulation cause of the six boundary outliers.

Counts per seed/variant: plain mma136,cvt32,store32,sync168,mx16,
recon16/256,mma_plain136; B3 mma408,cvt32,store32,sync850,mx16,
recon16/256,prologue680/10880,mid408/6528,mma_b3 408. Per seed1018,
init2, **total_sync8146** (was1426). FNV512 and all other metadata unchanged.

## Binaries

| item | value |
| --- | --- |
| skel.bin | **1,137,784 B**, `e18c9bee1ad39d2937bc5d299b7c08c853c31197579a151daf01bbe18cdef4fa` |
| host exe | **4,166,368 B**, `fa98d5acf96d5d1a90873329b6262d90c5cbd87cd6f7fc7e5d8e8fb2d23b5240` |
| stub | unchanged `04539410…` |

Policy data: same sha as accum-f1 (boundary `83e04a0d…`, allowed
`d1dc5b0b…`, oracle `43bf3169…`, cases `4c56c6a6…`, expected
`4583ac59…`).

## Validation

- `hmx_accum_cpu_test.py` **12 PASS** (baseline unchanged)
- host selftest **26 PASS** (sync/mx table updated, RS_PAIR retained)
- counter audit **27 PASS** (fresh-chain equation: sum1..16=136,
  readout16, plain sync168, B3 sync850, total8146, mx16)
- disasm audit **11 PASS** (main syncht11, mxclracc2, no intermediate
  convert, second convert0x1001, RS_PAIR0x10010001; 5 `0x5a5a5a5a`
  sites due branch structuring)
- preflight PASS, bad47/48/49 exit90
- `verify.ps1 -Profile Fast` PASS

Discriminator (prereg §2): compare all 786,432 result ints vs accum-f1.
diff0 → repeated readout has no effect (six intrinsic); any diff →
readout side effect. Terminal remains decided by the same gates.
No run output exists yet.

**Phase B pre-validation: PASS** — see [PREVALIDATION.md](PREVALIDATION.md)
(no blocker; no device contact).

**Phase D result:** all 786,432 result ints exactly equal accum-f1
(body-slots sha `3e41ae76…` identical). H_intrinsic selected; terminal
unchanged `B3_R2_ACC_CELL_OUT_OF_SET`. See [READINGS.md](READINGS.md).
