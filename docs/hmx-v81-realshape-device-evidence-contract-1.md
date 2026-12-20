# B3+R2 realshape stage 1 (Mode 50) — device evidence contract

Companion to
[hmx-v81-realshape-device-prereg-1.md](hmx-v81-realshape-device-prereg-1.md).
Phase A, 2026-12-20. No device output is referenced here.

## 1. Mode, shape and result offsets

Mode **50**, q=6, schema **`0x0C2A500B`**, stamp **`0x0C2A6008`**, trials1.
Results exactly **43,008** words (`int` zero-extended u16); metadata exactly
**112** words.

For sub s, variant v (0 plain, 1 B3), cells n: result base =
`HMX_RS_SLOT_BASE[s] + v*3*n`, then pos[n], neg[n], recon[n].

| sub | cells n | slot base | slot bytes per variant |
| --- | ---: | ---: | ---: |
| S0 | 1024 | 0 | 3072 |
| S1 | 4096 | 6144 | 12288 |
| S2 | 1024 | 30720 | 3072 |
| S3 | 1024 | 36864 | 3072 |

Policy-array index for s/v/cell is
`HMX_RS_POLICY_BASE[s] + v*n + cell`, with policy bases **0, 2048,
10240, 12288** (length 14,336).

## 2. Frozen and generated data

The seven rev2 digests are unchanged: input_truth
`49b0c69cb559e575c75d3d804d5ed95a42ad402ac8c07ceaaa3b666a44f236d0`,
oracle `5f61ff948a808595521b4b428aac916b62b6b70e6653fe9dd6686b7f0ada02c0`,
operands `e5193d9980150245f7a0e0a6d9d7361db7be22c999c1a95594053dee1f0d47a3`,
plain_expected `0e58d8f88c8ac00d005a3a93e743fedc90bdc3cb0e163d0a23b18c118e9336bb`,
b3_expected `687509a2c5999541ee15d5da21aecd28e41d37a4417ed22b2f0a13184e030939`,
rev2 boundary `e251d3aa…c55e07`, rev2 allowed `ce89e427…71696e3`.

New policy digests:

| artifact | sha256 |
| --- | --- |
| boundary-band.serialized (14,336 B) | `0c38e90c5dee578ae68ccf888220a0fb01161d66de4ae45e87549b391684d99e` |
| allowed-sets.serialized (172,032 B) | `8016f328341db7519aeeb67d1f63f49d488919b71f1e992182cdccb4a584e3dc` |
| oracle-double.serialized (114,688 B) | `ddac24df86ef39038ae2603e2f383682772f60ca7455a9e6f979595c96a92623` |
| hmx_rs_cases.h | `53171c1e684618a94d4576a8976f4a44f5154ef483ae0ed56cc4bf8e25dac6cb` |
| hmx_rs_expected.h | `5abba352e58d03098967ed11201b31d9dfee12f792bc844e8cec96e49768eef9` |

Boundary counts per sub (plain+B3): S0 423+523=946, S1 2094+1981=4075,
S2 454+458=912, S3 534+499=1033. The S0 slices equal rev2 exactly.
S1 is the xorshift64 seed 0xE3C0117E5EEDF00D 64×64 fixture. S2/S3 are the
transposed deliveries from frozen truth (see prereg §2). The new oracle
file duplicates each sub's oracle for both variants.

## 3. Metadata words 0..111

0..8 generic (magic, arch81, vtcm12288, elapsed, power0, lock0, lock1,
hmx1, trials1). Words 9..36:

| word | required |
| ---: | --- |
| 9,12 | build id `0x0C2A6008` twice |
| 10 | selector `0x0632` (mode50,q6) |
| 11 | schema `0x0C2A500B` |
| 13 | sentinel hits 0 |
| 14,15 | failure 0, first_bad 0 |
| 16 | address gate `0x1F` |
| 17 | cleanup 0 |
| 18,19 | VTCM guard 3, L2 guard 3 |
| 20 | untouched 1 |
| 21,22 | guard echo expected `0x5A5A5A5A` (diagnostic non-gate) |
| 23..26 | operand log `0x46543001,0x46543002,0x46543003`, length3 |
| 27 | bias loads 4 |
| 28 | Rs pair `0x10000001` |
| 29 | bias sets `0x00000100` |
| 30,31 | bias0 addr 10240, bias1 addr10496 |
| 32..34 | restore FNV pre/post/wgt; nonzero and all equal |
| 35 | restore match 1 |
| 36 | total_sync **112** |
| 37..47 | reserved zero |

Words 48..111 are four 16-word sub records: base 48+s*16.
Field offsets: +0 counts_total, +1 counts_plain, +2 counts_b3,
+3 recon_loops, +4 recon_vectors, +5 midkernel_tiles, +6 midkernel_vectors,
+7 prologue_tiles, +8 prologue_vectors, +9 sync, +10 FNV_ahi, +11 FNV_alo,
+12 FNV_whi, +13 FNV_wlo, +14 FNV_plain_act, +15 FNV_plain_wgt.

Expected:

| sub | total | plain | b3 | recon | mid | pro | sync |
| --- | --- | --- | --- | --- | --- | --- | --- |
| S0 | `04040402` | `02020101` | `02020301` | 2/32 | 3/48 | 5/80 | 14 |
| S1 | `10102008` | `08080804` | `08081804` | 8/128 | 24/384 | 40/640 | 76 |
| S2 | `04040402` | `02020101` | `02020301` | 2/32 | 3/48 | 5/80 | 11 |
| S3 | `04040402` | `02020101` | `02020301` | 2/32 | 3/48 | 5/80 | 11 |

FNV (ahi,alo,whi,wlo):
S0 `C6231266,3B2D22D2,8B88609F,A66AF695`;
S1 `CF29341F,1C4FE1DC,88FA0297,77747430`;
S2 `450F54B6,211ED97E,F525E8CB,9F4DEE05`;
S3 `F525E8CB,9F4DEE05,4D34A24A,B8BD5A22`.
FNV_plain_act=FNV_ahi, FNV_plain_wgt=FNV_whi. S0 copies rev2's
pack-FNV values; S1–S3 are FNV-1a over the full decoded u16 LE array.

## 4. Contract and classifier

`hmx_rs_contract_check` checks exact length/shape/generic, schema, build
double echo, selector/q, bias fields/Rs, guard bits, untouched, sentinel,
address gate, failure/first_bad/cleanup, operand log, restore, total sync,
then each sub record's 16 fields and per-sub sync. It records
`first_bad_sub` for per-sub attribution. Failure classes are the
`B3_R2_REALSHAPE_*` equivalents: `OPERAND_SUPPLY_BLOCKED` for
operand_log/restore_checksum/stream_counts/operand_fnv,
`SYNC_UNPROVEN` for sync_count, else `HOST_CONTRACT_FAILED`.

After contract PASS, `hmx_rs_observe_host` compares all **43,008** result
slots against the allowed set of their policy slot. Per-sub numeric:
`plain_mae = mean |fp16(recon plain)/64 − oracle|`,
`b3_mae` likewise; `ratio = plain_mae/b3_mae`; ratio must be ≥ **1.80**
and worsened=0. Per-sub labels and global highest-severity label are
printed. Any subnonboundary bad with only expected-subnormal recon
(exp=0,frac !=0) → HVX_SUB_FTZ_OBSERVED. The command gate has exactly the
rev2 decision tree with realshape labels; all sub supported →
`B3_R2_REALSHAPE_SUPPORTED`.

`hmx_rs_host.h` reports raw per-sub counts, observation counts, numeric
values and 12 hashes (`rs_sha sub=Sx variant=plain|b3 half=pos|neg|recon`).
It prints `rs_slots=` with all 43,008 values and `rs_meta=` with all112
words.

## 5. Evidence capture

The runner is `scripts/run_realshape_body.sh` (self-gating after
preflight: exact one `... test 6 50"` line and no old 6 49/48/47; FAIL
exits90 and does not acquire the gate). It reads the host at pointer:
`rs_contract=PASS`, then stores `body-stdout.txt`, `body-slots.csv`
(43,008 values), `body-meta.csv` (112 words), `identity.txt`,
`run_utc.txt`, `session.txt`, `gate_status.txt`, `gate_audit_excerpt.txt`,
`device_dir.txt`, `skel.bin`, `skel.sha256`, `host.sha256`, `stub.sha256`.
The saved `rs_label` must be one of the eight registered realshape terminal
classes to exit0; otherwise STOP_STATUS=3. Budget: 1 build/1 session/
1 identity/1 body/0 retry, project `hexatrain-realshape-1`, `--min-mem 1`.
