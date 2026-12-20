# B3+R2 realshape stage 1 (Mode 50) — device pre-registration

Status: **Phase A registration; executable only after Phase B PASS is
recorded in the repository.** Date: 2026-12-20. Owner goal
「B3+R2 の学習への組み込み」 (research-priorities `2918362`), stage ①.
**No device has been touched for this registration.**

Branch `codex/hmx-realshape-1-20261220` from `2918362` (full-tile rev2
terminal `B3_R2_FULL_TILE_SUPPORTED`, commit `a2f5f41`, Phase E `45d866c`).
Mode **50**, q=6, **schema `0x0C2A500B`, stamp `0x0C2A6008`**.
Budget: **1 build / 1 session / 1 identity / 1 body / 0 retry**.

## §0 NPU排他ゲート（全プロジェクト共通・省略不可）

> **§0 NPU排他ゲート（全プロジェクト共通・省略不可）**
> 端末NX741Jへの操作（adb全般・測定・hash確認・push・プロセス確認を含む）は、例外なくゲート経由で行う。
> 1. 測定1回（モデルロードから rpcmem 解放・プロセス掃除まで）を1つのスクリプトにまとめ、`bash /d/npu-gate/gate.sh with --project <プロジェクト名> [--min-mem <GB>] -- <コマンド>` の1回で包むこと。細切れのadbコマンドをロック外で実行しない。
> 2. **【待機ポリシー】ロックが取れない場合は作業を終了せず、待ち続けること。「待機して後で実行します」と報告して回答を終える行為は禁止**（回答を終えた時点で作業は止まったものとみなす）。待機は `gate with` を `--timeout` なしで実行してその場でブロックすることで行い、取得でき次第、実行・判定・報告まで同じタスク内で完結させること。exit 75 (GATE_TIMEOUT) で打ち切ってBLOCKED報告するのは、指示書に `--timeout` 指示があった場合のみ。
> 3. `--min-mem <GB>`: プロジェクト規定の MemAvailable 要件を指定。ゲートはロック保持したままメモリ回復を待つ。
> 4. 測定報告には必ず `gate status` の出力を添付すること。
> 5. exit 74 (GATE_LOST) が出たらそのrunの結果は無効。破棄して報告すること。
> 6. ゲートを介さない端末使用を疑う要素（トークンの孤児・statusの不整合・見知らぬプロセス）を見つけたら、端末に触らずVibeへ報告すること。
> 7. ハーネスの制限時間や他作業の都合で、`gate with` のブロック待機が現実的でない run は、`D:\npu-gate\jobs\` へのジョブ投入に切り替えてよい（runnerがロック待ち・実行・記録を担う）。**ジョブ投入が完了した時点が、初めて回答を終えてよい時点**である。

## 1. Scientific question (fixed by the instruction)

One invocation runs S0→S1→S2→S3, each **plain then B3**. Each sub has a
registered allowed set and a per-sub plain/B3 MAE ratio.

1. **S1**: B3+R2 for a 64×64 output with K=64 (4 tiles × 2 k-steps; acc
   retained across k and cleared per tile). Do all cells stay in the
   run-registered allowed sets, and does plain/B3 error ratio meet the
   pre-registered threshold?
2. **S2/S3**: do the same gates hold for dX with weight-side transposed
   delivery (S2) and dW with both-operand transposed delivery (S3)?
3. **S0**: the unchanged rev2 32×32 positive control, judged again against
   rev2's registered allowed sets (the whole rev2 6,144-slot result block).

## 2. Shapes and fixture generation

The kernel form is the rev2 form `Y[s,o] = Σ_i act[s,i]·wgt[o,i]`.

| sub | shape | tiles | k-step | fixture |
| --- | --- | ---: | ---: | --- |
| S0 | 32×32, K=32 | 1 | 1 | rev2 frozen input exactly (plain=P, B3=B) |
| S1 | 64×64, K=64 | 4 | 2 | deterministic 64×64 fixture (below) |
| S2 | 32×32, K=32 | 1 | 1 | dY=X₀ natural, wgt=W₀ᵀ (index-transposed delivery) |
| S3 | 32×32, K=32 | 1 | 1 | dY=W₀, X=X₀; both deliveries transposed |

S1 fixture: state = `0xE3C0117E5EEDF00D` (same seed design as rev2). For
each of 4,096 cells: `s ^= s<<13; s ^= s>>7; s ^= s<<17` (64-bit), take
`w=4*((state>>11)/2^53)-2`, advance the same xorshift once more and take
`x=4*((state>>11)/2^53)-2`. No anchor overrides. This is the same
xorshift64/range design as rev2, at the new shape.

S2/S3 use the frozen `input_truth_x_then_w_f64le` doubles
`X₀` (first 1024) and `W₀` (last 1024):
- S2: `act=dY=X₀`; `wgt[i,o]=W₀[o,i]` (transpose);
  `ahi=RN16(dY)`, `whi[i,o]=RN16(W₀[o,i])`; lo halves by the rev2
  float-arithmetic split `lo=RN16((float)x-(float)hi)`.
- S3: `act[o,s]=dY[s,o]ᵀ` with `dY=W₀`; `wgt[i,s]=X₀[s,i]ᵀ` with `X=X₀`;
  hi/lo are split from the double truth before the transpose.

Transposition is an indexed operand mapping at array-generation / pack
time; no HVX pre-transpose is run. S0 reuses `hmx_ft_cases.h` and
`hmx_ft_expected.h` byte-for-byte. The rev2 allowed sets and all seven
digests are unchanged. Rev1's observation is not fed back into policy.

## 3. Policy (unchanged from rev1/rev2) and registered digests

For every sub×variant exact-double accumulator `acc_exact`:
`bdist(64|acc_exact|)<=0.25` → boundary; baseline
`p0=clamp(RN16(64acc))`, `n0=clamp(RN16(−64acc))`,
`r0=RN16(p0−n0)`; boundary allowed `out_pos∈{p0,p1=p0+1}`,
`out_neg={n0}`, `out_recon∈{r0,r1=RN16(p1−n0)}`; non-boundary strict
`(p0,n0,r0)`. No candidate overflow.

| sub | plain boundary | B3 boundary | total |
| --- | ---: | ---: | ---: |
| S0 | 423 | 523 | 946 |
| S1 | 2094 | 1981 | 4075 |
| S2 | 454 | 458 | 912 |
| S3 | 534 | 499 | 1033 |

Policy arrays are 14,336 slots (4 subs × 2 variants × cells) in order
`S0 plain, S0 b3, S1 plain, S1 b3, S2 plain, S2 b3, S3 plain, S3 b3`
(cells per sub: 1024, 4096, 1024, 1024). The result array has 43,008 slots
(3 branches × 14,336) in the same sub/variant order.

- boundary-band.serialized (14,336 mask bytes) sha256
  `0c38e90c5dee578ae68ccf888220a0fb01161d66de4ae45e87549b391684d99e`
- allowed-sets.serialized (14,336 × `<6H`) sha256
  `8016f328341db7519aeeb67d1f63f49d488919b71f1e992182cdccb4a584e3dc`
- oracle-double.serialized (14,336 × f64; oracle duplicated per variant)
  sha256 `ddac24df86ef39038ae2603e2f383682772f60ca7455a9e6f979595c96a92623`
- S1 truth, 64×64 ×2 f64, seed 0xE3C0117E5EEDF00D as specified above.
- S0 slices of all three new serialized files are byte-identical to rev2
  (`e251d3aa…`, `ce89e427…`); the inherited seven digests remain
  `49b0c69c…`, `5f61ff94…`, `e5193d99…`, `0e58d8f8…`, `687509a2…`,
  `e251d3aa…`, `ce89e427…`.
- new file digests: `hmx_rs_cases.h`
  `53171c1e…`; `hmx_rs_expected.h` `5abba352…`. Exact 64-char values are in
  `policy-digests.csv` and the evidence contract.

## 4. Result and metadata layout

Result slot order: sub offset + variant × (3 × cells) + branch × cells +
cell, branches pos, neg, recon. Sub slot bases: **0, 6144, 30720,
36864**; per-variant blocks: S0 3072, S1 12288, S2 3072, S3 3072.
`results = 43,008`; `metadata = 112` words.

Metadata: words 0..8 generic; words 9..31 are the common realshape fields
(build id 9 and 12, selector 10, schema 11, sentinel 13, failure 14,
first_bad 15, address_gate 16, cleanup 17, VTCM/L2 guard 18/19, untouched
20, echo 21/22, operand log 23..26, bias loads 27, rs pair 28, bias sets 29,
bias addrs 30/31); 32..35 restore values; 36 total sync; 48..111 four
16-word sub records (base 48 + sub×16). Reserved 37..47 are zero.

Per-sub record (fields +0..+15):
counts_total; counts_plain; counts_b3; recon_loops; recon_vectors;
midkernel_tiles; midkernel_vectors; prologue_tiles; prologue_vectors; sync;
FNV_ahi; FNV_alo; FNV_whi; FNV_wlo; FNV_plain_act; FNV_plain_wgt.
FNV for S1–S3 is FNV-1a over the whole operand array (decoded u16 LE)
and plain_act=ahi, plain_wgt=whi; S0 copies rev2's frozen pack-FNV values.

| sub | counts_total | counts_plain | counts_b3 | recon L/V | mid T/V | pro T/V | sync |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S0 | 0x04040402 | 0x02020101 | 0x02020301 | 2/32 | 3/48 | 5/80 | 14 |
| S1 | 0x10102008 | 0x08080804 | 0x08081804 | 8/128 | 24/384 | 40/640 | 76 |
| S2 | 0x04040402 | 0x02020101 | 0x02020301 | 2/32 | 3/48 | 5/80 | 11 |
| S3 | 0x04040402 | 0x02020101 | 0x02020301 | 2/32 | 3/48 | 5/80 | 11 |

Total sync **112** =14+76+11+11. Bias loads **4** = rev2 S0's two plus two
after the required HVX re-acquisition. FNV table (ahi,alo,whi,wlo):

| sub | ahi | alo | whi | wlo |
| --- | --- | --- | --- | --- |
| S0 | 0xC6231266 | 0x3B2D22D2 | 0x8B88609F | 0xA66AF695 |
| S1 | 0xCF29341F | 0x1C4FE1DC | 0x88FA0297 | 0x77747430 |
| S2 | 0x450F54B6 | 0x211ED97E | 0xF525E8CB | 0x9F4DEE05 |
| S3 | 0xF525E8CB | 0x9F4DEE05 | 0x4D34A24A | 0xB8BD5A22 |

Address layout, guards, untouched/sentinel, operand log, restore checks,
Rs pair `0x10000001`, bias sets `0x100`, bias addresses 10240/10496 are
the rev2 map verbatim. New `hmx_rs_l2_arena` is 6,400 B aligned128 with
the same stage offsets 0/2048/4096 and guards 6144/6272.

## 5. Schedule and generalized counter arithmetic

S0 is literally the unchanged Mode49 handler (plain P then B3 B). For each
32×32 output tile of S1 (4 tiles) and for S2/S3 (1 tile), plain and B3 each
get `mxclracc` at the start; plain has ksteps=cols/32 (2 for S1, 1 otherwise),
B3 does 3 MMAs per k-step with the rev2 streaming/Whi-restore pattern.
Per plain call: `mx=1`, `mma=k`, `cvt=2`, `store=2`, `recon=1/16`,
`sync=2k+1`. Per B3 call: `mx=1`, `mma=3k`, `cvt=2`, `store=2`,
`recon=1/16`, `sync=6k+2`, `mid_tiles=3k`, `pro_tiles=5k` and 16 vectors per
tile.

S1: 4 plain calls +4 B3 calls, k=2; S2/S3: 1 plain+1 B3 call, k=1.
This yields the table above. **The rev2 lesson is directly addressed**:
`scripts/audit_hmx_rs_counters.py` is loop-aware and checks the per-sub
tables (36 checks PASS), including tiles =4×2=8 B3 k-step blocks →
24 midkernel tiles and 24 total MMA B3 etc. Two required negative controls
are recorded: (1) rev1 style extra `++` per B3 k gives mid_tiles 32/4/4
and FAILS; (2) loop-bound off-by-one (S1 tile loop 5) FAILS total sync and
all affected counts. See `audit-negative-counter-rev1plus.txt` and
`audit-negative-counter-loop.txt`.

## 6. Classification (per-sub attribution, global worst class)

The rev2-style contract first. Contract failure uses the corresponding
`B3_R2_REALSHAPE_*` class: `OPERAND_SUPPLY_BLOCKED` for
operand_log/restore_checksum/stream_counts/operand_fnv,
`SYNC_UNPROVEN` for sync_count, otherwise `HOST_CONTRACT_FAILED`.
With contract PASS each sub gets:
1. any both-nonzero → LAYOUT_OR_RESOURCE_BLOCKED
2. any boundary out-of-set → BOUNDARY_DEVIATION_OUT_OF_SET
3. any nonboundary strict bad: only known subnormal expected-recon cells
   (exp=0,frac≠0) → HVX_SUB_FTZ_OBSERVED, else NUMERICAL_BLOCKED
4. per-sub ratio < **1.80** or worsened !=0 → NUMERICAL_BLOCKED
5. otherwise SUPPORTED.

Every sub's label is printed. Global terminal is the highest severity
among the four (order: layout > boundary > numerical > sub-FTZ > supported)
unless the contract fails, in which case its class is the terminal.
All four supported → **`B3_R2_REALSHAPE_SUPPORTED`**. Per-sub numeric
gate thresholds are **1.80 for all S0..S3** (registered gate) with CPU
baseline predictions 1.845322281 / 1.861274622 / 1.817747597 / 1.867582060.

Pre-run label: **`B3_R2_REALSHAPE_SYNC_UNPROVEN`**. Historical labels
(rev1 full-tile `B3_R2_OPERAND_SUPPLY_BLOCKED`, rev2
`B3_R2_FULL_TILE_SUPPORTED`, C2, D8, N1 rev1–3) are unchanged. `PROVEN`
is forbidden.

## 7. Validation and gate

Phase A CPU checks: independent S0–S3 policy reconstruction 25 checks
PASS (all 14,336 policy slots; all 43,008 result slots predicted by
score→allowed-set check); host contract/classifier selftest 29 checks
PASS; loop-aware counter audit 36 checks PASS; two counter negative
controls FAIL; disasm audit 13 checks PASS on the real V81 object
(static templates 4/8/6/6/3/24; S0 helper templates and bias `|1u`
re-audited) and bias setbit negative control FAILS.

**Phase B** must verify branch lineage, unchanged rev1/rev2 evidence,
byte-identical policy, this schedule table, counter audit positive+two
negatives, CPU independent PASS, disasm/preflight positive/negative,
skel/host/stub hashes, and prereg completeness. Only after Phase B PASS
record is the single command permitted:

```bash
bash scripts/run_realshape_body.sh > docs/evidence/realshape-body-0x0C2A6008/session.txt 2>&1
```

§0 gate: project `hexatrain-realshape-1`, `--min-mem 1`, no timeout; the
runner self-gates after a pre-gate check for exactly one `... test 6 50"`
line and absence of 6 49/48/47. Failure exits90 before gate acquisition.
Phase E is the §78 no-transcription check against the allowed sets and
the sub-level boundary deviation census.
