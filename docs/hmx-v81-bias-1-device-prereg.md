# Bias-1 — systematic-bias measurement (Mode 50, N=8 seeds) pre-registration

Status: **Phase A registration; executable only after Phase B PASS is
recorded.** Date: 2026-12-22. Owner delegation「あなたが決めて」.
Branch `codex/hmx-bias-1-20261222` from realshape-2 Phase E record
`962f978` (the instruction's run commit `25c443d` is `962f978`'s parent;
the Phase E record is included as required). **No device contact.**
Mode **50**, q=6, **schema `0x0C2A500D`, stamp `0x0C2A600A`**.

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

## 1. Mission

Realshape-2's terminal `B3_R2_REALSHAPE_BOUNDARY_DEVIATION_OUT_OF_SET`
is accepted and is not re-run (body-slots byte-identical across realshape-1
and -2; the tie cell is understood). The next stage is **systematic
bias**. One invocation executes the same S0/S1/S2/S3 shapes for **N=8
independent seeds**, plain then B3 each, and returns all results. This
confirms whether the near-zero B3 signed bias seen in the single-fixture
pilot is structural or data-dependent, and supplies inputs for stage③.

## 2. Seed list and fixture generation

`HMX_BIAS_NSEEDS=8`; seeds are
`0xE3C0117E5EEDF00D + i`, i=0..7:
`E3C0117E5EEDF00D, …E, …F, …010, …011, …012, …013, …014`.
For each seed, run the same xorshift64 used by realshape-1:
for 4,096 cells, `s^=s<<13; s^=s>>7; s^=s<<17` (64-bit) and
`w=4*((s>>11)/2^53)-2`; advance the same xorshift once more and
`x=4*((s>>11)/2^53)-2`; order is w then x. No anchors.

- S1 uses all 4,096 `x`,`w` as 64×64 truth.
- X0,W0 for 32×32 S0/S2/S3 are the first 1,024 elements of that seed's
  same 4,096-element x,w sequence (row-major 32×32). X0/W0 are thus
  regenerated per seed, not carried from realshape.
- S2: dY=X0 natural, wgt[i,o]=W0[o,i] (transposed); S3: dY=W0,
  X=X0, act[o,s]=dY[s,o]ᵀ, wgt[i,s]=X[s,i]ᵀ. Hi/lo splits use the rev2
  float-arithmetic rule. S0 is new seeded (not the anchored rev2 S0).
- seed0's S1 equals realshape-1/2's S1 (same seed and 64×64 generator);
  all other subcases are this registration's seeded fixtures.

## 3. Pre-registered data

Per seed and sub×variant, the exact-double oracle (same definitions as
realshape) and the CPU baseline FP16 pos/neg/recon are generated.
`hmx_bias_oracle_y` has the 114,688 policy entries in
seed→sub→variant→cell order; plain and B3 have equal duplicated oracle
values. `hmx_bias_expected_*`, `hmx_bias_allowed_recon_low/high` and
`hmx_bias_boundary_mask` are flat `[seed*14336 + sub-policy-base + variant*n + cell]`.
- **Both-sided allowed set (G2):** for every B3 cell, the gate is on the
  reconstructed basic value `out_recon/64`. Allowed is `r0` plus either
  adjacent FP16 value: raw FP16 bits `{r0-1, r0, r0+1}` (all baselines are
  nonzero normal, so this is a three-value interval). Realshape-2's
  one-sided `+1` lesson is reflected before the run; this is not
  post-hoc. Plain is reference-only and is not gated.
- Out_pos/out_neg remain reported diagnostics (not part of the bias-1
  G2 gate); they are stored in the raw slots for audit.
- Boundary band is the realshape definition `d≤0.25 ULP` where
  `d` is distance to the fp16 rounding midpoint; it is **report-only**
  (the G2 allowed set is unconditional ±1 for all cells). Boundary
  mask counts: S0 8137, S1 32859, S2 8099, S3 8127; total 57222 of
  114,688 policy slots.
- Digests (sha256): boundary-band 114688 B
  `0f2774117f9848b7b694cafe75261cf21ac0d86e8a8072d8d2f60b166b29932c`;
  allowed-sets 458752 B (2×u16 LE `(lo,hi)` per policy slot)
  `28d21a2b8c32bd67c58285913601359dba8b66549f5ef668681fef51a4792184`;
  oracle 917504 B
  `9cf77a9f7fcc725f6774321dd60cd2d38fd09323f0f4cf9f66a54c9e725ddbc5`;
  cases.h `f59ddae74c2126ee3539fa93dcd6fa6bbcda03d4e1d47e27e76d1e01055a0a75`;
  expected.h `b2164f7cf2e9324ae8aa92a4b1fbd179a63bd6559cc9d7bd281debc7d9d9bf12`.

## 4. Gates and labels

- **G1 contract/guard/sync**: same shape of contract as realshape-2:
  guard bits3/3, echo0x5A5A5A5A, per-seed guard protocol (vmem fill→
  syncht→self echo→scalar 32×memw refill×2→syncht), untouched1,
  sentinel0, address gate0x1F, cleanup0, counts, FNV per seed×sub,
  restore checks. All must pass.
- **G2 per-cell sanity** for all seeds and all cells, **B3 only**:
  `observed_recon` raw bits ∈ `{r0−1,r0,r0+1}`. If any is outside:
  `B3_R2_BIAS_CELL_OUT_OF_SET`.
- **G3 bias band**, all seed×sub B3 means:
  `e = (observed_basic − oracle) / ULP(observed_basic)` with
  `observed_basic = fp16(out_recon)/64`; mean over that sub's n cells
  (1024,4096,1024,1024). `ULP(v)`=2^-24 for v=0 or subnormal, else
  `2^(floor(log2|v|)−10)`. Every one of the 32 means must satisfy
  `|mean| < 0.05 ULP`. Any outside → `B3_R2_BIAS_OUT_OF_BAND`.
  CPU baseline check: max |mean| is 0.012537158 (seed1,S2), all 32 <0.05.
- **G4 plain reference**: report plain stats too; plain is not a gate
  (known plain zero-recon outliers of R2; pilot rationale).
- Contract fail → `B3_R2_BIAS_CONTRACT_FAILED`. Pre-run label
  **`B3_R2_BIAS_UNPROVEN`**. If G1-G3 pass →
  **`B3_R2_BIAS_WITHIN_PREREG_BAND`**. History labels unchanged; `PROVEN`
  forbidden.

## 5. Result and metadata layout

Results: **344,064 slots** = 8 blocks ×43,008. Seed block starts
`seed*43008`; inside a block the realshape-2 result offsets apply:
S0 0, S1 6144, S2 30720, S3 36864 (variant0 plain, variant1 B3,
each pos/neg/recon contiguous by cell). Metadata **688 words**:
global 0..36 same shape as realshape-2 (schema/selector/build, guards,
echo, logs, bias/rs, restore, total sync); 37 seed count=8; 38 init
sync=2; 39..47 reserved0. Per-seed records start48, stride80:
for sub0..3, 16 fields at 48+seed*80+sub*16 = same 16-field layout as
realshape-2 (counts total/plain/b3; recon loops/vectors; mid tiles/
vectors; prologue tiles/vectors; sync; FNV ahi,alo,whi,wlo,plain_act,
plain_wgt). Tail +64 seed_lo, +65 seed_hi, +66 echo_vtcm, +67 echo_l2;
68..79 zero.

Per-seed per-sub expected counts (same as realshape-2 except S0 sync):
total S0 0x04040402, S1 0x10102008, S2/S3 0x04040402; plain
0x02020101 /0x08080804 /0x02020101 /0x02020101; B3
0x02020301 /0x08081804 /0x02020301 /0x02020301; recon loops/vectors
2/32,8/128,2/32,2/32; mid 3/48,24/384,3/48,3/48; prologue
5/80,40/640,5/80,5/80. **Per-sub sync = {11,78,11,11}** (S0 generic
helpers11; plus new per-seed guard2 in S1; S2/S3 11). Per seed sum111;
global init sync2; **TOTAL_SYNC=890**; bias_loads=2.
FNV are recomputed for every seed×sub from the four operand arrays
(plain_act=ahi, plain_wgt=whi). Loads/RS pair/bias sets/addrs and all
layout offsets are unchanged from realshape-2.

## 6. Validation and Phase B

CPU: bias baseline test 9 checks PASS (allowed low/high are baseline
±1 for all 114688; all 32 B3 means pass 0.05; digests; S1 seed0 equals
realshape-1 S1); host contract/classifier selftest 21 checks PASS.
Disasm/counter audits and negative controls are recorded in the evidence
directory. Phase B must verify lineage, policy digests, per-seed loop and
guard protocol, counter re-enumeration (11/78/11/11, 890 total),
preflight, hashes, docs. The optional new negative controls (seed loop 1
and stale-operand reuse) were not implemented; Phase B accepted this
(non-blocking) because the fail-closed checks remain: fixed 344,064
results plus per-seed FNV and total_sync890 catch seed-loop-1, while
stale operands trigger G2 out-of-set and guard-protocol sync failures.
Prior counter negatives (extra++ and loop off-by-one) were re-run.

Budget **1 build /1 gate /1 session /1 identity /1 body /0 retry**; §0
gate project `hexatrain-bias-1`, `--min-mem 1`, no timeout. Only command
after Phase B record:
```bash
bash scripts/run_bias_body.sh > docs/evidence/bias-body-0x0C2A600A/session.txt 2>&1
```
The runner requires exactly one `... test 6 50"` line and no old
6 49/48/47, fails exit90 before gate otherwise. Phase E: §78 three-point
comparison of 344,064 slots, G2 census per seed/sub, G3 independent
recalculation, compare with pilot, terminal record.
