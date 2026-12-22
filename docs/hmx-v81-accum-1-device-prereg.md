# ACCUM-1 — in-acc chaining error accumulation (Mode 50, 8 seeds × 16 prefixes) preregistration

Status: **Phase A registration; executable only after Phase B PASS is
recorded.** Date 2026-12-22. Branch `codex/hmx-accum-1-20261222` from
bias-1 head `d63b7b9`. **No device contact for this registration.**
Mode **50**, q=6, **schema `0x0C2A500E`, stamp `0x0C2A600B`**.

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

## 1. Fixed shape, seeds, operands, chaining

- Shape is fixed to **S0 type, one tile 32×32, 1,024 cells, k=32**;
  no shape mixture. Plain then B3 per seed. B3 is the gate target;
  plain is reference-only. Both variants use identical operands/oracle.
- **N=8 seeds**: the bias-1 list `0xE3C0117E5EEDF00D + i` (i0..7).
  **K=16** prefixes per seed.
- For seed i and step j (0..15; prefix n=j+1), initialize
  xorshift64 state `s = seed_i XOR ((j+1)*0x9E3779B97F4A7C15 mod 2^64)`.
  For each of 1024 cells, first advance xorshift64 (`s^=s<<13; s^=s>>7; s^=s<<17`, 64-bit) to get weight
  `w=4*((s>>11)/2^53)-2`; advance again to get activation `x` with the
  same formula. w then x. Hi/lo use the rev2 fp16 split rule.
- **Chaining**: per variant, `acc_0=0`,
  `acc_n=acc_{n-1}+A_n·W_n`; `mxclracc` once at the start of the
  variant chain only. After **every** step j, convert/store acc to the
  prefix-j result and read it out (no early exit, no conditional).
  The B3 step uses hi-hi, hi-lo, lo-hi MMA in the rev2 order; plain uses
  hi-hi. The store is non-destructive (the prompt's registered premise).
- Per seed: L2 guard protocol (vmem fill → syncht → self echo →
  scalar 32×memw refill×2 → syncht), same as bias-1. Global VTCM+L2
  guard init once. Guard sync for the seed protocol is counted in B3.

## 2. Policy data and digests

**Logical output layout** is `(seed, variant, prefix n=1..16, cell)`,
262,144 logical slots (`8*2*16*1024`). Raw result ints are **786,432**
(3 per slot): for each `(seed,variant,prefix)` block, in order
`pos[1024], neg[1024], recon[1024]` (block base `blk*3*1024`,
blk=`(seed*2+variant)*16+prefix_index`). `body-slots.csv` is these raw
786,432 ints; `body-meta.csv` is the 896 metadata words.

- oracle doubles: unique logical values **8×16×1024=131,072**, exact
  double sum of the sequential chain. Stored policy-level array is
  duplicated for plain and B3: **262,144** doubles,
  order `(seed,variant,prefix,cell)`; plain==B3 duplicates.
- baseline: for each prefix `r0 = rn16(64·oracle)` (q6 domain). All
  prefix baselines are nonzero normal; max |64·oracle| = **7827.943585**.
- both-sided allowed set (G2): every stored entry has
  `allowed_low = r0−1` raw FP16, `allowed_high = r0+1` raw FP16;
  `r0 = (low+high)/2` (integer midpoint) matches CPU baseline for all
  262,144 entries. Serialized `allowed-sets.serialized` is `<2H`
  (low,high) LE per slot, duplicated per variant.
- boundary band: `bdist_ulp(oracle) ≤ 0.25` (same function as N1/rs2,
  internally uses 64·acc), duplicated per variant, serialized 1 byte
  mask per policy slot. Total **131,522** stored bits; unique
  seed×prefix×cell = **65,761**. Report-only; not a gate.
- digests sha256: boundary-band.serialized (262,144 B)
  `83e04a0d2bfd01aa0c4e8cf0f759732562133b59646980f7cb67ed0e9aa97ec5`;
  allowed-sets (1,048,576 B)
  `d1dc5b0b6df81991369f7a41d816cd78af383eea25f41ace402b88c499ab14de`;
  oracle (2,097,152 B)
  `43bf3169cbbdf3abe11f61679ee5ca96932afaca93b65f7b628e0d08ebe640ec`;
  cases.h `4c56c6a6ee845ba54b7cbf6aabb0a470e126f3c421b681d6fdd36c31d44edb60`;
  expected.h `4583ac59b70a128ee4203a55d19ace4fd88af8e95491c49659d12a96bcf41c60`.

## 3. Gates, ULP, classification

Let `V=fp16_decode(obs)` (q6 domain; do NOT divide by64) and
`e=(V−64·oracle)/ULP(obs_bits)`. Let `e_raw=(obs_bits>>10)&0x1f`;
**ULP = 2^-24 if e_raw==0, else 2^(e_raw−25)**. ULP is the prefix's
own observed exponent. Mean signed err is over that group's cells.

- **G1**: contract/guard/sync/FNV same basis as bias-1. Contract:
  guard bits3/3, echo0x5A5A5A5A, untouched1, sentinel0, address gate
  0x1F, cleanup0, build/schema/selector, operand_log, bias_loads2,
  RS pair/bias sets, restore checks, per-step operand FNV (8×16×4),
  per-seed echo/seed id, per-seed×variant counts and sync.
  Counts per seed (exact; see contract):
  - plain: mma16,cvt32,store32,sync48,mx1,recon16/256,pro0/0,mid0/0,mma_plain16,mma_b3 0
  - B3: mma48,cvt32,store32,sync130,mx1,recon16/256,pro80/1280,mid48/768,mma_plain0,mma_b3 48
  - **sync per (seed,variant) = {48,130}**; seed sum178;
    init sync2; **TOTAL_SYNC=1426**. Per-step: plain 1 MMA/3 sync,
    B3 3 MMA/8 sync; 16× then guard2 into B3.
- **G2** (B3, all 8 seeds × all 16 prefixes): recon raw bits in
  `[allowed_low,allowed_high]` i.e. `{r0−1,r0,r0+1}`. Any out → terminal.
- **G3a**: every (seed, n∈{1,2,4,8,16}) mean signed err has |mean|<0.05.
- **G3b**: pooled mean|e| for each of the same five n ∈ [0.20,0.35].
- **G3c**: pooled mean|e|(16) − pooled mean|e|(1) < 0.05.
- **G4**: plain census/stats are recorded reference only, no gate.
- Classification (first match):
  1. G1 fail → `B3_R2_ACC_CONTRACT_FAILED`
  2. G2 out-of-set → `B3_R2_ACC_CELL_OUT_OF_SET`
  3. G3 violation with n-monotonic growth → `B3_R2_ACC_ERROR_GROWTH_DETECTED`;
     operational: `(pooled mean|e| over gate points non-decreasing AND (G3b or G3c violated))`
     OR `(exists seed whose |mean| over gate points is non-decreasing and |mean(16)|>=0.05)`.
  4. other G3 violation → `B3_R2_ACC_OUT_OF_BAND`
  5. all pass → **`B3_R2_ACC_ROUNDING_DOMINATED`**.
  Pre-run label **`B3_R2_ACC_UNPROVEN`**. History labels unchanged;
  `PROVEN` forbidden.
- **CPU baseline registration check** (not device): 12 CPU checks PASS;
  baseline gate-mean max|mean|=0.020212888; pooled mean|e| over gate
  n=1,2,4,8,16 = 0.250260080, 0.251793211, 0.247818931, 0.252284414,
  0.250118833; delta16−1=−0.000141246. All-prefix mean|e| range
  0.239553–0.259489; all-prefix max |mean|=0.023135728 (seed4,prefix14).

## 4. Metadata (896 words)

0..8 generic; 9 build,10 selector,11 schema,12 build2,13 sentinel0,
14 failure0,15 first_bad0,16 address gate0x1F,17 cleanup0,18 VTCM guard3,
19 L2 guard3,20 untouched1,21/22 guard echo,23..26 operand log,
27 bias loads2,28 rs pair0x10000001,29 bias sets0x100,30/31 bias0/1
addresses,32..35 restore pre/post/wgt + match,36 total sync1426,
37 seed count8,38 init sync2,39 K16,40 gate points5,41..47 zero.
48+seed*4: seed_lo,seed_hi,echo_vtcm,echo_l2. 80+(seed*16+step)*4+k:
per-step operand FNV (k=ahi,alo,whi,wlo; same per variant).
592+(seed*2+variant)*16: per-variant fields
`mma,cvt,store,sync,mx,recon_loops,recon_vectors,pro_tiles,pro_vectors,
mid_tiles,mid_vectors,mma_plain,mma_b3` + 3 reserved; 848..895 zero.

## 5. Budget and Phase B

Budget **1 build /1 gate /1 session /1 identity /1 body /0 retry**;
§0 gate project `hexatrain-accum-1`, `--min-mem 1`, no timeout. Only
command after Phase B record:
```bash
bash scripts/run_accum_body.sh > docs/evidence/accum-body-0x0C2A600B/session.txt 2>&1
```
CPU validations: `hmx_accum_cpu_test.py` 12 PASS, host selftest 25 PASS,
counter audit21 PASS, disasm audit7 PASS. The fourth gate must verify
lineage, policy digests, PRNG/oracle independent regeneration, per-call
counter re-enumeration 16×, disasm, existing+accum negatives, digest,
classifier synthetic slots (all terminals), preflight.
The four accum-specific negative controls and the four inherited
negatives were **not built in Phase A**; this is documented in the
evidence README (same treatment as bias-1). Fail-closed coverage:
acc-clear/operand-stale are caught by oracle/G2/FNV, K off-by-one by
sync/count contract, missing prefix store by store/recon counts and
the 786,432 range check.
