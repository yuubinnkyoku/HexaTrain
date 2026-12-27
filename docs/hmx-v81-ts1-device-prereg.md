# TS-1 — 24-step closed-loop training-step probe on B3/R2 (Mode 52)

> **Final state (2026-12-28 JST): Phase E complete — ts-1 closed.**
> Official terminal remains **`B3_R2_TRAINSTEP_CONTRACT_FAILED`**;
> no retry. Vibe's independent verification is Knowledge §123 and
> `docs/evidence/ts1-body-0x0C2A6011/POSTVALIDATION.md`. The numeric
> postmortem is not a PASS verdict.

> **Phase D result (2026-12-28 JST): `B3_R2_TRAINSTEP_CONTRACT_FAILED`
> — two legitimate `0xA5A5` f16 result bits collided with the result
> sentinel. Fail-closed; no band verdict; no retry.** See
> `docs/evidence/ts1-body-0x0C2A6011/PHASE_D_RESULT.md`.

> **Phase B PASS recorded (2026-12-28 JST, Knowledge §122).** Vibe
> validated GitHub `50a7f43`; one device run is authorized. See
> `docs/evidence/ts1-body-0x0C2A6011/PREVALIDATION.md`.

Status: **Phase A registration, 2026-12-28 JST.** Branch
`codex/hmx-ts1-20261228` from `0af5d58` (ns-1 rev2 closure head). **No
device contact at registration.** Mode **52**, q=6, **schema `0x0C2A5014` / stamp
`0x0C2A6011`**. Pre-run label
**`B3_R2_TRAINSTEP_UNPROVEN`**. Executable only after Vibe's Phase B
PASS is recorded in the repo.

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

## 1. Question

Does a full training step — gradient, momentum, the already-proven
ns-1 NS5 core and weight update — stay inside the CPU-model-predicted
trajectory when iterated 24 times in a closed loop on B3/R2? This is
stage ④-2 after ns-1. It covers both the plain f16 arm and the B3+R2
hi/lo arm. It does not answer practical throughput, training-shape
scale, an LLM loss, or NS7+.

One step (both arms use the same algorithm):

```
buf_t = beta * buf_{t-1} + W_{t-1} A2 + NCA
O_t   = NS5(buf_t)                    (five iterations, ns-1 core)
W_t   = W_{t-1} - lr * O_t
```

`A2=A*A`, `NCA=-Wstar*A2`. `buf_0=0` and `W_0=fixture`. `W` and
`buf` are loop-carry state; ACC is not carried across steps. Arm P
runs all 24 steps first, then arm B; that order is registered. The
gradient is W-dependent by construction.

The NS5 constants are the ns-1 frozen RN16 values: `a=0x42e4`,
`b=0xc4c6`, `c=0x4010`. Hyperparameters are the RN16-exact values
`beta=0x3b33` (0.89990234375) and `lr=0x251f`
(0.0200042724609375); `-lr` is `0xa51f`.

## 2. Frozen fixture

`scripts/gen_hmx_ts1_fixture.py` is the generator; all six hashes
below were independently reproduced by Vibe before Phase A.

1. `rng = numpy.random.Generator(PCG64(0x7311E3C0117E5EED))`.
   `au,av = rng.standard_normal((32,32))` each; QR with the same
   positive-diagonal sign correction as ns-1 gives U,V.
2. `Wstar = U diag(s) V^T`, `s_i = 0.1+0.9(i+0.5)/32`; normalize
   `Wstar` to Frobenius norm 1.
3. `aw=rng.standard_normal((32,32))` → QR with the same correction
   → Q. `eig_i=0.2+0.2(i+0.5)/32`; `A=Q diag(eig) Q^T`; `A2=A*A`.
4. `D=rng.standard_normal((32,32))`, normalize D to norm 1;
   `W0=Wstar+D`. `CA=Wstar A2`, `NCA=-CA`.
5. Deliver W0, A2, NCA as single16 (= the pair high bits) and as
   hi/lo pair: `h=RN16(v)`, `l=RN16(v-h)`. There are six distinct
   arrays; `w0_p=w0_h`, `a2_p=a2_h`, `nca_p=nca_h`.

| array | sha256 (`<f2` bytes) |
| --- | --- |
| w0_p / w0_h | `cd91472881b0017a873e3b7b13473ccea73211742abcd07682de7a8cf397ac1e` |
| w0_l | `a1b57e350a7d44901b0f05a1f0c4b40f784cf80226d1849cb631d4da234c7020` |
| a2_p / a2_h | `dbf43f6ed92224349078ffef583e33b8102b98772413c2122f18e2c9e26b97bf` |
| a2_l | `b4ab2b9026dbc3a0346059a6fe820ece5a0e50fb0f5cd7f3dbba469590384a0e` |
| nca_p / nca_h | `f0b9dffdc625d106b1a303ee3d9db51f00a96143f9b4e1472dc97ef2cde9f291` |
| nca_l | `d6a0622d5b1d21226e00e06e31174e87ec01b3b4c83d70ce73d9841ce4d1e191` |

All six digests and the generated header hashes are recorded in
`docs/evidence/ts1-body-0x0C2A6011/fixture-digests.csv`. `A2` is
symmetric in both f16 parts; `NCA` is general and not symmetric.

## 3. Oracles, arms, and predictions

The FP64 oracle uses the delivered bits for that arm and exact
double arithmetic through all 24 steps with no quantization. Oracle
P starts at `w0_p` and uses `a2_p,nca_p`; oracle B starts at the pair
sums and uses the pair-sum A2 and NCA. NS5 is five full-precision
iterations of `G=X^T X; G2=G G; Bm=bG+cG2; X'=aX+X Bm`.

- **Arm P (plain)**: single f16 state. At every storage point
  `buf`, each NS5 intermediate `G,G2,Bm,X'`, and `W`, the exact
  double result is rounded RN16. Matmul is one-term.
- **Arm B (B3+R2 normal)**: hi/lo pair state. Every matmul is the
  three-term `ahi whi + ahi wlo + alo whi` in one ACC. Every stored
  result is re-paired; subnormals are preserved. The six diagonal
  constants (`beta,1.0,-lr,a,b,c`) always use a zero weight-low
  operand. `I*NCA` is realized as `I @ (NCA^T)` on the HMX weight
  port (because HMX computes `A W^T`); equivalently the pair-sum
  NCA is the intended term.
- **Arm B FTZ candidate (corrected definition, agreed by Vibe on
  2026-12-28)**: flush every subnormal low part at load
  (`w0_l,a2_l,nca_l`) to zero while preserving the high parts; at
  every pair split (`buf,G,G2,Bm,X',W`) round hi and low then flush
  only a subnormal low to zero. High parts are preserved. This is
  the ns-1 FTZ model consistently extended to the matrix fixture.
  The initial draft Vibe values (3.572721e-4 / 2.919664e-3) used an
  internally inconsistent fixture flush and are superseded. The
  corrected values are `t1=3.091315e-4`, `t24=1.793771e-3`; the
  normal-vs-FTZ separation is 187.7×.
- **FP32 reference (report only, not a gate)**: pair-sum fixture
  start, all arithmetic float32, fixed-k-ascending reduction. Its
  seven-digit values match the instruction table; endpoints are
  `t1=4.993709e-8`, `t24=4.213033e-7`.

The complete 24-step prediction table is
`docs/evidence/ts1-body-0x0C2A6011/pred-table.csv`; frozen oracle
arrays and `pred_rel_p`, `pred_rel_b`, `pred_rel_b_ftz`,
`pred_rel_f32` are in `hmx_ts1_expected.h`. P/B normal and all FP32
values matched the instruction at full printed precision; the FTZ
column is the corrected model above. The freeze endpoints are:
P `t1=2.280308e-4, t24=1.630806e-3`; B normal
`t1=8.693196e-7, t24=9.556245e-6`; B FTZ
`t1=3.091315e-4, t24=1.793771e-3`.

## 4. Band and terminal classes

For each arm and each t=1..24 define

```
relL2(W_dev_t, W_oracle_t) = sqrt(sum((dev-oracle)^2)/sum(oracle^2))
```

and use `pred_p[t]`, `pred_b[t]` (normal), `pred_b_ftz[t]` above.
The pass band is `[pred/3, 3*pred]` for every step and both arms.

- P: every t in band, and final `relL2` strictly `< 0.05`.
- B: **all 24** t in normal branch band, or **all 24** in FTZ branch
  band, but not a mix. Report observed branch: 1=normal
  (subnormal-preserving), 2=FTZ, 0=neither.
- PASS = contract PASS + all P bands + one complete B branch + P
  hard ceiling. Terminal
  **`B3_R2_TRAINSTEP_WITHIN_PREREG_BAND`**.

Failure labels: `B3_R2_TRAINSTEP_OUT_OF_BAND` for numeric/band
failure; `B3_R2_TRAINSTEP_CONTRACT_FAILED` for any contract,
metadata, sentinel, guard, count, restore, range, RPC or capture
failure (fail closed, no numeric interpretation, **retry 0**).
`B3_R2_TRAINSTEP_UNPROVEN` is the pre-run state. The historical
ns-1/accum labels are unchanged; `PROVEN` is forbidden.

Negative control (CPU, frozen): flip the update sign (`lr -> -lr`)
in the plain arm; t24 drift is 3.29 (measured 3.28852) and the
registered band rejects it. Phase A also tests that an F1-style
diagonal `wlo=ident` mutation is DETECTED by the source audit.

## 5. Readout, metadata and counts

Results: **73,728 ints** = 24 steps × (P1024 + B hi1024 + B lo1024).
Layout: P t1..24 at 0..24575; B hi t1..24 at 24576..49151; B lo
t1..24 at 49152..73727, each row-major 32×32 raw f16 bits. All P
and B states are initial sentinel `0xA5A5` and are checked.

Metadata is 1024 ints. Words 0..8 are the shared probe header;
words 9..40 are the ns-1-style evidence block (build id twice,
schema, selector, guards/echo, operand log, restore FNV,
total/init sync, iters/completed=24, gate points=24). Words
64..76 are arm P cumulative counts, 80..92 arm B cumulative counts
(13 fields in the same order: MMA, CVT, STORE, SYNC, MX,
RECON_LOOPS, RECON_VECTORS, PRO_TILES, PRO_VECTORS, MID_TILES,
MID_VECTORS, MMA_PLAIN, MMA_B3). Words 96..479 are P and
480..863 are B per-step blocks, 16 ints per step (the 13 fields
plus three zero words); see the enum in `hmx_ts1_contract.h`.

Actual independent source-enumerated counts:

| | P / step | B / step | 24-step both arms |
| --- | ---: | ---: | ---: |
| mx | 22 | 22 | 1056 |
| MMA | 35 | 127 | 3888 |
| CVT | 44 | 88 | 3168 |
| STORE | 44 | 88 | 3168 |
| SYNC | 114 | 342 | 10944 (+2 init =10946) |
| RECON_LOOPS | 22 | 44 | 1584 |
| RECON_VECTORS | 352 | 704 | 25344 |
| MMA_PLAIN | 35 | 22 | 1368 |
| MMA_B3 | 0 | 105 | 2520 |
| PRO_TILES/VECTORS | 0 | 175 / 2800 | 4200 / 67200 |
| MID_TILES/VECTORS | 0 | 105 / 1680 | 2520 / 40320 |

The per-step blocks must each equal these P and B values; the
cumulative blocks must equal 24× them. Total sync =10944+2=10946.
Guard protocol follows mode49 scalar-refill (same as ns-1); address
gate 0x1f, vtcm/l2 guards 3, untouched1, sentinel hits0; FNV
pre=post=weight with match1. `HMX_TS1_META_GATE_POINTS=24`.

## 6. Registration, budget, and Phase A evidence

- Branch: `codex/hmx-ts1-20261228`, parent/closure-base `0af5d58`.
- Mode52, q6, schema `0x0C2A5014`, stamp `0x0C2A6011`.
- Gate project `hexatrain-ts1`, `--min-mem 1`, no `--timeout` in the
  runner (block until acquired).
- Budget: **1 build / 1 gate / 1 session / 1 identity / 1 body / 0
  retry**. One body only; no retry. A contract failure is not
  numerically interpreted.
- Runner: `scripts/run_ts1_body.sh`; evidence
  `docs/evidence/ts1-body-0x0C2A6011/`; device dir
  `/data/local/tmp/ts1`.
- Build: `scripts/build_hmx_d8_skel.ps1 -Stamp 0x0C2A6011 -Out
  ts1-body-r1.so`. skel 1,168,216 B SHA256
  `b769c19536fdc96369d8d2ec83cc3be6acfb2b18517eab407e6eccaf2abb3f5b`;
  host 3,606,304 B SHA256
  `0c2bb9b8f0d1e9b89fc6cadaea214d2c8448b02d44aa67b68b593c9643d63c95`;
  stub unchanged `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1`.
- CPU checks: fixture six hashes, oracles, P/B normal, corrected
  FTZ, f32 fixed-reduction, negative lr flip, counter audit
  (38 checks), diagonal-wlo semantic audit (15 checks + F1 mutation
  DETECTED), host contract selftest (20 checks) all PASS.
- Disasm audit: run_mode52_ts, inlined NS5 helper call sites and
  shared helper counts all PASS.
- Evidence: `docs/evidence/ts1-body-0x0C2A6011/README.md`,
  `pred-table.csv`, `low-census.csv`, `fixture-digests.csv`.

**Phase A ends with zero device contact. Phase B (Vibe independent
verification) must PASS and be recorded before any run.**
