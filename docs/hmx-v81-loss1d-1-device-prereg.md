# loss1d-1 事前登録: HMX B3/R2 NS5 replay (12 frozen inputs, mode 55)

2027-01-02 JST。branch `codex/hmx-loss1d-1-20270102` (親 `d1c32ce`)、Mode 55、q=6、
schema `0x0C2A501A`、stamp `0x0C2A6017`、trials 1。**実行前は
`LOSS1D_NS5_UNPROVEN`**。loss-1c / capture-1〜11 / ts-3 rev1〜rev4.3 の登録・証跡・runner・
claim・バイナリ・履歴は保存し置換しない。live training なし (12 frozen 入力の単発 replay のみ)。

## 目的と凍結入力

- capture-11 (`LOSS1C_CAPTURE_SUPPORTED`, contract only) の packed 12 入力を replay する。
- 入力 digest: packer aggregate
  `40c1a1df331b7c8d9d1b9a866d622a134dc467bb2677d66faddc60be166f930b`。
- 12 ケース (step1 → step2、wq / wk / wv / wo / ffn_w1 / ffn_w2 の順) は canonical wide 64×N の
  f16 hi/lo ペア。per-case pins (hi_lo_sha256) は fixture に凍結する。
- 係数 split: `a=(a_hi,a_lo)`, `b=(b_hi,b_lo)`, `c=(c_hi,c_lo)` を RN16 high + residual low で
  (a=3.4445, b=-4.775, c=2.0315)、identity low は zero、対角 low は matching tile のみ。
- NS5 5 回、4 chains/iter: `G=split(B3(X,X^T))`, `G2=split(B3(G,G))`,
  `poly=split(sc(G,b)+sc(G2,c))`, `next=split(sc(X,a)+B3(poly,X))`。scaled converter
  `R(t)=RN16(RN16(64*t)/64)` を全 4 chain 境界に適用 (`high=R(acc)`, `low=R(acc-high)`)。
- 出力は canonical wide の high+low 再構成 `double(hi)+double(lo)`。

## 凍結予測 (Astra 独立計算、scaled normal、%.17g、case order)

```
7.8804970486241486e-06
7.7086417630786667e-06
1.5842013548067648e-05
1.3712187967370093e-05
6.2809716271773282e-06
7.2390146652336894e-06
6.2049883552543548e-06
6.2751256217514545e-06
1.2083312808915161e-05
1.0705580909886559e-05
6.026846090646296e-06
6.1112065968555361e-06
```

## FTZ diagnostic (受理しない、diagnostic のみ、順序同上)

```
0.0029627522291112572
0.003345794074667229
0.0039211610565663543
0.0036699120430206639
0.0017666205746719845
0.0015157619975601259
0.0024665634380931015
0.002878987384647611
0.0034235442691749611
0.0032097300664779963
0.0016754411134867213
0.0013839491357949003
```

FTZ は決して受理しない (diagnostic としてのみ記録)。

## 判定 (contract-only terminal)

- 参照: frozen nominal FP64 NS5 を packed 入力 (canonical wide) に適用した出力。各ケースの
  `relL2 = ||reconstructed(high+low) - ref||_F / ||ref||_F`。
- **`LOSS1D_NS5_WITHIN_PREREG_BAND`**: 12 ケースすべての relL2 が
  `[scaled_normal_pred / 3, 3 * scaled_normal_pred]` (inclusive) 内。
- それ以外は **`LOSS1D_NS5_OUT_OF_SET`**。
- contract 不成立は **`LOSS1D_NS5_CONTRACT_FAILED`** (数値解釈禁止)。
- FTZ は決して受理しない。

## 予算

1 build (skel + host + stub の単一 recipe)、1 gate、1 session、1 identity、1 body RPC、retry 0。
`mode 55`、q=6、trials 1。

## 契約・メタデータ

- 12 ケース × (出力 hi/lo 64×128 = 8192 cells × 2) を slots に置く。ケースごとに
  64×N (N=64/128) の hi/lo を記録。
- metadata guards: build id / schema / selector / address gate (0x1F) / VTCM guard / L2 guard /
  untouched / guard echo / log (3 entries) / bias loads / rs pair / bias sets / restore
  pre-post-wgt match / total sync / init sync / iters / completed iters / gate points /
  coverage / shapes / shape counters / pristine FNV / total pristine。
- coverage: 各ケースの出力 tile 書き込み完了後に coverage を進め、期待値は case 数と tile 数から
  導出。
- pristine FNV: 初期化結果 plane の FNV と total pristine (負例で検出)。
- 負例: 契約違反 (coverage 不足、pristine 改変、guard echo 不一致、restore 不一致、bias 不一致、
  metadata 改変、selector 不一致、schema 不一致) をすべて fail closed。

## 再利用 (ts-3 rev4.3 / capture-11)

- gate/runner/audit/ownership/identity の安全モデル: ts-3 rev4.3 の full gate identity mode30
  strict double echo、digest skel/host/stub、active-run/monitor、capture-11 の sticky pins、
  EPOCHREALTIME microsecond 閾値 (2s target / 3s max)、single claim、committed Phase B PASS guard。
- 1 build / 1 gate / 1 session / 1 identity / 1 body RPC / 0 retry。

## 実装 (Phase A のみ、device 実行なし)

- `host_tests/hmx_acc_residual_rpc/hmx_loss1d1_contract.h` (mode55 contract)
- `host_tests/hmx_acc_residual_rpc/hmx_mode55_loss1d1.h` (handler)
- `host_tests/hmx_acc_residual_rpc/hmx_loss1d1_host.h` (host contract/verdict)
- `host_tests/hmx_acc_residual_rpc/probe_loss1d1_host_selftest.c` (host selftest)
- `scripts/gen_loss1d1_fixture.py` (reproducible fixture header generator、private 出力は ignored)
- `scripts/run_loss1d1_body.sh` (runner、Phase B PASS guard)
- `scripts/build_hmx_loss1d1.ps1` (1 build recipe)
- offline tests/audits (counter enumeration、mutations、capacity checks)

## gaps

- Phase B PASS は未実施 (`PHASE_B.md` なし)。device 実行 (Phase D) は未実施。
- 生成 fixture header とバイナリは ignored のみ。
