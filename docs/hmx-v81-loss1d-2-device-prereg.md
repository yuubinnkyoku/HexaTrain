# loss1d-2 事前登録 (FROZEN): HMX B3/R2 NS5 replay (12 frozen inputs, mode 56)

2027-01-02 JST。**frozen (PC offline、device 実行なし)**。branch
`codex/hmx-loss1d-2-20270102` (親 `c92767a`)、Mode 56、q=6、schema `0x0C2A501B`、
stamp `0x0C2A6018`、trials 1。loss1d-1 (`81feb3c`) は Phase B BLOCKED
([PHASE_B_BLOCKED](evidence/loss1d1-body-0x0C2A6017/PHASE_B_BLOCKED.md))。loss1d-1 の登録・
evidence は保存し置換しない。

## loss1d-1 の BLOCKED 修正 (loss1d-2)

- runner: `CHECK_FILE` と diff guard を自身 (`scripts/run_loss1d2_body.sh`) に修正。
  body 出力ラベルを `loss1d2_` に、skel 名 `loss1d2-body-r1.so`、terminal ラベルを
  `LOSS1D_NS5_*` に修正。branch `codex/hmx-loss1d-2-20270102`、capture-11 の sticky lock
  (`gadb_precheck`) と EPOCHREALTIME microsecond monitor を継承。
- host: `hmx_loss1d2_report` が `hmx_loss1d2_load_ref` を必ず呼び、reference の FNV-1a
  checksum を検証し、全 raw `loss1d2_slots=` / `loss1d2_meta=` と正確な verdict を出力する。
- DSP handler: `l1d2_chain` の出力 store は実際の 32×32 tile store を coverage で数える
  (hi/lo 各 1: square 8、wide 16、合計 128)。`ns[1]` は wide で `transpose_right=1` (旧
  loss1d-1 の `transpose_right=0` は wide X で OOB)。per-plane pristine/padding と coverage
  合計 128 を contract で強制。
- `META_CASE_BASE` は 56 (header fields 9..48, spare 49..55=0, case blocks 56..1015, tail 1016..1023=0; static_assert で非重複と end<=1024 を保証)。per-plane shape は `CASE_SHAPE[p % 12]` (case 4,5 wide, 6..9 square)。host `results_ok` は active plane の finite/非 pristine と padding 期待値を強制。
- 共有 pure parser `scripts/loss1d2_parse_report.py` を runner と tests が使用 (SHA を runner に pin)。strict 文法: finite 非負の rel_l2/pred、frozen 12 pred と一致、in_band/terminal を再計算して一致、slots 196608 各値 0..0xFFFF かつ finite half (v&0x7C00)!=0x7C00、active plane 非 pristine / padding 期待値、meta header/counts (magic/arch/vtcm/schema/build/selector/guards/log/bias/restore/sync/coverage/cases/aggregate)、spare 49..55 と case spare 14,15 と 17..79 と tail=0。
- runner は EXPECT_SHA/EXPECT_HOST_SHA を 0 placeholder にして stale mode55 ハッシュを拒否 (実 mode56 build まで gate 前 fail closed)。
- contract `results_ok` は half NaN/Inf を拒否、active FNV と pristine hash を比較。handler も active plane 検証、coverage zero は address_gate 検証後。
- metadata layout (1024 ints): header 0..48、49 = `META_COMPLETED_CASES` (observed 12)、spare 50..55=0、case blocks 56..1015 (stride 80: 0..12 counts、13 coverage、14 observed iterations per case (=NS steps)、15 spare=0、16 completed、17..79 spare=0)、tail 1016..1023=0。
- `META_COMPLETED_ITERS` (39) = observed iterations per case (min over cases, 5)、`META_COMPLETED_CASES` (49) = observed completed cases (12)、`META_GATE_POINTS` (40) = observed cases (12) — いずれも観測値から算出 (hardcode しない)。
- 共有 portable metadata writer `hmx_loss1d2_meta.h` を DSP handler と PC integration test が使用。restore match は全 12 ケースで検査。
- `HMX_LOSS1D2_EXPECT_TOTAL_PRISTINE` は 24 planes の FNV 0xC2859DC5 (ts-3 の 0x09929DC5 は 144 planes 用で誤り)。
- 共有 portable case loop `hmx_loss1d2_loop.h` (`hmx_loss1d2_setup_terms` / `hmx_loss1d2_run_ns` / `hmx_loss1d2_store_case` / `hmx_loss1d2_record_case`) を DSP handler と host emulation が同一に使用 (term 定義・K/tile スケジュール・store・metadata を 1 箇所に集約)。host emulation は独立 comparator と frozen active SHA `f2981a03…f920` (f16 ビット列の SHA-256)、全 1024 語一致、counter negatives、guard canary を検証。
- offline Mode56 build recipe: `scripts/build_hmx_loss1d2.ps1` + `scripts/build_hmx_loss1d2_skel.ps1` (stamp 0x0C2A6018、`-I build\loss1d2gen`、出力 `build/d8skel/loss1d2-body-r1.so` / `build/n1host/loss1d2/hexatrain_hmx_acc_residual_test`、fixture/reference は `gen_loss1d2_fixture.py` が生成)。runner は実 mode56 build まで hash placeholder で gate 前 fail closed。
- 観測カウンタは stride-16 の scratch (`HMX_TS3_META_STEP_STRIDE`, static_assert 付き) に書き出して先頭 13 をコピー (13-int バッファは dst[13]/dst[15] の stack OOB)。`hmx_ts3_put_counts` は `hmx_ts3_contract.h`、`hmx_rs_cnt_t` は `hmx_rs_contract.h` に移動 (portable、DSP 変更なし)。
- handler 修正: `g2[0].transpose_right = 1` (ts-3 規約 G·G; B3 出力 G は hi*lo 項のため厳密対称ではない)、`ns[1].left_cols = m` (t3_poly は 64×64)。host emulation (`probe_loss1d2_handler_emul.c`) が実 handler の case loop を production slice/読出しモデル/メタデータ writer で実行し、report を production parser で検証して PASS。
- 全 tile indexing を共有 index ヘッダ `hmx_loss1d2_index.h` (`hmx_loss1d2_slice` は production ts3_slice の実体) と host emulation
  (`probe_loss1d2_tile_emul.c` / `probe_loss1d2_chain_math.c`, bounds check 付き、非対称
  データ) で検証。
- host の `load_ref` は ignored embedded 参照ヘッダ (`hmx_loss1d2_ref_embed.h`, 生成) を
  優先し任意 cwd で動作。report は `loss1d2_contract=PASS|FAIL`、`loss1d2_label=`、
  `loss1d2_verdict=`、raw `loss1d2_slots=` / `loss1d2_meta=` を出力 (runner 要件と統一)。
- handler は coverage を最初の read 前に明示 zero 化、bias loads は観測カウント、per-plane
  pristine と metadata padding を metadata で強制 (contract も検査)。probe_dsp.c /
  probe_host.c に mode56 を登録 (MODE_MAX 56、mode55 維持、シンボル衝突なし)。

## 凍結予測 (loss1d-1 と同じ Astra scaled normal、%.17g、case order)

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

FTZ diagnostic only (決して受理しない)。input aggregate
`40c1a1df331b7c8d9d1b9a866d622a134dc467bb2677d66faddc60be166f930b`。判定は loss1d-1 と
同じ (`LOSS1D_NS5_WITHIN_PREREG_BAND` / `LOSS1D_NS5_OUT_OF_SET` / `LOSS1D_NS5_CONTRACT_FAILED`)。

## 予算

1 build / 1 gate / 1 session / 1 identity / 1 body RPC / 0 retry。device 実行は owner の
return notice 後まで保留。**この prereg は frozen。real binary pins (skel/host sha256) は 成功した mode56 build の後にのみ runner に記入する (それまでは 0 placeholder で gate 前 fail closed)。device/ADB/gate/status/runner 実行は owner の return notice まで行わない。**

## 検証 (offline、PC-only)

- `audit_loss1d2_contract.py`: `loss1d2_contract_audit=PASS`。
- `audit_loss1d2_runner.py`: `loss1d2_runner_audit=PASS`。
- `test_loss1d2_runner_timing.py`: `loss1d2_runner_timing_tests=PASS`。
- `probe_loss1d2_host_selftest`: `loss1d2_host_selftest=PASS checks=26`。
- `probe_loss1d2_tile_emul`: `loss1d2_tile_emul=PASS checks=12`。
- handler (`hmx_mode56_loss1d2.h`) は DSP コンテキスト依存のため host コンパイル不可
  (次回 DSP build で検証)。生成 header/binary は ignored。

## 凍結値 (FROZEN)

- mode 56、q=6、schema `0x0C2A501B`、stamp `0x0C2A6018`、trials 1、12 cases、NS 5 steps。
- 入力 aggregate sha256 `40c1a1df331b7c8d9d1b9a866d622a134dc467bb2677d66faddc60be166f930b`
  (per-case hi_lo pins は生成 header `build/loss1d2gen/hmx_loss1d2_cases.h` と contract)。
- frozen scaled-normal predictions (Astra、%.17g、case order): 上記 12 値。
- FTZ diagnostic (決して受理しない) 12 値: 上記。
- contract counts (per case): square `{800,320,320,2000,80,160,2560,1200,19200,720,11520,80,720}`、
  wide `{1420,400,400,3340,100,200,3200,2200,35200,1320,21120,100,1320}`; total sync 29362、
  init sync 2、coverage 128 (8 square / 16 wide)、completed iters 5、completed cases 12。
- frozen active SHA (f16 bits, 12 cases hi then lo): `f2981a03f40652bf48b56a9cac708e5abac463f7734273e402ba1c477a20f920`。
- 1 build / 1 gate / 1 session / 1 identity / 1 body RPC / 0 retry。
