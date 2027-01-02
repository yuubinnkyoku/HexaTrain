# loss1d-2 rev6 事前登録 (FROZEN, runner-only fix): HMX B3/R2 NS5 replay (12 frozen inputs, mode 56)

2027-01-02 JST。**rev6 = runner-only fix。r1/rev2/rev3/rev4/rev5 の retry ではない**。branch
`codex/hmx-loss1d-2-20270102` (親 `ca03e16`)。r1 (BUILD_STOP)、rev2–rev5 (PHASE_B_BLOCKED) の
prereg/runner/evidence は保存し置換しない。

## rev6 の内容 (runner-only)

- rev5 (`ca03e16`) は独立 Phase B BLOCKED
  ([PHASE_B_BLOCKED](evidence/loss1d2-rev5-body-0x0C2A6018/PHASE_B_BLOCKED.md)): archived
  positive identity に `identity_status=-1` または `build_id_status=MISMATCH` を別行で追記しても
  rev5 分類器が PASS を返す (矛盾検出不足)。`probe_host.c` L373 の `identity_status=%d` は signed。
- 修正 (`scripts/run_loss1d2_rev6_body.sh` + versioned 共有 pure 分類器
  `scripts/loss1d2_identity_helpers_v2.py`):
  - 実際の host mode-30 identity 出力の**明示 allowlist** (16 行: capability_status/raw_arch、
    unsigned_pd_status、open_status、identity_status + dsp_revision=3 dsp_q=6 dsp_mode=30
    dsp_arch=81、identity_meta=0x484d5831 arch=81 hmx_executed=0 trials=0、build_id 行
    (両 stamp = expected, build_id_status=MATCH)、dsp_identity=MATCH、close_status=0、
    RPC_OK=PASS rpc_status=0 dsp_status=OK、IDENTITY_OK=PASS、HMX_EXECUTED=N/A
    reason=identity_mode、RESOURCE_CLEANUP_OK=PASS close_status=0 dsp_status=OK、
    OBSERVED_REGRESSION_MATCH=NOT_APPLICABLE、MATH_ORACLE_MATCH=NOT_APPLICABLE、
    DYNAMIC_FEEDBACK_CONFIRMED=NOT_CONFIRMED、exit_code=0 + legend)。
  - 各 allowlist 行が 1 行ちょうど存在、未知行・重複行・欠落行・空行・signed 負値・standalone
    `build_id_status=` トークン・矛盾トークンを拒否。CRLF 正規化。
  - runner は classifier の rc 0 かつ `PASS` を要求 (else stop 12)。
- **build / fixture / terminal / budget は不変**: skel `0c426abf…08db`、host
  `251df051…76dc`、stub `04539410…06b1`、parser `eb64128d…1481`、active helpers
  `debe305f…dca4`、identity helpers v2 `6603d893…dd06`、stamp 0x0C2A6018、schema 0x0C2A501B、
  mode 56、q=6、12 cases、NS 5 steps、入力 aggregate `40c1a1df…f930b`、frozen scaled-normal
  予測 12 値、FTZ diagnostic 12 値、contract counts、total sync 29362、init sync 2、coverage
  128、completed iters 5、completed cases 12、frozen active SHA `f2981a03…f920`、terminal
  クラス、予算 (1 gate / 1 session / 1 identity / 1 body RPC / 0 retry、build なし)。
- **fresh rev6 パス**: evidence `docs/evidence/loss1d2-rev6-body-0x0C2A6018/`、project
  `hexatrain-loss1d2rev6`、private `build/loss1d2-rev6-private`、device dir
  `/data/local/tmp/loss1d2rev6`、Phase B record
  `docs/evidence/loss1d2-rev6-body-0x0C2A6018/PHASE_B.md`、runner
  `scripts/run_loss1d2_rev6_body.sh`。
- **offline 検証**: `test_loss1d2_identity_helpers_v2.py` (archived fixture の stamp のみ置換
  positive、CRLF、reviewer negatives、duplicate/missing/unknown/負値/誤値、実 Git Bash CLI)、
  `audit_loss1d2_rev6_runner.py` (static + mutation + body protocol)、rev5–rev2/r1 audits、
  contract/include audits、PC テスト群。

## 保留 (owner return まで)

device/ADB/gate/status/runner 実行、mock 呼び出し、scheduling、build、Phase B PASS、Phase D は
owner の明示 return まで行わない。
