# loss1d-2 rev5 事前登録 (FROZEN, runner-only fix): HMX B3/R2 NS5 replay (12 frozen inputs, mode 56)

2027-01-02 JST。**rev5 = runner-only fix。r1/rev2/rev3/rev4 の retry ではない**。branch
`codex/hmx-loss1d-2-20270102` (親 `d82b553`)。r1 (BUILD_STOP)、rev2/rev3/rev4 (PHASE_B_BLOCKED) の
prereg/runner/evidence は保存し置換しない。

## rev5 の内容 (runner-only)

- rev4 (`d82b553`) は独立 Phase B BLOCKED
  ([PHASE_B_BLOCKED](evidence/loss1d2-rev4-body-0x0C2A6018/PHASE_B_BLOCKED.md)): L522 の
  `grep -c "^build_id_status=MATCH$"` は `probe_host.c:384` の行全体
  `build_id=0x%08x dsp_build_id=0x%08x build_id_status=%s` に一致しない。保存済み
  `docs/evidence/ts3-body-0x0C2A6016-r43/identity.txt:6` の実際の行は
  `build_id=0x0c2a6016 dsp_build_id=0x0c2a6016 build_id_status=MATCH`。
- 修正 (`scripts/run_loss1d2_rev5_body.sh` + 共有 pure strict identity 分類器
  `scripts/loss1d2_identity_helpers.py`):
  - 完全な build 行 (`build_id=0x<expected> dsp_build_id=0x<expected> build_id_status=MATCH`)
    が 1 行ちょうど存在し、両方の stamp 値が expected (0x0c2a6018) かつ status が MATCH。
  - `dsp_identity=MATCH` が 1 行ちょうど、`IDENTITY_OK=PASS` が 1 行ちょうど、
    `identity_status=0` が 1 行ちょうど。
  - `IDENTITY_OK=FAIL` / `dsp_identity=MISMATCH` / `identity_fail=` / `strict_identity_fail=` /
    `BUILD_ID=UNAVAILABLE` / malformed build 行 / 重複・矛盾・欠落を拒否。CRLF 正規化。
  - runner は classifier の rc 0 かつ `PASS` を要求 (rc 非 0 または PASS 以外は stop 12)。
  - identity / body の command literal、preflight、gate、lock、Phase B guard は rev4 と同一。
- **build / fixture / terminal / budget は不変**: skel `0c426abf…08db`、host
  `251df051…76dc`、stub `04539410…06b1`、parser `eb64128d…1481`、helpers `debe305f…dca4`、
  identity helpers `1532ffe4…c27b`、stamp 0x0C2A6018、schema 0x0C2A501B、mode 56、q=6、12 cases、
  NS 5 steps、入力 aggregate `40c1a1df…f930b`、frozen scaled-normal 予測 12 値、FTZ diagnostic
  12 値、contract counts、total sync 29362、init sync 2、coverage 128、completed iters 5、
  completed cases 12、frozen active SHA `f2981a03…f920`、terminal クラス、予算 (1 gate /
  1 session / 1 identity / 1 body RPC / 0 retry、build なし)。
- **fresh rev5 パス**: evidence `docs/evidence/loss1d2-rev5-body-0x0C2A6018/`、project
  `hexatrain-loss1d2rev5`、private `build/loss1d2-rev5-private`、device dir
  `/data/local/tmp/loss1d2rev5`、Phase B record
  `docs/evidence/loss1d2-rev5-body-0x0C2A6018/PHASE_B.md`、runner
  `scripts/run_loss1d2_rev5_body.sh`。
- **offline 検証**: `test_loss1d2_identity_helpers.py` (archived identity fixture の stamp のみ
  置換 positive、wrong stamp/status/conflict/duplicate/absent negatives、実 Git Bash CLI)、
  `audit_loss1d2_rev5_runner.py` (static + mutation + body stdout protocol: parser は
  `loss1d2_*` 以外の行を無視)、rev4/rev3/rev2/r1 audits、contract/include audits、PC テスト群。

## 保留 (owner return まで)

device/ADB/gate/status/runner 実行、mock 呼び出し、scheduling、build、Phase B PASS、Phase D は
owner の明示 return まで行わない。
