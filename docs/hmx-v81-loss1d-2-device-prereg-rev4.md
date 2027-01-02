# loss1d-2 rev4 事前登録 (FROZEN, runner-only fix): HMX B3/R2 NS5 replay (12 frozen inputs, mode 56)

2027-01-02 JST。**rev4 = runner-only fix。r1/rev2/rev3 の retry ではない**。branch
`codex/hmx-loss1d-2-20270102` (親 `d75fd2d`)。r1 (BUILD_STOP)、rev2 (PHASE_B_BLOCKED)、rev3
(PHASE_B_BLOCKED) の prereg/runner/evidence は保存し置換しない。

## rev4 の内容 (runner-only)

- rev3 (`d75fd2d`) は独立 Phase B BLOCKED
  ([PHASE_B_BLOCKED](evidence/loss1d2-rev3-body-0x0C2A6018/PHASE_B_BLOCKED.md)): active-state
  fail-open。`ACTIVITY MANAGER SERVICES\nPermission Denial: dump failed` が header チェックを通過、
  `Services:` substring 単独も受理、重複・矛盾 `PIDOF_RC` が `head -n 1` で受理。
- 修正 (`scripts/run_loss1d2_rev4_body.sh` + 共有 pure 分類器
  `scripts/loss1d2_active_helpers.py`):
  - pidof: 単一の exact `PIDOF_RC=<n>` frame のみ。rc 1 かつ pid 無し → ABSENT。rc 0 + pid →
    ACTIVE (stop)。重複/矛盾 rc、rc1+pids、余分テキスト、timeout、空 → UNKNOWN (stop)。
  - services: 行頭アンカーの `ACTIVITY MANAGER SERVICES` header 必須。Permission Denial /
    Error / Exception / Unknown / Unable to / Can't find service / timeout / truncation を拒否。
    ServiceRecord/packageName → ACTIVE (stop)。認識 header で record 無し → CLEAR。その他 UNKNOWN。
  - procs: exact `init` 必須、phonelm/hexatrain_hmx 検出 → ACTIVE、空/不明 → UNKNOWN。
  - `chmod 755 ... || finish 11` (rc 必須)。
  - identity 成功出力は exact unique: `IDENTITY_OK=PASS` が 1 行ちょうど、
    `build_id_status=MATCH` が 1 行ちょうど。
  - preflight / identity / body の command literal は rev3 と同一 (静的 audit で検証)。
- **build / fixture / terminal / budget は不変**: 同じ pinned Mode56 skel
  `build/d8skel/loss1d2-body-r1.so` (`0c426abf…08db`)、host
  `build/n1host/loss1d2-rev2/hexatrain_hmx_acc_residual_test` (`251df051…76dc`)、stub
  (`04539410…06b1`)、parser (`eb64128d…1481`)、helpers (`debe305f…dca4`)、stamp 0x0C2A6018、
  schema 0x0C2A501B、mode 56、q=6、12 cases、NS 5 steps、入力 aggregate `40c1a1df…f930b`、
  frozen scaled-normal 予測 12 値、FTZ diagnostic 12 値、contract counts、total sync 29362、
  init sync 2、coverage 128、completed iters 5、completed cases 12、frozen active SHA
  `f2981a03…f920`、terminal クラス、予算 (1 gate / 1 session / 1 identity / 1 body RPC / 0 retry、
  build なし)。
- **fresh rev4 パス**: evidence `docs/evidence/loss1d2-rev4-body-0x0C2A6018/`、project
  `hexatrain-loss1d2rev4`、private `build/loss1d2-rev4-private`、device dir
  `/data/local/tmp/loss1d2rev4`、Phase B record
  `docs/evidence/loss1d2-rev4-body-0x0C2A6018/PHASE_B.md`、runner
  `scripts/run_loss1d2_rev4_body.sh`。
- **offline 検証**: `test_loss1d2_active_helpers.py` (rev3 BLOCKED ケース含む pure 関数テスト)、
  `audit_loss1d2_rev4_runner.py` (command literal、runner mutation、pure-function negatives)、
  rev3/rev2/r1 audits、contract/include audits、PC テスト群。

## 保留 (owner return まで)

device/ADB/gate/status/runner 実行、mock 呼び出し、scheduling、build、Phase B PASS、Phase D は
owner の明示 return まで行わない。
