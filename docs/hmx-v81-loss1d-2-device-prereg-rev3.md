# loss1d-2 rev3 事前登録 (FROZEN, runner-only fix): HMX B3/R2 NS5 replay (12 frozen inputs, mode 56)

2027-01-02 JST。**rev3 = runner-only fix。r1/rev2 の retry ではない**。branch
`codex/hmx-loss1d-2-20270102` (親 `85e9bc9`)。r1 の prereg/runner/evidence (BUILD_STOP) と rev2 の
prereg/runner/evidence (PHASE_B_BLOCKED 含む) は保存し置換しない。

## rev3 の内容 (runner-only)

- rev2 (`85e9bc9`) は独立 Phase B BLOCKED
  ([PHASE_B_BLOCKED](evidence/loss1d2-rev2-body-0x0C2A6018/PHASE_B_BLOCKED.md)): `REPORT_PARSER` が
  POSIX 形式の `SCRIPT_DIR` (`/d/...`) を使い、`MSYS_NO_PATHCONV=1` の Windows `python` が
  `D:\d\...` を開けず report 解析に失敗。
- 修正 (`scripts/run_loss1d2_rev3_body.sh`):
  - `WT` は repo root の Windows drive 形式 (`pwd -W`、capture5 同様 POSIX fallback なし、
    drive 形式でなければ stop)。
  - `REPORT_PARSER="$WT/scripts/loss1d2_parse_report.py"` (drive path)。
  - 他の Python 引数は無し (`python "$REPORT_PARSER" "$F"` のみ; `$F` は `$EVID` 由来で
    `$WT/...` drive path)。
  - active-run fail-closed を強化: `ps -A` (phonelm/hexatrain_hmx 検出)、`pidof` (rc 0+pid は
    ACTIVE、rc 1 空は ABSENT、その他 UNKNOWN → stop)、`dumpsys activity services` (ServiceRecord
    ありは stop、認識不能/エラーは stop)。gate identity / hashes / timing / exact guards は不変。
- **build / fixture / terminal / budget は不変**: 同じ pinned Mode56 skel
  `build/d8skel/loss1d2-body-r1.so` (`0c426abf…08db`)、host
  `build/n1host/loss1d2-rev2/hexatrain_hmx_acc_residual_test` (`251df051…76dc`)、stub
  (`04539410…06b1`)、parser (`eb64128d…1481`)、stamp 0x0C2A6018、schema 0x0C2A501B、mode 56、
  q=6、12 cases、NS 5 steps、入力 aggregate `40c1a1df…f930b`、frozen scaled-normal 予測 12 値、
  FTZ diagnostic 12 値、contract counts、total sync 29362、init sync 2、coverage 128、completed
  iters 5、completed cases 12、frozen active SHA `f2981a03…f920`、terminal クラス、予算
  (1 gate / 1 session / 1 identity / 1 body RPC / 0 retry、build なし)。
- **fresh rev3 パス**: evidence `docs/evidence/loss1d2-rev3-body-0x0C2A6018/`、project
  `hexatrain-loss1d2rev3`、private `build/loss1d2-rev3-private`、device dir
  `/data/local/tmp/loss1d2rev3`、Phase B record
  `docs/evidence/loss1d2-rev3-body-0x0C2A6018/PHASE_B.md`、runner
  `scripts/run_loss1d2_rev3_body.sh`。
- **offline 検証**: 実 Git Bash `MSYS_NO_PATHCONV=1` で production pure CLI を positive /
  out-of-band / contract-fail report に対して実行 (drive path で成功、旧 POSIX path は失敗を再現)。
  `audit_loss1d2_rev3_runner.py` (path mutation 含む)、include/contract/r1/rev2 audits、PC テスト群。

## 保留 (owner return まで)

device/ADB/gate/status/runner 実行、scheduling、build、Phase B PASS、Phase D は owner の明示
return まで行わない。
