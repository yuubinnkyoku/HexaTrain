# loss-1c capture-7 登録 (Phase A、offline のみ)

2027-01-02 JST。branch `codex/hmx-loss1c-capture7-20270102`、親 `d3ac6fdbe5f8602086cfd7d588ce988e50513219`
(capture-6 登録)。capture-6 は Phase B 静的レビューで BLOCKED
([../loss1c-capture6/PHASE_B_BLOCKED.md](../loss1c-capture6/PHASE_B_BLOCKED.md))。capture-1〜6 の
登録・runner・evidence は保存し置換しない。本登録は capture-7 の Phase A (offline のみ) であり、
device 実行・ADB・gate・status・runner・mock・Phase B PASS は行っていない。

## capture-6 Phase B の blocker と capture-7 の修正

1. **shared below-trusted-anchor device 検査**: `deviceBelowAnchorValid(anchor, root, dest, staging, reason)`
   を追加し、init と publication (finalize) の両方で使用する。device mode では anchor より下の
   component (`no_backup`, root, leaf, staging) のみを検査し、platform alias (anchor より上) は
   許容する。予期しない filesystem error は拒否し (`FS_ERROR`)、ENOENT は適切な箇所
   (no_backup 不在、init 時の root 不在、dest/staging の不在) のみ許容する。device mode と
   固定 approved anchor を保持する。host mode は従来の full ancestry (`hasSymlinkComponent`) を
   維持する。
2. **Kotlin alias 検証**: 先に exact approved anchor (`/data/user/0/com.yuubinnkyoku.phonelm` または
   `/data/data/com.yuubinnkyoku.phonelm`) を検証し、mkdir 前に canonical child が
   `File(canonicalAnchor, "no_backup/loss1c").absolutePath` (lexical) と一致することを要求する。
3. **実 filesystem 回帰テスト** (`host_tests/loss1c_capture_fs_regression_test.cpp`):
   private temporary tree 上で production shared helper `deviceBelowAnchorValid` を直接検証
   (platform alias above anchor accepted、no_backup/root/dangling leaf/staging symlink rejected、
   stale dest/staging rejected、anchor not dir、no_backup absent)。WSL POSIX で symlink ケースを
   実行 (`fs-regression-wsl.txt`)。Windows では symlink 作成不可のため symlink ケースは SKIP
   (`fs-regression-windows.txt`)。host-mode publication の symlink 拒否も検証。
   device-mode `Loss1cCapture::initialize` の approved anchor パスは host で materialise できない
   (WSL は非 root で `/data` を作成不可) ため SKIP (gap、下記)。
4. **数値コード不変** (`nicopedia_muon_optimizer.cpp`, `tiny_language_model_cpu.cpp`,
   `nicopedia_hvx_muon.cpp`, `qnn_runtime_qairt.cpp`, `qnn_transformer_training.cpp` は
   capture-6 と同一 diff なし)。
5. **runner**: capture-6 の安全モデルを維持し、fresh paths。instrumentation 完了チェックは
   post-capture diff より前。gate log は `gate-log.txt`。

## 新規 build (1 build pair) と hash

- build: `gradlew.bat :app:assembleDebug :app:assembleDebugAndroidTest -Pphonelm.enableQnn=true
  -Pqairt.sdkRoot=C:\Qualcomm\AIStack\QAIRT\2.48.40.260702
  -Pqairt.expectedBuildId=2.48.40.260702151143 -Pphonelm.enableHvxMuon=true
  -Phexagon.sdkRoot=C:\Qualcomm\Hexagon_SDK\6.6.0.0 -Pphonelm.hvxQaicLayout=bin --no-daemon`
  → BUILD SUCCESSFUL。QAIRT 2.48.40.260702151143、Hexagon SDK 6.6.0.0 (qaic bin)。
- app APK: `7be487a81ad3c528cd297fe3d36f0d93134a3115114790f4cd8b025e2cd9872b`
- test APK: `3be4dfe5d738afed2be5993fae99da974461562ed458e2623133db2e97ec40ae`
- QNN audit report: `3b2ed1571657df8683a9e27ad94c127e9e9a89997ddc0b02690cc75a4c010abf` (SUCCESS)
- HVX audit report: `45e4b66136c9b0ae2281f0c23902086a9838065de69e35f9e5b44b171cdb5397` (SUCCESS)

## 不変の固定 hash

- `scripts/loss1c_capture_helpers_v2.py` `6070859adcc5692b61d60d33961936cbeb57ce38c56acb926e9238442f20d72e`
- `scripts/validate_loss1c_capture.py` `e0ebc29982c57d30d1fa89b714df481c3fd476d7e5a8bcc3075d9f96471b00cd`
- `scripts/ts3_top_resumed_parser.sh` `9d180edfce8df0aaa1095f31f6b8a7ff1ad05ba4952f060715bfad4f34b3a9db`
- `build/private-data/loss1a/manifest.json` `d212bd257fc28fa08f613942dadf7f997547c045499032fc7b6ca4a39d6764b0`

## fresh paths (capture-7)

- evidence: `docs/evidence/loss1c-capture7/`
- record: `docs/evidence/loss1c-capture7/PHASE_B.md` (`phase_b=PASS` を Phase B で追加)
- gate project: `hexatrain-loss1c-capture7`
- private: `build/loss1c-capture7-private/`
- export: `build/private-data/loss1c-device-c7/<run-uuid>/` (ignored)
- runner: `scripts/run_loss1c_capture7.sh`

## 検証 (offline、runner 実行なし)

- `static-checks.txt`: `static_checks=PASS fails=0`。
- `helper-fixtures.txt`: `helper_v2_fixtures=PASS fails=0` (capture-7 APK hash の実 audit report)。
- `validator-fixtures.txt`: `validator_fixtures=PASS fails=0`。
- `host-test.txt`: `loss1c_capture_host_test=PASS fails=0`。
- `fs-regression-wsl.txt`: `loss1c_capture_fs_regression_test=PASS fails=0` (WSL POSIX、symlink ケース含む)。
- `fs-regression-windows.txt`: `loss1c_capture_fs_regression_test=PASS fails=0` (symlink ケース SKIP)。
- `verify.ps1 -Profile Fast`: PASS。`verify.ps1 -Profile Host`: PASS。
- runner は実行していない (preflight も含む)。device/ADB/gate/status は実行していない。

## gaps

- device-mode `Loss1cCapture::initialize` の approved anchor (`/data/user/0/com.yuubinnkyoku.phonelm`)
  パスは host で materialise できない (Windows には `/data` なし、WSL は非 root で `/data`
  作成不可) ため、device-mode initialize/finalize の fs 回帰ケースは SKIP。共有 helper
  `deviceBelowAnchorValid` は init/publication の両方で production が使用し、private tree 上の
  WSL テストで直接検証済み。Kotlin test は実機で alias 検証を実行する。
- Phase D は未実施。Phase B PASS (`PHASE_B.md`) は未実施。
- `LOSS1C_CAPTURE_SUPPORTED` は contract-only (accuracy claim・数値 band なし)。
- APK、audit report、loss-1a manifest は ignored build 物であり commit しない。
