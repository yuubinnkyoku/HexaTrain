# loss-1c capture-6 登録 (Phase A、offline のみ)

2027-01-02 JST。branch `codex/hmx-loss1c-capture6-20270102`、親 `ed0c5f11eaadba46c7e1f0660e97aaffa3fd2cbc`
(capture-5 Phase E 記録)。capture-5 は Phase E で BLOCKED
([../loss1c-capture5/PHASE_E.md](../loss1c-capture5/PHASE_E.md))。capture-1〜5 の登録・runner・
evidence は保存し置換しない。本登録は capture-6 の Phase A (offline のみ) であり、device 実行・
ADB・gate・status・runner・mock・Phase B PASS は行っていない。

## 予算 (新規、user 承認)

capture-6 は新規予算: 1 build pair (QNN debug + androidTest APK)、1 gate、1 session、1 body、
retry 0。

## capture-5 Phase E の blocker と capture-6 の修正

capture-5 Phase D は native capture が `OUTPUT_PATH_REJECTED` で失敗した。原因の候補は
`/data/user/0` の platform alias (未確定) で、旧実装は root path の全 component の symlink を
検査していたため alias で拒否されうる。

capture-6 の変更:

- **trusted anchor**: canonical app-private `dataDir` を anchor とし、承認済み package root
  のみを許可 (`/data/user/0/com.yuubinnkyoku.phonelm` または `/data/data/com.yuubinnkyoku.phonelm`、
  完全一致、trailing slash なし)。child は固定の `no_backup/loss1c`。
- **symlink 検査の範囲**: anchor より下の component (`no_backup`, root, destination, staging)
  の symlink を拒否。anchor より上の component (platform alias) は検査しない。traversal は拒否。
  任意 caller path は不可 (anchor + 固定 child)。
- **canonical fixed root を commit まで一貫使用** (`root_`, `dest_`)。
- **mkdir 前の検証**: test 側で `root.canonicalPath == File(dataDir, "no_backup/loss1c").canonicalPath`
  を `TEST_ALIAS_MISMATCH` として検証してから mkdir。
- **sanitized per-check reason codes (path leakage なし)**: `MARKER_MISMATCH`,
  `OUTPUT_NAME_INVALID`, `UUID_INVALID`, `TRAVERSAL`, `ANCHOR_NOT_APPROVED`,
  `ANCHOR_NOT_DIRECTORY`, `HOST_ROOT_MISMATCH`, `HOST_ROOT_ABSOLUTE`, `SYMLINK_NO_BACKUP`,
  `SYMLINK_ROOT`, `SYMLINK_DEST`, `STALE_DEST`, `DEST_NOT_UNDER_ANCHOR`,
  `TEST_ALIAS_MISMATCH`, `JNI_NULL_ARG`。device mode の outputName は `run-<uuid>` 必須。
- **数値コードは不変** (optimizer/QNN/HVX の数値経路は変更なし)。
- **runner**: capture-5 の安全モデルを維持し、fresh paths。instrumentation 完了チェックを
  post-capture diff より前に移動し、instrumentation 失敗を空 capture (`NEW_COUNT_0`) より先に
  報告する。gate log は `gate-log.txt` (tracked `*.log` 禁止のため)。
- **runner の WT/helper/validator**: capture-5 の `WT="$(pwd -W)"` drive-form 検証、
  `HELPERS`/`VALIDATOR` の Windows-form パスを維持。

## 新規 build (1 build pair) と hash

- build: `gradlew.bat :app:assembleDebug :app:assembleDebugAndroidTest -Pphonelm.enableQnn=true
  -Pqairt.sdkRoot=C:\Qualcomm\AIStack\QAIRT\2.48.40.260702
  -Pqairt.expectedBuildId=2.48.40.260702151143 -Pphonelm.enableHvxMuon=true
  -Phexagon.sdkRoot=C:\Qualcomm\Hexagon_SDK\6.6.0.0 -Pphonelm.hvxQaicLayout=bin --no-daemon`
  → BUILD SUCCESSFUL。QAIRT 2.48.40.260702151143、Hexagon SDK 6.6.0.0 (qaic bin)。
- app APK: `a10129bd7924307096b67df415655e1bd3166fbd67ce9edbff99f167091fc243`
- test APK: `37ab0d20f27bc61355108241448b270a715eefeb3099b9c18c33814cf1f9a4f7`
- QNN audit report: `014310415f6de47c14164f455a7d32388be2055d763541f4b6d1d4ae60f806ab` (SUCCESS)
- HVX audit report: `ebdc296520e6ff66d0541d0a6fb697064fddc1ca02d19f314d182668569b25c6` (SUCCESS)

## 不変の固定 hash

- `scripts/loss1c_capture_helpers_v2.py` `6070859adcc5692b61d60d33961936cbeb57ce38c56acb926e9238442f20d72e`
- `scripts/validate_loss1c_capture.py` `e0ebc29982c57d30d1fa89b714df481c3fd476d7e5a8bcc3075d9f96471b00cd`
- `scripts/ts3_top_resumed_parser.sh` `9d180edfce8df0aaa1095f31f6b8a7ff1ad05ba4952f060715bfad4f34b3a9db`
- `build/private-data/loss1a/manifest.json` `d212bd257fc28fa08f613942dadf7f997547c045499032fc7b6ca4a39d6764b0`

## fresh paths (capture-6)

- evidence: `docs/evidence/loss1c-capture6/`
- record: `docs/evidence/loss1c-capture6/PHASE_B.md` (`phase_b=PASS` を Phase B で追加)
- gate project: `hexatrain-loss1c-capture6`
- private: `build/loss1c-capture6-private/`
- export: `build/private-data/loss1c-device-c6/<run-uuid>/` (ignored)
- runner: `scripts/run_loss1c_capture6.sh`

## 検証 (offline、runner 実行なし)

- `static-checks.txt`: `static_checks=PASS fails=0` (capture-6 runner/native/test、`bash -n`、hash)。
- `helper-fixtures.txt`: `helper_v2_fixtures=PASS fails=0` (新 APK hash の実 audit report を含む)。
- `validator-fixtures.txt`: `validator_fixtures=PASS fails=0`。
- `host-test.txt`: `loss1c_capture_host_test=PASS fails=0` (anchor/UUID/traversal/symlink/
  stale dest/host behavior の reason code 検証を含む)。
- `verify.ps1 -Profile Fast`: PASS。`verify.ps1 -Profile Host`: PASS。
- runner は実行していない (preflight も含む)。device/ADB/gate/status は実行していない。

## gaps

- Phase D は未実施。Phase B PASS (`PHASE_B.md`) は未実施。runner は Phase B PASS が commit される
  まで gate 取得前に fail closed する。
- `LOSS1C_CAPTURE_SUPPORTED` は contract-only (accuracy claim・数値 band なし)。
- APK、audit report、loss-1a manifest は ignored build 物であり commit しない。
