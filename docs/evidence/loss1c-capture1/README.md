# loss-1c capture-1 登録 (Phase A、offline のみ)

2027-01-02 JST。branch `codex/hmx-loss1c-20270102`、親 `a29d306588791cd0f8966f110c344744f1061399`。
本登録は Phase A (実装・静的検証・offline validator 検証) のみであり、device 実行・ADB・
gate・status・mock runner・PREVALIDATION/PASS・Phase D は行っていない。

## 対象

監査済み APK を **そのまま再利用** する (build なし):
- app APK: `app/build/outputs/apk/debug/app-debug.apk`
  sha256 `63f8b755da439c600dfb3532a8c380429a133646ecef62c7699fe6a7281da7a5`
- test APK: `app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk`
  sha256 `ba234c888bac6359a251be87e4fffc1ae945f0acc94992e3f0e8cf79a416a65e`

QAIRT 2.48.40.260702 / build `2.48.40.260702151143`、Hexagon SDK 6.6.0.0 (qaic bin layout、
sha256 `8ff2f9bf7c706a9826e951ca59225cb24931c3fa6ea2ec55c1e776f951407f6d`)、HVX 有効 QNN debug
build (`-Pphonelm.enableHvxMuon=true -Pphonelm.hvxQaicLayout=bin`)。

## 成果物と固定 hash

| artifact | sha256 |
| --- | --- |
| `scripts/run_loss1c_capture1.sh` | 本 commit で固定 (runner は自身の digest ではなく APK/parser/validator/audit を固定) |
| `scripts/validate_loss1c_capture.py` | `e0ebc29982c57d30d1fa89b714df481c3fd476d7e5a8bcc3075d9f96471b00cd` |
| `scripts/ts3_top_resumed_parser.sh` (monitor parser) | `9d180edfce8df0aaa1095f31f6b8a7ff1ad05ba4952f060715bfad4f34b3a9db` |
| `build/reports/qnn-apk-audit-2.48.txt` | `58af05c262373761f77347d15f42d47d2116a2511faa2614a3eb4e597863a850` |
| `build/reports/hvx-apk-audit.txt` | `240e413ec7da362be5aa405d9a2fd8d42ae8c0b52501fb3856154e97fe63a9f9` |

runner は起動時に APK 2 個・parser・validator・QNN/HVX audit report の sha256 を照合し、
audit report が `status=SUCCESS`・`apk_sha256` / `test_apk_sha256` 一致・
`qairt_build_id=2.48.40.260702151143` であることを確認する (QAIRT audit binding)。

## runner (`scripts/run_loss1c_capture1.sh`) の安全モデル (rev4.3 継承)

- 実 gate は `/d/npu-gate/gate.sh` を子プロセスとして 1 回だけ (`--project
  hexatrain-loss1c-capture1 --min-mem 1`、env override なし)。`gate.sh status` / `mem` は
  呼ばない。
- 内側の全 ADB 呼び出し (cleanup と monitor を含む) は単一の `gadb` ラッパー経由。`gadb` は
  コマンド直前に lock ファイル (`/d/npu-gate/.lock`) の `project` / `pid` / `ownerid` を
  再読込し、`PINNED_PROJECT`、`PINNED_PID="$PPID"`、`PINNED_OWNERID` と不一致なら adb を
  実行せず `lock-lost` マーカーを立てて `exit 70` (finish 内は return 70)。lock 喪失は
  セッション無効 (stop_status=15)、喪失後は端末アクセスなし。
- owner serial dual pin: `ro.serialno` と `ro.boot.serialno` の SHA-256 が
  `9a0a31113f392038ea998ba828c8f430edc672839741c2036ae6b7aae03da443` と一致。
  identity check は 1 回 (単一コマンド: 両 serial + `ro.product.cpu.abi` + `ro.build.version.sdk`)、
  `arm64-v8a`・sdk >= 26 を要求。
- gate 取得前に committed Phase B PASS (`docs/evidence/loss1c-capture1/PHASE_B.md` の
  `phase_b=PASS`、branch `codex/hmx-loss1c-20270102`、runner と record が HEAD と一致) を検証し、
  gate 内でも再検証。one-shot claim token (`.gate-claimed/token`) と single-use session
  (`.session-claimed`)。
- active run fail closed **install の前**: `ps -A -o NAME`、`pidof com.yuubinnkyoku.phonelm` /
  `pidof com.yuubinnkyoku.phonelm.test`、`dumpsys activity services com.yuubinnkyoku.phonelm`、
  top activity、`run-as com.yuubinnkyoku.phonelm cat files/headless/status.json` の
  STARTING/RUNNING。
- install は標準 `adb install -r -t` のみ (idle 確認後)。uninstall / force-stop / pm clear /
  pm disable / settings put / downgrade / UI 前面化は行わない。instrumentation 前に
  `pm path` + `sha256sum` で installed APK hash を検証。
- instrumentation は 1 回のみ、exact class#method
  `com.yuubinnkyoku.phonelm.Loss1cHeadlessCaptureTest#fixedSyntheticQnnHtpBackwardToHvx8WorkerCapture`
  を `com.yuubinnkyoku.phonelm.test/androidx.test.runner.AndroidJUnitRunner` で実行 (retry 0)。
- monitor: first sample の start を anchor に 2 秒 cadence、stop flag (kill なし)、max gap 3 秒、
  focus takeover 0、start/end の被覆、全 sample が OK。raw dumpsys は private のみ。
- capture 検出: instrumentation 前後の `run-as com.yuubinnkyoku.phonelm ls -1 no_backup/loss1c`
  の diff で新規 UUID がちょうど 1 個。export は `exec-out` で `manifest.json` と固定 60 ファイル
  のみを ignored な `build/private-data/loss1c-device/<uuid>/` へ binary-safe に取り出す。
  unsafe path / stale / duplicate は拒否。
- 完了確認: `am instrument -w -r` の出力で class/method 各 1 回、`OK (1 test)` 1 回、
  `FAILURES!!!` 0、`INSTRUMENTATION_FAILED` 0、`INSTRUMENTATION_CODE: -1` 1 回、rc 0。
- 検証: `python scripts/validate_loss1c_capture.py --capture-dir ... --loss1a-manifest
  build/private-data/loss1a/manifest.json --report ...` (contract-only)。terminal は
  `LOSS1C_CAPTURE_SUPPORTED` / `LOSS1C_CAPTURE_CONTRACT_FAILED`、infrastructure は `BLOCKED`。
- 全失敗経路で sanitized stop evidence (`run_utc.txt` の `stop_status`、`ownership.txt`) を書く。

## コマンド (実行は Phase B PASS 後・承認時のみ)

```
bash scripts/run_loss1c_capture1.sh > docs/evidence/loss1c-capture1/session.txt 2>&1
```

## validator 検証 (offline、isolated synthetic fixtures のみ)

`scripts/test_validate_loss1c_capture.py` は loss-1a manifest から合成 capture を作り、
positive + negative (schema, host_only/qnn_evidence flags, 1 bad example of 8, HVX fallback/worker,
sha256 mismatch, NaN, zero gradient, step continuity, initial W mismatch, unsafe path,
tensor count, failed step, missing dir / missing loss1a / bad JSON = BLOCKED) を検証する。
runner / ADB は呼ばない。結果は [validator-fixtures.txt](validator-fixtures.txt) (`PASS fails=0`)。
静的チェックは [static-checks.txt](static-checks.txt) (`PASS fails=0`)、`bash -n` 成功。

## gaps

- device 実行 (Phase D) は未実施。gate 取得・install・instrumentation・capture export・
  validator 実行の実機結果はない。
- 独立 Phase B 検証 (`PHASE_B.md` の `phase_b=PASS`) は未実施 (本登録は Phase A のみ)。
  runner は Phase B PASS が commit されるまで gate 取得前に fail closed する。
- `LOSS1C_CAPTURE_SUPPORTED` は contract-only であり、accuracy claim・数値 acceptance band
  ではない。capture 後の独立 replay は別工程。
- audit report (`build/reports/*.txt`) と APK は ignored build 物であり commit しない。
  runner はこれらの sha256 を固定して実行時に照合する。
