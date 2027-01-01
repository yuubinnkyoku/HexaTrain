# loss-1c Phase A: dedicated headless fixed synthetic QNN HTP backward -> HVX 8-worker capture

2027-01-02 JST。branch `codex/hmx-loss1c-20270102` (親 `270f1f9`)。**Phase A のみ** (実装・
host テスト・offline build/audit)。device runner の起動、Phase B、device 実行は行っていない。

## 目的

loss-1a の合成 fixture (headwise_g1_sigmoid, seed 1 initializer, LCG x0=20270102, 2 batch × 8,
effective LR 0.005/0.0022, momentum 0.95, NS5, Nesterov, 初期 momentum/Adam ゼロ) を、
**dedicated headless Android debug/instrumentation-only** エントリから QNN HTP backward →
production HVX 8-worker Original Muon + Aux Adam 境界で実行し、layer 9 の 6 SSOT Muon 行列の
60 role capture を取る。通常 training には hook を持たない。

## 構成

- **`app/src/main/cpp/nicopedia_loss1c_capture.h`** — `Loss1cCapture` (explicit per-run
  observer, singleton なし)。honest schema `loss1c.headless_capture.v1`、`host_only=false`、
  `qnn_evidence=true`、`synthetic_only=true`。各 step に:
  - boundary/publication status (`ok`, `published`, `failed`, `capture_failed`,
    `rpc_status`, `fallback`, `output_finite`, `update_error`, `health_ok`,
    `candidate_valid`, `post_state_recorded`)。
  - QNN status: `prepared`, `executed`, `app_read_validated`, `input_finite`,
    `target_finite`, `parameters_finite`, `example_count`, per-example
    `example_loss_finite` / `example_gradient_finite` / `example_output_finite`,
    `batch_loss_finite`, `batch_gradient_finite`, `updated_state_finite`, `backend`。
  - HVX status: `rpc_status`, `fallback`, `output_finite`, `kernel_status`,
    `worker_count`, `worker_count_dim`, `ns_steps`, `worker_identity_ok`, `ok`。
  - provenance: model, seed, initializer, stream, batches, batch_size, tokens, effective LR,
    momentum, nesterov, ns_steps, note。
  - 60 tensor の role/hash (loss-1b の `TensorRecord` 再利用)。
- **`app/src/main/cpp/qnn/nicopedia_loss1c_headless.h/.cpp`** — `runHeadlessCapture(root,
  name)`。QNN HTP runtime で `prepareTinyTransformerTraining(... 19, 2, HEADWISE_G1_SIGMOID)`
  (generalized へディスパッチ)、各 example を `executeTinyTransformerTraining` で実行して
  loss/gradient を有限性チェックし 1/8 加重で集計。`nicopedia_muon_boundary::runStep` に
  HVX dispatch (`nicopedia_hvx_muon::update`) を渡し、`Loss1cCapture` を observer として
  layer-9 60 role を捕捉。QNN 実行失敗 / batch 非有限は early failure として記録し publish
  しない。成功した全 step と manifest のみを出力する。
- **`app/src/main/cpp/native_bridge.cpp`** — JNI `nativeRunLoss1cHeadlessCapture(outputRoot,
  outputName)`。`gRunning` ガード、`RunningGuard`、`beginNativeCall` を使用。JNI exception は
  失敗レポートを返す。
- **`app/src/main/java/com/yuubinnkyoku/phonelm/NativeBridge.kt`** — 宣言追加。
- **`app/src/androidTest/java/com/yuubinnkyoku/phonelm/Loss1cHeadlessCaptureTest.kt`** —
  唯一の呼び出し元 (instrumentation)。`noBackupFilesDir/loss1c` + fresh `run-<UUID>` を渡し、
  成功時は schema/flags/60 tensor/qnn/hvx/published を検証、失敗時は manifest 非存在と
  honest failure を検証。QNN 無効 build では `FAILED` を honest に受け入れる。
- **`app/src/main/cpp/CMakeLists.txt`** — `qnn/nicopedia_loss1c_headless.cpp` を追加。
- **`app/src/main/cpp/nicopedia_hvx_muon.h/.cpp`** — `Result` に kernel metadata
  (`kernelStatus`, `workerCount`, `workerCountDim`, `nsSteps`) を露出 (worker identity 検証用)。
- **`app/src/main/cpp/nicopedia_muon_capture_adapter.h`** — loss-1b adapter の残修正:
  observer-only の post 検証失敗で `s.published=false` を上書きしないよう `captureFailed`
  を分離 (publication status は真のまま、manifest に `capture_failed` と
  `post_state_recorded=false`)。loss-1b test を更新 (invalid-post は candidate 検証で failed、
  capture_failed の直接テスト追加)。
- **`host_tests/loss1c_capture_host_test.cpp`** — host test (CPU dispatch で boundary 経由)。
  path 検証 (marker, host fixed root, traversal, slash, Android absolute sandbox root の
  loss1c/loss1c-capture 限定と `..` 拒否)、60 tensor、schema/flags/QNN/HVX/provenance、
  loss-1a manifest との 60 digest 一致、reuse 拒否、capture_failed の分離。

## 安全条件

- 通常 training (`qnn_transformer_training.cpp`) は未変更で capture adapter を参照しない。
- 出力は fresh な private sandbox root のみ (Android: `noBackupFilesDir/loss1c`、host:
  `build/private-data/loss1c`)。絶対パス・traversal・symlink・再利用 destination を拒否。
- staging は exclusive `create_directory` 予約、既存 staging 拒否、owned file のみ掃除。
- 実 corpus を読まない (固定 LCG 合成 token のみ)。private data / 絶対 local path / binary は
  commit しない。
- 失敗・非有限・QNN 失敗では manifest を publish しない (bad capture を publish しない)。

## 検証 (offline)

- `loss1c_capture_host_test=PASS fails=0` (26 checks)。
- `loss1b_capture_adapter_test=PASS fails=0` (89 PASS + 1 SKIP、symlink 事前作成時 90 PASS)。
- `scripts/loss1a_replay.py` を loss1c manifest に対して実行可能 (schema は異なるが tensor
  構造は同一; loss-1a manifest との 60 digest 一致を host test で確認)。
- QAIRT/NDK はファイル読み取りで確認済み: `C:\Qualcomm\AIStack\QAIRT\2.48.40.260702`
  (`QNN_SDK_BUILD_ID "v2.48.40.260702151143"` は `scripts/qairt_version.ps1` の固定値と一致)、
  NDK `26.2.11394342` (r26c)。
- `verify.ps1 -Profile Fast`: PASS (463.9s)。
- `verify.ps1 -Profile Qnn -QairtSdkRoot C:\Qualcomm\AIStack\QAIRT\2.48.40.260702 -ExpectedBuildId 2.48.40.260702151143`:
  - `qairt-check` PASS (root honored, build ID match, QAIRT_INVENTORY_INCOMPLETE advisory)。
  - `host-tests` PASS (QNN-independent host contracts)。
  - `assemble-debug-qnn` **FAIL** — この sibling worktree に pinned MNN source (`third_party/MNN`) が
    存在しない (`CMakeLists.txt:109` "Pinned MNN source is missing ... Run scripts/fetch_mnn.ps1")。
  - `apk-audit` **FAIL** (APK 未生成のため)。
  - 規則 "one registered build set only; no SDK changes/fallback or rebuild if failure" により
    MNN fetch・再ビルドは行っていない。QNN-enabled APK のビルドと APK audit は未達 (BLOCKED:
    sibling worktree に MNN がない)。Android profile の assembleDebug/assembleDebugAndroidTest も
    同じ MNN 不在でビルド不可のため未実行。Kotlin/Native のコンパイル確認は未実施 (QNN build
    失敗で停止)。
- **未実施 / gap**: device 実行、device runner 登録、Phase B PASS、実機 capture の実測値。
  QNN build は Qnn profile で 1 回だけ実行する (SDK 変更/fallback/失敗時再ビルドなし)。

## 次の separately reviewed gated runner の設計 (device 未実行)

- 別ブランチ/別 review で、登録済み runner (`scripts/run_qnn_headless_tests.ps1` 相当) に
  `loss1c-capture` スイートを追加し、`instrumentation` で `Loss1cHeadlessCaptureTest` のみ
  を実行 (Tier 2 BACKGROUND_CORRECTNESS、device gate/排他 gate 経由、ADB は runner のみ)。
- runner は (1) 固定 QAIRT root/build id を明示、(2) device の active run 不在を確認、
  (3) `am instrument` で対象 test を起動、(4) app private sandbox から manifest を取得
  (`run-as` ではなく instrumentation の report / logcat 経由)、(5) manifest の schema/flags/
  provenance/60 tensor hash を host 側で検証、(6) 失敗時は manifest 非存在を確認。
- Phase B (数値 terminal / loss-1a との比較) は別 review。device 実行は行っていない。
