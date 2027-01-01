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

## rev2 (7465152 の review 対応)

- **per-example 検証**: QNN `executed` / `appReadValidated` は 8 example すべてが個別に成功した
  場合のみ true。1 example でも execute 失敗・APP_READ 未検証・required output のサイズ不一致・
  nonfinite・gradient registry 不一致・loss 非有限なら、その example で停止し (最初の失敗で
  停止)、accumulation も optimizer dispatch も行わない。required outputs: `logits` (T*V),
  `output` (T*D), `probabilities` (T*V), `dLogits` (T*V), `dOutput` (T*D),
  `layerInputGradients` (L × T*D), `attentionGates` (L × T*H) を diagnosticOutputs=true /
  FULL / NONE taps の下で検証。
- **bad step 後に継続しない**: いずれかの step が失敗したら即座に失敗レポートを返し、finalize も
  publication も行わない。
- **finalize の強制**: ちょうど 2 valid step、ちょうど 60 tensor (6 行列 × 5 role)、
  全 step が ok/published/!failed/!capture_failed、QNN 8 example 全て finite、
  HVX rpc_status=0 / !fallback / output_finite / kernel_status=0 / worker_count=8 /
  worker_count_dim=8 / ns_steps=5 / worker_identity_ok / ok を要求。HVX identity と NS5 は
  publication 前に dispatch で検証し、不正なら early failure として publish しない。
  `steps().size()-1` の underflow を避けるため step 記録の存在と step 番号を確認。
- **updated state の 4 状態**: parameters / momentum / adamM / adamV の全 finite を step ごとに
  検証 (`updated_state_finite`)。
- **provenance の分離**: `Loss1cCapture::finalize(note, EvidenceMode)` を導入。host fake test は
  `kHostFake` で `host_only=true`, `qnn_evidence=false`, `qnn_comparison=false` を出力し、
  QNN evidence や実比較を主張しない。device driver のみ `kDeviceQnn` で
  `host_only=false`, `qnn_evidence=true`, `qnn_comparison=true` を出力する (成功時のみ)。
- **debug build 限定**: `native_bridge.cpp` の JNI entry と `nicopedia_loss1c_headless.cpp` の
  `runHeadlessCapture` は `#if defined(NDEBUG)` で失敗レポートを返し、release build に
  capture path を持たない。出力 root は device では
  `/data/user/0/com.yuubinnkyoku.phonelm/` または `/data/data/com.yuubinnkyoku.phonelm/` 配下の
  `loss1c`/`loss1c-capture` のみ (caller-chosen の任意 root を拒否)。
- **instrumentation test**: `status=SUCCESS` でない/FAILED/manifest 不在なら失敗。manifest JSON を
  parse し schema/flags/adapter/2 steps/各 step の status・qnn (8 example 全て finite,
  updated_state_finite, backend)・hvx (rpc_status, fallback, worker_count=8, worker_count_dim=8,
  ns_steps=5, worker_identity_ok, ok)・60 tensor を検証。
- **host negative tests 追加**: 1 bad example of 8、failed step、invalid flags
  (app_read / worker_identity / ns_steps)、capture_failed で finalize 拒否・出力なしを確認。
- **MNN 復元**: sibling の ignored な `third_party/MNN` を `git clone --no-hardlinks --no-checkout`
  (`../PhoneLM/third_party/MNN` から) し、新 clone のみ detached
  `c35f14f3ab5cb65094863b9a0e888370b027a670` で checkout。clean・ignored・元 repo 未変更を確認。

## 安全条件

- 通常 training (`qnn_transformer_training.cpp`) は未変更で capture adapter を参照しない。
- 出力は fresh な private sandbox root のみ (Android: `noBackupFilesDir/loss1c`、host:
  `build/private-data/loss1c`)。絶対パス・traversal・symlink・再利用 destination を拒否。
- staging は exclusive `create_directory` 予約、既存 staging 拒否、owned file のみ掃除。
- 実 corpus を読まない (固定 LCG 合成 token のみ)。private data / 絶対 local path / binary は
  commit しない。
- 失敗・非有限・QNN 失敗では manifest を publish しない (bad capture を publish しない)。

## rev3 (HVX 有効 debug build と監査)

- **Hexagon QAIC layout opt-in** (`app/build.gradle.kts`): `phonelm.hvxQaicLayout` を追加。
  既定は `WinNT` (従来どおり)、`bin` は同じ canonical Hexagon SDK の
  `ipc/fastrpc/qaic/bin/qaic.exe` を明示選択する opt-in。layout 間の fallback はしない。
  `bin` 選択時は qaic.exe の SHA-256 を `phonelm.hvxQaicExpectedSha256` (既定:
  `8ff2f9bf7c706a9826e951ca59225cb24931c3fa6ea2ec55c1e776f951407f6d`) と照合し、一致しなければ失敗。
  Gradle task の inputs に `hexagonSdkRoot`, `hvxQaicLayout`, `hvxQaicExpectedSha256`,
  `qaic.exe` と `hexagon-clang.exe` のファイルを追加し、生成 `hvx.properties` に
  `qaicLayout`, `qaicSha256`, `clangSha256` を記録。SDK は変更していない。
- **functional IDL 生成確認**: `:app:generateHvxMuonRpc` (enableQnn=true, enableHvxMuon=true,
  layout=bin) → BUILD SUCCESSFUL。qaic layout=bin, sha256 一致、clang sha256
  `039c2fc1840b06a3601fa63972d86d1b575d7a1afeae2f3504a1843df147c047`。生成:
  `hexatrain_hvx_probe_stub.c` (16029 B), `hexatrain_hvx_probe.h` (7558 B),
  `hexatrain_hvx_probe_skel.c` (19295 B), `libhexatrain_hvx_probe_skel.so` (57000 B, ELF32
  e_machine 0xa4, DT_NEEDED なし), `hvx.properties`。
- **HVX 有効ビルド** (1 build set): `:app:assembleDebug :app:assembleDebugAndroidTest` +
  `-Pphonelm.enableQnn=true -Pqairt.sdkRoot=C:\Qualcomm\AIStack\QAIRT\2.48.40.260702
  -Pqairt.expectedBuildId=2.48.40.260702151143 -Pphonelm.enableHvxMuon=true
  -Phexagon.sdkRoot=C:\Qualcomm\Hexagon_SDK\6.6.0.0 -Pphonelm.hvxQaicLayout=bin --no-daemon`
  → BUILD SUCCESSFUL (10m17s)。
  - `app-debug.apk` sha256 `63f8b755da439c600dfb3532a8c380429a133646ecef62c7699fe6a7281da7a5`
    (旧 QNN のみ APK `308b858cb63a9d4276a7c02d2daa5069a47872bf29f5ce1fb93f0ed04a39236b` は
    rev2 の記録として保持)。
  - `app-debug-androidTest.apk` sha256 `ba234c888bac6359a251be87e4fffc1ae945f0acc94992e3f0e8cf79a416a65e`。
  - APK 内容: QNN libs + `assets/qnn/libQnnHtpV81Skel.so` + `assets/qnn/qairt.properties` +
    `assets/hvx/libhexatrain_hvx_probe_skel.so` + `assets/hvx/hvx.properties` +
    `lib/arm64-v8a/libphonelm_native.so`。native lib の NEEDED に `libcdsprpc.so`、
    `hexatrain_hvx_probe_open/run` stub symbol、`nativeRunLoss1cHeadlessCapture` JNI、
    QNN `QnnInterface_getProviders` を含み、`LOSS1C_HEADLESS_DEBUG_ONLY` ガード文字列は
    含まない (debug build, `-g`, NDEBUG なし, `.debug_info` あり)。
- **QNN APK audit**: `audit_qnn_apk.ps1` → `status=SUCCESS` (QNN libs/skel の hash 一致)。
- **HVX APK audit** (`scripts/audit_hvx_apk.ps1`, 新規): `status=SUCCESS`。
  `hvx.properties` identity (v81/8/keller_original_64560829_fp32)、`qaicLayout=bin`、
  `qaicSha256` pin 一致、skel hash 一致、skel ELF (ELF32, e_type=3, e_machine=0xa4,
  DT_NEEDED なし)、native lib の `libcdsprpc.so` NEEDED + HVX stub link + loss1c JNI +
  debug route (guard 文字列なし)、host SDK path 不在、test APK に
  `Loss1cHeadlessCaptureTest` を含むことを確認。
- **DSP asset 配置の確認**: dedicated test は loss1c JNI の前に `QnnEnvironment.prepare(context)`
  を呼ぶ (QNN V81 skel と HVX 8-worker skel を app-private `filesDir/qnn-dsp/<buildId>/` に
  抽出し `ADSP_LIBRARY_PATH` と `PHONELM_QNN_SKEL_DIR` を設定)。通常の HVX 経路
  (`HeadlessDeviceTestRunner` も同様) と同じ setup。これが無いと HTP runtime が DSP skel を
  見つけられない。
- **gradient shape 要件**: generalized graph の gradient registry は parameter registry と
  同じ順序・dimension (graph builder が検証) で、gated headwise_g1 では
  `dattention_gate_weight` も APP_READ gradient として含まれる。driver は
  `boundary::candidateStateValid(state.parameters, outputs.gradients)` で registry identity と
  finite を検証するため一致する。

## 検証 (offline)

- `loss1c_capture_host_test=PASS fails=0` (36 checks: path 検証、60 tensor、host-fake provenance、
  1 bad example of 8、failed step、invalid flags (app_read / worker_identity / ns_steps)、
  capture_failed で finalize 拒否・出力なし)。
- `loss1b_capture_adapter_test=PASS fails=0` (89 PASS + 1 SKIP)。
- `scripts/loss1a_replay.py` を loss1c manifest に対して実行可能 (schema は異なるが tensor
  構造は同一; loss-1a manifest との 60 digest 一致を host test で確認)。
- **MNN 復元**: sibling の ignored な `third_party/MNN` を `../PhoneLM/third_party/MNN` から
  `git clone --no-hardlinks --no-checkout` し、新 clone のみ detached
  `c35f14f3ab5cb65094863b9a0e888370b027a670` で checkout。clean・ignored・元 repo 未変更。
- **ビルド依存確認**: QAIRT `C:\Qualcomm\AIStack\QAIRT\2.48.40.260702`
  (`QNN_SDK_BUILD_ID "v2.48.40.260702151143"`)、NDK `26.2.11394342` (r26c) はファイル上存在。
  Hexagon SDK 6.6.0.0 は `ipc/fastrpc/qaic/WinNT/qaic.exe` が無く (`bin/qaic.exe` は存在)、
  `-Pphonelm.enableHvxMuon=true` の HVX 有効ビルドはこの環境では実行不可 (gap)。
- **QNN debug + androidTest ビルド (1 回の build set)**:
  `gradlew.bat :app:assembleDebug :app:assembleDebugAndroidTest -Pphonelm.enableQnn=true
  -Pqairt.sdkRoot=C:\Qualcomm\AIStack\QAIRT\2.48.40.260702
  -Pqairt.expectedBuildId=2.48.40.260702151143 --no-daemon` → BUILD SUCCESSFUL (12m36s)。
  HVX Muon は無効 (`-Pphonelm.enableHvxMuon` なし; Qnn profile と同じ)。
  - 初回試行は PowerShell の引数分割で `Task '.enableQnn=true' not found` となり失敗
    (引数をクォートして再実行、これは build ではなくコマンド修正)。
  - 生成: `app-debug.apk` (154450892 bytes, sha256
    `308b858cb63a9d4276a7c02d2daa5069a47872bf29f5ce1fb93f0ed04a39236b`) と
    `app-debug-androidTest.apk` (1216110 bytes)。
  - APK 内 `lib/arm64-v8a/libphonelm_native.so` に `nativeRunLoss1cHeadlessCapture` と
    `loss1c.headless_capture.v1` が含まれることを確認。
- **APK audit**: `audit_qnn_apk.ps1 -ApkPath app\build\outputs\apk\debug\app-debug.apk
  -QairtSdkRoot C:\Qualcomm\AIStack\QAIRT\2.48.40.260702 -ExpectedBuildId 2.48.40.260702151143`
  → `status=SUCCESS`、QNN ライブラリ (System/Cpu/Htp/HtpPrepare/HtpV81Stub/Skel) の sha256 が
  SDK と一致。
- **Fast**: `verify.ps1 -Profile Fast` PASS (377.3s; 152 PowerShell scripts parsed incl.
  `audit_hvx_apk.ps1`)。
- **Host**: `verify.ps1 -Profile Host` PASS (630.4s, PASS=2 FAIL=0)。
- **host negatives**: `loss1c_capture_host_test=PASS fails=0`, `loss1b_capture_adapter_test=PASS
  fails=0`。
- **未実施 / gap**: device 実行、device runner 登録、Phase B PASS、実機 capture の実測値、
  HVX 有効ビルド (Hexagon SDK WinNT qaic.exe 不在)、Android profile の QNN 無効ビルド
  (QNN 有効ビルドと重複するため回避)。
## 次の separately reviewed gated runner の設計 (device 未実行)

- 別ブランチ/別 review で、登録済み runner (`scripts/run_qnn_headless_tests.ps1` 相当) に
  `loss1c-capture` スイートを追加し、`instrumentation` で `Loss1cHeadlessCaptureTest` のみ
  を実行 (Tier 2 BACKGROUND_CORRECTNESS、device gate/排他 gate 経由、ADB は runner のみ)。
- runner は (1) 固定 QAIRT root/build id を明示、(2) device の active run 不在を確認、
  (3) `am instrument` で対象 test を起動、(4) app private sandbox から manifest を取得
  (`run-as` ではなく instrumentation の report / logcat 経由)、(5) manifest の schema/flags/
  provenance/60 tensor hash を host 側で検証、(6) 失敗時は manifest 非存在を確認。
- Phase B (数値 terminal / loss-1a との比較) は別 review。device 実行は行っていない。
