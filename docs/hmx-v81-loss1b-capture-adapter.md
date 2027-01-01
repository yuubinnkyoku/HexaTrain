# loss-1b: explicit per-run synthetic capture adapter and shared Muon boundary helper

2027-01-02 JST。branch `codex/hmx-loss1b-20270102` (親 `fe160a7`)。**offline host 専用**の
実装・テストであり、device/ADB/gate/status/mock runner/Android/QNN build/training は行っていない。
**QNN のコンパイルは一切 claim していない** (QAIRT/Android build は未実行)。

## 変更点 (fe160a7 の review 対応)

Astra の review 指摘 (fe160a7):
- `Adapter::instance()` の global singleton を文字列 (`dir.find("loss1b")`) で arm でき、
  通常の production training からも capture できてしまう。
- QNN の early RPC/fallback/nonfinite/error return は `afterUpdate` を呼ばずに抜ける。
- `published=true` を実際の move より前に立てていた。
- 60 tensor は loss-1a と一致 (Astra 確認: 60 files identical, SHA 一致, loss 値一致)。

この commit の対応:

1. **ambient singleton hooks の除去**: `app/src/main/cpp/qnn/qnn_transformer_training.cpp` は
   fe160a7 以前 (6d5ba4f) と完全に同一に戻した (include・`#if NICOPEDIA_MUON_CAPTURE_HOOK`
   ブロックを削除)。通常の production training は capture adapter を一切参照しない。
2. **明示的な per-run adapter インスタンス**: `phonelm::nicopedia_muon_capture::SyntheticCaptureAdapter`
   は singleton ではなく、専用の合成 host/test path が 1 回ごとに構築して
   `nicopedia_muon_boundary::runStep(..., observer)` に明示的に渡す。通常 training は
   observer を渡さない (nullptr)。
3. **再利用可能な共有 optimizer boundary helper** (`app/src/main/cpp/nicopedia_muon_boundary.h`):
   - `BackendResult` (CPU/HVX-like の注入結果: `update`, `rpcStatus`, `fallback`,
     `outputFinite`, `earlyFailure`, `error`) と `dispatchCpu()` を提供。
   - `runStep(state, gradient, config, step, loss, backend, batchIds, dispatch, observer)`:
     pre-dispatch で `observer->beforeUpdate(StepInput)`、注入された dispatch を実行、
     validation (`update.error`, `error`, `earlyFailure`, `rpcStatus`, `fallback`,
     `outputFinite`, `update.health.*`) を行い、成功時のみ state に move して
     `published=true` を立てる。**early failure (RPC / fallback / nonfinite / health /
     update error) を含む全ケースで `observer->afterUpdate(outcome, postW, postMomentum)`
     を必ず呼ぶ** (`postW`/`postMomentum` は実際に publish した場合のみ非 null)。
4. **固定 private root と安全性**: 出力は `build/private-data/loss1b` (lexically_normal で
   完全一致を要求) 配下のみ。`..` や `/` `\` を含む outputName、symlink (Windows は
   `FILE_ATTRIBUTE_REPARSE_POINT`、他は `is_symlink`)、既存の destination (再利用) を拒否。
   finalize は staging ディレクトリに書き切ってから rename する all-or-nothing で、
   失敗時は staging を削除し stale output を残さない。
5. **post data の all-or-nothing**: 6 行列すべてについて suffix 順 (`wq, wk, wv, wo, ffn_w1,
   ffn_w2`)・shape・fan axes・finite 値を検証し、1 つでも不正なら step 全体を failed とし
   post tensor を一切書かない (partial `hasPost` なし)。pre 側 (pre_w/pre_momentum/gradient)
   も同様に検証。
6. **failed step 後に pending を残さない**: `afterUpdate` は成功・失敗にかかわらず
   `pending_` を必ずクリアする。`beforeUpdate` なしの `afterUpdate` は無視。

## 0167046 の review 対応 (publication 検証と staging 安全性)

- **publication 前の candidate 検証**: `runStep` は backend の成功 flag を信用せず、
  move の前に candidate の 4 状態 (`parameters`, `muonMomentum`, `auxiliaryAdamM`,
  `auxiliaryAdamV`) を入力 state の registry と独立に照合する (`candidateValid`)。
  registry の名前・role・shape・要素数が入力と一致し (両側が空の正当な optimizer slot は
  許容)、全値が finite であることを要求する。NaN の最終行列・malformed shape・欠落 state
  (momentum 等) に成功 flag を付けて返す backend でも `ok=false`・`published=false` と
  なり、caller の 4 状態 digest は不変 (observer あり/なし両方)。
- **dispatch は const state**: dispatch には `const State&` が渡され、caller state を
  変更できない。
- **observer は publication を falsify できない**: `published=true` は実際に move が
  完了した後だけに立ち、observer の `afterUpdate` は最終的な outcome (成功時は post
  pointer 非 null、失敗時は null) を観測するだけで、`runStep` の戻り値を変更しない。
- **staging の安全性**: `finalize` は既存の staging path (ファイル・ディレクトリ・
  symlink) を拒否し、`create_directory` の排他予約で staging を確保する。失敗時は
  この呼び出しが作成したファイルだけを削除し、staging ディレクトリを非再帰的に削除する
  (無関係なファイルの再帰削除はしない)。予め置かれた `.tmp` sentinel / ディレクトリ内の
  無関係ファイルは残る。
- **stream close/error**: `writeFloat32Le` と `writeManifest` は flush・close 後に
  stream エラーを検査する。
- production training (`qnn_transformer_training.cpp`) は引き続き未変更・capture 非参照。

## テスト (`host_tests/loss1b_capture_adapter_test.cpp`)

`loss1b_capture_adapter_test=PASS fails=0` (84 PASS + 1 SKIP、symlink 事前作成時 85 PASS):
- 通常 path (observer なし) は `ok`/`published=true` で動作し、出力なし (unarmed)。
- 合成 fixture で **60 tensor が loss-1a の direct capture と bitwise 一致**
  (loss-1a manifest の 60 digest とも 60/60 一致)。
- manifest: schema `loss1a.host_capture.v1`、backend、effective LR、published、instance_only、
  production_hook=false。
- destination 再利用・誤 marker・誤 root・traversal・slash を拒否。
- **success の後に failure (RPC 7)** を注入: step1 は 30 tensor、step2 は failed で post なし
  (pre/gradient 18 tensor)、manifest `failed=true`。
- HVX-like early failure 注入 6 種 (rpc / fallback / nonfinite / health / update_error /
  early): すべて `failed`・`published=false`・post tensor なし (18 tensor のみ)。
- invalid final matrix (6 行列の 1 つに NaN、health flags は true): all-or-nothing で
  post tensor なし、manifest failed。
- output error (finalize 前に destination をファイルで塞ぐ): finalize 失敗、staging なし。
- symlink destination: 事前作成 symlink があれば拒否 (なければ SKIP、環境依存)。
- pending なし (beforeUpdate なしの afterUpdate は無視)。
- **candidate 検証**: NaN 最終行列 (ffn_w2)・malformed shape (wq を 1 短く)・欠落
  momentum に成功 flag を付けた backend で `!ok && !published`、caller 4 状態 digest 不変、
  observer ありで `published=false`/`lastPostW=null` を直接アサート (observer なし/ありの
  両方)。正常 candidate では 4 状態 digest が変わり observer が `published=true`・
  post pointer 非 null を観測し、dispatch が `const State&` を受けることを確認。
- **failure injection 6 種**の各ケースで caller state digest 不変を直接アサート。
- **staging sentinel**: 事前の `.tmp` ファイル sentinel は拒否され内容が残る。
  事前の `.tmp` ディレクトリと無関係ファイルも拒否され内容が残る (再帰削除なし)。
- adapter 経路の determinism。
- `scripts/loss1a_replay.py` を adapter manifest に対して実行しても PASS。

### 実行コマンド (host-only)

```
g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic \
  -I app\src\main\cpp -I app\src\main\cpp\qnn -I host_tests \
  -o build\loss1a\loss1b_capture_adapter_test.exe \
  app\src\main\cpp\tiny_language_model_cpu.cpp \
  app\src\main\cpp\nicopedia_muon_optimizer.cpp \
  host_tests\loss1b_capture_adapter_test.cpp
build\loss1a\loss1b_capture_adapter_test.exe
python scripts\loss1a_replay.py --manifest build\private-data\loss1b\adapter-ok-1\manifest.json
```

## 残りの QNN integration (正確な現状)

- **未実施**: この commit は QNN/Android build を行っていない。`qnn_transformer_training.cpp`
  は変更していない (capture adapter の呼び出しは無い)。QNN 側の capture は未統合。
- 統合する場合、`nicopediaMuonHybridTraining` の共通 pre-dispatch 境界 (`useHvxMuonBackend`
  分岐の前、7457 行付近) と検証済み post-update の publication 前 (7516 行付近) を
  `nicopedia_muon_boundary::runStep` に置き換え、dedicated headless synthetic エントリから
  明示的な `SyntheticCaptureAdapter` を渡す設計とする (production の通常 path は observer
  なしで同じ helper を使う想定)。ただしこれは未実装・未登録。
- QNN build を成功させたとは claim しない。

## dedicated headless fixed-batch QNN entry の offline feasibility (ファイル読み取りのみ)

- QAIRT: `C:\Qualcomm\AIStack\QAIRT\2.48.40.260702` が存在。`include/QNN` (CPU/DSP/HTP/
  HTPQEMU 等)、`lib` (aarch64-android, android, hexagon-v68/v69 等)、`QnnSdkBuildId.h` の
  `QNN_SDK_BUILD_ID "v2.48.40.260702151143"` は `scripts/qairt_version.ps1` の固定値と一致。
- NDK: `D:\android-sdk\ndk\26.2.11394342` (r26c) が存在し、`app/build.gradle.kts` の
  `androidNdkVersion = "26.2.11394342"` と一致。NDK 27.2 は不在。
- したがって QAIRT 2.48.40.260702 + NDK r26c はファイル上は揃っており、dedicated headless
  fixed-batch QNN entry の build は原理的に可能。ただし build/gate/device は本タスクでは
  行わない (未検証)。次段では (a) headless エントリ (固定 synthetic batch を QNN HTP
  generalized graph に流し、`output.gradients`/`output.loss` を得る)、(b) `nicopedia_hvx_muon::update`
  (8-worker HVX) を boundary helper 経由で呼ぶ、(c) `SyntheticCaptureAdapter` を明示的に渡す、
  (d) 新しい登録・Phase A/B の手続き、が必要。
- 実モデル/学習の勾配 semantics の差分 (loss-1a 合成 CPU との違い): QNN HTP gradient vs CPU、
  private corpus の `nprtTrainingOrder` 8 record vs 固定合成 token、schedule 実効 LR vs 定数
  0.005/0.0022、resume 時の step/momentum、1/8 勾配平均と loss/8 は同一。

## 検証の範囲と deferred

- 実行: 上記 host test、loss-1a manifest との 60 digest 照合、`loss1a_replay.py`、CPU-only Fast。
- deferred: QNN/Android build、device、gate、headless QNN runner の新規登録、実機 capture、
  Phase B/PASS、数値 terminal。
