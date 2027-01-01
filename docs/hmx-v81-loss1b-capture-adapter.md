# loss-1b: opt-in debug-only capture adapter at the shared Muon boundary

2027-01-02 JST。branch `codex/hmx-loss1b-20270102` (親 `6d5ba4f`)。**offline host 専用**の
実装・テストであり、device/ADB/gate/mock/Android/QNN build/training は行っていない。
production の挙動は変更していない (capture hook は既定で macro OFF)。

## loss-1a 記録の訂正 (この commit に含む)

- `host_tests/loss1a_host_capture.cpp` の stale census コメントを修正: gated
  `headwise_g1_sigmoid` の Aux Adam は `138,368 = 135,936 + 19*64*2`
  (per-layer `attention_gate_weight` 19 × 64 × 2 を含む)。135,936 は ungated モデルの値。
- `docs/hmx-v81-loss1a-host-capture-pilot.md` に Astra の独立検証を追記: 60 tensor の
  SHA-256 照合 (60/60)、momentum 12 個の bitwise 一致、独立 FP64 NS replay の post-W 最大
  絶対差 `6.106e-9`、入力は固定の合成トークン列 (x0=20270102) で corpus ではない。
- QNN insertion point を訂正: `app/src/main/cpp/qnn/qnn_transformer_training.cpp` の
  `nicopediaMuonHybridTraining` 内、`useHvxMuonBackend` 分岐より前の共通 pre-dispatch 境界
  (7457 行付近) と、検証済みの post-update で publication 前 (7516 行付近)。CPU-only の
  7507 行付近だけでは HVX 経路を覆えず不十分。

## 実装: capture adapter (`app/src/main/cpp/nicopedia_muon_capture_adapter.h`)

- **既定 OFF**: `NICOPEDIA_MUON_CAPTURE_HOOK` は既定 0。0 のとき `beforeUpdate` /
  `afterUpdate` / `finalize` は no-op (データ参照なし、ファイル書出なし)、
  `armForSyntheticTest` は常に false。production の `qnn_transformer_training.cpp` は
  ヘッダを include するが hook 呼び出しは `#if NICOPEDIA_MUON_CAPTURE_HOOK` で完全に
  コンパイルアウトされる。
- **明示的 dedicated test のみ**: macro 1 の TU でのみ、`armForSyntheticTest(dir, marker)`
  が固定の合成 marker `loss1b-synthetic-x0-20270102` と `loss1b` を含む出力ディレクトリを
  要求する。marker/ディレクトリ不一致は false。user 勾配は dump しない。
- **hooks**: `beforeUpdate(preW, preMomentum, gradient, StepInfo)` は共通 pre-dispatch 境界
  (backend 分岐前) で呼び、`afterUpdate(postW, postMomentum, UpdateStatus)` は検証済みの
  post-update で publication 前に呼ぶ。
- **reuse**: loss-1a の roles (`pre_w`, `pre_momentum`, `gradient`, `post_w`,
  `post_momentum`)・schema (`loss1a.host_capture.v1`)・layer 9 の 6 SSOT Muon 行列
  (`layer_009.{wq,wk,wv,wo,ffn_w1,ffn_w2}`) を再利用。
- **metadata**: 各 step に `batch_ids`, `loss`, `effective_lr` (`muon`, `aux_adam`,
  `momentum`, `nesterov`, `ns_steps`, `optimizer_step`, `backend`), `status`
  (`rpc_status`, `fallback`, `output_finite`, `update_error`, `health_ok`, `published`,
  `failed`, `post_state_recorded`)。top-level に `capture_adapter` block。
- **失敗時は post-state を publish しない**: `rpcStatus != 0` / `fallback` /
  `!outputFinite` / `updateError` / `!healthOk` / `!published` のいずれかで step は
  `failed` となり、`post_w` / `post_momentum` の tensor は書かず manifest に failed を記録。
  pre-state と gradient は保持する。

## production 側の境界 (`app/src/main/cpp/qnn/qnn_transformer_training.cpp`)

- include: `#include "../nicopedia_muon_capture_adapter.h"`。
- **pre-dispatch** (`incident_trace::optimizerBegin(...)` の直後、`if (useHvxMuonBackend)` の
  直前、7457 行付近): `current` (pre-W), `momentum` (pre-momentum), `gradient` (batch 勾配),
  `muonLr` / `auxLr` (schedule 実効 LR), `muonBackendName` (`"HVX_W8"` / `"CPU"`), `step`,
  `loss/8.0` を `beforeUpdate` に渡す。
- **post-update (検証後、publication 前)** (`update.error` 検証の後、`incident_trace::parameterMoveBegin`
  の直前、7516 行付近): `update.parameters` / `update.muonMomentum` と、`optimizerRpcStatus`,
  `optimizerFallback`, `optimizerOutputFinite`, `update.health.*` を `afterUpdate` に渡す。
  HVX の rpc/fallback/nonfinite/error は dispatch 内で return され `afterUpdate` に到達しない
  (adapter はさらに status で fail-closed に post を拒否する)。
- どちらも `#if NICOPEDIA_MUON_CAPTURE_HOOK` で囲む。macro OFF の production build では
  include 以外の追加コードは無い。

## offline host test (`host_tests/loss1b_capture_adapter_test.cpp`)

- `#define NICOPEDIA_MUON_CAPTURE_HOOK 1` して adapter を有効化。
- loss-1a と同じ決定的合成 stream (x0=20270102、LCG、33 token/example、batch 8、2 step) と
  production `forwardBackwardGeneralized` + `nicopedia_muon::update` を使用。
- 検証: unarmed no-op / 誤 marker・誤 dir の arm 拒否 / 合成 fixture の arm 受理 /
  adapter 60 tensor / **direct (loss-1a 流) capture との 60 tensor bitwise 一致** /
  manifest schema・backend・実効 LR・status / 失敗注入 (rpc, fallback, nonfinite, error の
  各 4 種で post-state 不記録・manifest failed) / adapter 経路の determinism。
- 結果: `loss1b_capture_adapter_test=PASS fails=0` (22 項目)。
- loss-1a manifest の 60 tensor digest と adapter manifest の 60 tensor digest は 60/60 一致。
- `scripts/loss1a_replay.py` を adapter manifest に対して実行しても `loss1a_replay=PASS fails=0`。

### 実行コマンド (host-only)

```
g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic \
  -I app\src\main\cpp -I app\src\main\cpp\qnn -I host_tests \
  -o build\loss1a\loss1b_capture_adapter_test.exe \
  app\src\main\cpp\tiny_language_model_cpu.cpp \
  app\src\main\cpp\nicopedia_muon_optimizer.cpp \
  host_tests\loss1b_capture_adapter_test.cpp
build\loss1a\loss1b_capture_adapter_test.exe
python scripts\loss1a_replay.py --manifest build\private-data\loss1b\adapter\manifest.json
```

## dedicated headless QNN capture entry の実現可能性 (調査)

- production の `nicopediaMuonHybridTraining` は private corpus cache (`train_pilot.bin`,
  byte-BPE) から `nprtTrainingOrder` の 8 record を引き、QNN HTP generalized training graph で
  forward/backward を実行して `output.gradients` / `output.loss` を得る。optimizer は
  `nicopediaOptimizer == 2` で 8-worker HVX Muon (`nicopedia_hvx_muon::update`)。
- 実現可能性: **原理的に可能**。専用 headless エントリは (1) `headwise_g1_sigmoid`
  (V1024/T32/D64/F128/L19/H2) の QNN generalized training graph を build/execute し、
  (2) 固定の合成 batch (loss-1a と同じ LCG stream、8 example) を one-hot 入力として流し、
  (3) `output.gradients` / `output.loss` を読み、(4) 同じ `nicopedia_hvx_muon::update`
  (production 8-worker HVX) を呼び、(5) 境界で adapter hook を呼ぶ。ただし QAIRT/Android build と
  新しい登録・device runner が必要で、本タスクでは実装しない (device 接触なし)。
- **実際のモデル/学習の勾配 semantics の差分** (loss-1a の合成 CPU path との違い):
  - 勾配の出所: production は QNN HTP generalized graph の `output.gradients` (HTP 演算、
    FP 挙動が CPU と異なり得る)。loss-1a は CPU `forwardBackwardGeneralized`。
  - batch: production は private corpus の record を `nprtTrainingOrder` (canonical seed
    20260806) の順で 8 record 取得 (32-token window, byte-BPE token ID)。loss-1a は固定の
    合成 LCG token 列 (corpus ではない)。
  - 実効 LR: production は schedule から `auxLr = nicopedia_schedule::at(auxSchedule, step)`、
    `muonLr = nicopediaMuonLearningRate * (auxLr / peakLearningRate)`。loss-1a は定数
    0.005 / 0.0022。step 1 で peak のときは一致するが、decay 後は異なる。
  - step / resume: production は `step` が 1-based で、resume 時は `resumeStep+1` から、
    momentum / adamM / adamV は checkpoint から復元。loss-1a は step 1 から momentum 0。
  - 勾配平均: production は `destination[j] += source[j] * 0.125f` (1/8)。loss-1a と同じ。
  - `attention_gate_weight` の勾配: QNN graph は per-layer `dattention_gate_weight` を
    持つ (generalized graph)。loss-1a の CPU path と同じモデル定義。
  - loss: production は `meanLoss = float(loss / 8.0)` (8 example の平均)、loss-1a と同じ定義。
  - 状態: production は `current = std::move(update.parameters)` 等で publication し、
    `allFinite` で break。adapter は検証後の post を記録し、失敗 status では post を書かない。

## 検証の範囲と deferred

- 実行: loss-1b host test (22 PASS)、loss-1a の 60 tensor digest 照合 (60/60)、
  `loss1a_replay.py` の adapter manifest 検証 (PASS)、既存 CPU-only Fast (後述)。
- deferred: QNN/Android build (QAIRT 未使用)、device、gate、headless QNN runner の新規登録、
  実機 capture、Phase B/PASS、数値 terminal。
