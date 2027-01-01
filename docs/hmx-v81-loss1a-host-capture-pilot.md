# loss-1a OFFLINE host capture pilot (headwise_g1_sigmoid, 2 mixed Muon+AuxAdam updates)

2027-01-02 JST。branch `codex/hmx-loss1a-20270102` (親 `56bee43`)。**ホスト専用の pilot** であり、
QNN 証跡でも数値 terminal でもない。装置・gate・ADB・QNN/Android build・mock は使用していない。
production の挙動は変更していない (新しい host_tests/scripts/docs のみ追加)。

## 目的

production の `headwise_g1_sigmoid` モデルの CE 勾配と、update 直前の capture (W・momentum・
実際に消費された勾配) を host で検証し、後続の QNN 比較に使える形にする。独立 Python 再現で
Original Muon の数式と一致することを確認する。

## モデルと入力

- モデル: `headwise_g1_sigmoid`、V1024 / T32 / D64 / F128 / L19 / H2、epsilon 1e-5、
  `attentionGate=HEADWISE_G1_SIGMOID`。seed 1 の production initializer
  (`tiny_lm::initialParameters(config, 1)`)。
- census: MUON 行列 114、MUON パラメータ 622,592、AUX_ADAM registry 97 エントリ、
  AUX_ADAM パラメータ 138,368、合計 760,960。
- 入力: 決定的な合成トークン列 (固定 token、corpus データではない)。x0 = 20270102、
  `x = (1664525*x + 1013904223) mod 2^32`、token = `x >> 22`。1 example 33 token、
  inputs = tokens[0..31]、targets = tokens[1..32]。
  batch 8、2 batch 連続 (batch 間でストリームをリセットしない)。
- 勾配: 各 example で production の `tiny_lm::forwardBackwardGeneralized(config, oneHot(input),
  oneHot(target), parameters, 0.0f)` を呼び、8 example の平均 (1/8 重み) を batch 勾配とする。
  loss は 8 example の平均。

## 更新 (production mixed Original Muon + Aux Adam)

`nicopedia_muon::update(parameters, gradient, momentum, adamM, adamV, config)` を 2 回:
- `muonLearningRate = 0.005`、`auxiliaryAdamLearningRate = 0.0022`、`momentum = 0.95`、
  `nesterov = true`、`nsSteps = 5`、`optimizerStep = step` (1, 2)。
- momentum は初回 0 から開始。Original Muon の数式 (momentum, Nesterov, NS5
  係数 3.4445/-4.7750/2.0315, epsilon 1e-7, scale sqrt(max(1, fan_out/fan_in))) は
  `app/src/main/cpp/nicopedia_muon_optimizer.cpp` のまま。Aux Adam は
  beta1 0.9 / beta2 0.999 / eps 1e-8 と step 補正 (production の実装どおり)。

## capture (layer 9, zero-based, 6 個の SSOT Muon 行列)

suffix `wq`, `wk`, `wv`, `wo`, `ffn_w1`, `ffn_w2` を `parameterMetadata` の SSOT 名
(`layer_009.<suffix>`)・shape・fan axes から取得。各 step について update の直前と直後に:
- `pre_w` (update 前の W)、`pre_momentum` (update 前の momentum、初回は 0)、
  `gradient` (実際に消費された batch 勾配)、`post_w`、`post_momentum`。

出力先は ignored の `build/private-data/loss1a/` (commit しない):
- `step{1,2}.{role}.{suffix}.f32` — LE float32、60 ファイル (2 step × 6 suffix × 5 role)。
- `manifest.json` — schema `loss1a.host_capture.v1`。model/config/census、stream 定義、
  optimizer 定義、capture 定義、step ごとの batch_ids/loss、tensor ごとの name/file/role/
  suffix/layer/shape/fan_out/fan_in/elements/offset/bytes/sha256、flags
  (`python_replay=true`, `qnn_comparison=false`, `numerical_terminal=false`, `host_only=true`,
  `qnn_evidence=false`)、validation ブロック。

## ソース

- `host_tests/loss1a_capture.h` — 再利用可能な capture ヘルパー (SHA-256、LE float32 書出、
  JSON escape)。production には含まれない。
- `host_tests/loss1a_host_capture.cpp` — pilot 本体 (CLI: `--out`, `--negative`, `--determinism`)。
- `scripts/loss1a_replay.py` — 独立 Python 再現・検証 (manifest の digest/shape/fan axes/
  step 連続性/Original Muon 数式での post-W・post-momentum 再現、負の対照)。

## 実行コマンド (host-only)

```
g++ -std=c++17 -O2 -Wall -Wextra -Wpedantic \
  -I app\src\main\cpp -I app\src\main\cpp\qnn -I host_tests \
  -o build\loss1a\loss1a_host_capture.exe \
  app\src\main\cpp\tiny_language_model_cpu.cpp \
  app\src\main\cpp\nicopedia_muon_optimizer.cpp \
  host_tests\loss1a_host_capture.cpp
build\loss1a\loss1a_host_capture.exe --out build\private-data\loss1a --negative
python scripts\loss1a_replay.py --manifest build\private-data\loss1a\manifest.json
```

## 検証結果

- `loss1a_host_capture=PASS`: model census PASS、finite PASS、gradient finite/nonzero PASS、
  step continuity PASS (step2 pre-W == step1 post-W、step2 pre-momentum == step1
  post-momentum、step1 pre-momentum 全零)、determinism PASS (2 回実行で全 tensor 完全一致)、
  negative PASS (mismatched step / mismatched shape を検出)。
- loss: step1 `7.235523224`、step2 `7.216105461`。
- 独立 Python replay: `loss1a_replay=PASS fails=0` (60 tensor の digest/shape/fan axes 一致、
  24 個の post-W/post-momentum 再現、最大絶対差 1.86e-8)。

### Astra 独立検証 (loss-1a)

- 60 個の tensor の SHA-256 を独立に照合 (60/60 一致)。
- momentum 12 個 (2 step × 6 suffix) の pre/post が bitwise 一致。
- 独立 FP64 Newton-Schulz replay での post-W 最大絶対差 `6.106e-9`。
- 入力は固定の合成トークン列 (x0=20270102 の LCG) であり、corpus データではない
  (private/real data 不使用)。
- census 注記: gated `headwise_g1_sigmoid` の Aux Adam は
  `138,368 = 135,936 + 19*64*2` (per-layer `attention_gate_weight` 19 × 64 × 2 を含む)。
  135,936 は ungated モデルの値。

## QNN insertion point (将来、訂正済み)

QNN 比較では、この host capture と同じ 6 行列 × 5 role を capture する。正しい挿入点は
`app/src/main/cpp/qnn/qnn_transformer_training.cpp` の `nicopediaMuonHybridTraining` 内、
**`useHvxMuonBackend` 分岐より前の共通 pre-dispatch 境界** (現在の 7457 行付近、`current` /
`momentum` / `gradient` / `updateConfig` (step の実効 muonLr・auxLr) / `muonBackendName` /
`step` / `meanLoss` が揃う位置) と、**検証済みの post-update で publication 前** (現在の
7516 行付近、`update.error`・HVX `rpcStatus`・`fallback`・`outputFinite`・`health.*` の検証後、
`current = std::move(update.parameters)` より前)。CPU-only の 7507 行付近だけでは HVX 経路を
覆えないため不十分。`host_tests/loss1a_capture.h` の LE float32 書出・manifest helper を再利用する。
QNN 側の capture は別登録・別 Phase で行う (この pilot は QNN 証跡ではない)。

## 検証の範囲と deferred

- 実行した検証: 上記の host pilot、Python replay、CPU-only の Fast プロファイル
  (device/gate/mock harness を含まないことをスクリプト確認済み)。
- deferred: QNN/Android build、device、gate、Phase B/PASS 記録、数値 terminal。
