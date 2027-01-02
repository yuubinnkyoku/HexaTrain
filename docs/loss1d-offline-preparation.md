# loss-1d offline 準備 (Phase A のみ、device なし)

2027-01-02 JST。capture-11 (`LOSS1C_CAPTURE_SUPPORTED`, contract only) の export から
loss-1d の offline host fixture を作る準備。device/ADB/gate/build なし。数値帯・device prereg は
独立 Astra freeze まで行わない。

## 実装

- `scripts/loss1d_pack_fixture.py`: capture-11 export のみから再現可能な host fixture packer。
  - 入力: pinned capture-11 export (`manifest.json` sha256
    `bb8a0fe600735301a8f950fb56de1a42a00f16725238c69a3d26835bc893f8e1`、60 `.f32`)。
  - manifest 検証: schema、steps 2、各 step 30 tensor、60 unique、shape
    (wq/wk/wv/wo [64,64]、ffn_w1 [64,128]、ffn_w2 [128,64])、fan_out/fan_in (= shape[1]/shape[0])、
    layer 9、bytes、step momentum が f32(.95) (binary32 `3333733f`)、nesterov true、ns_steps 5。
  - state 検証: 60 hash、有限性、step1 pre_momentum 全 zero、step1 post == step2 pre continuity。
  - 12 ケース (step1 → step2、wq / wk / wv / wo / ffn_w1 / ffn_w2 の順):
    - FP32 momentum/Nesterov は `nicopedia_muon_optimizer.cpp` 292-295 と同一の separate f32 演算
      (`beta = f32(.95)`):
      `a = f32((f32(1)-beta)*g)`、`v = f32(f32(beta*m) + a)`、`n = f32(a + f32(beta*v))`。
      `v` は post_momentum と一致 (relL2 0)。
    - **packed INPUT は正規化した Nesterov 勾配** (NS5 出力ではない):
      `x = n.astype(float64) / (Frobenius(n in float64) + 1e-7)`。tall の ffn_w2 のみ
      row-major split の **前に** transpose し canonical wide 64×N とする。
      `hi = RN16(x)`、`lo = RN16(x - float64(hi))`。実際の LE hi → lo バイトを
      ケースごとに ignored private output へ保存し hash を記録する。
    - 各ケースの digest (`hi_lo_sha256`、`hi_sha256`、`lo_sha256`)、orientation、transposed、
      wide shape、norm (`frobenius_n`、`frobenius_x`)、momentum_rel_l2、post_w_rel_l2 を記録。
    - 12 ケースの raw bytes を step1 → step2、wq wk wv wo ffn_w1 ffn_w2 の順に連結した
      aggregate SHA-256 は frozen 値
      `40c1a1df331b7c8d9d1b9a866d622a134dc467bb2677d66faddc60be166f930b` と一致することを
      検証する。
  - 出力: `build/private-data/loss1d-fixture/fixture.json` と 12 個の
    `step<N>.<suffix>.hi_lo.f16le` (ignored、commit しない)。
- `scripts/test_loss1d_pack_fixture.py`: 12 ケース順序、manifest pin、momentum relL2 全 zero、
  post W relL2 < 1e-7、ffn_w2 のみ transposed、digest 形式、frozen aggregate、実バイトの
  SHA と aggregate 一致、packed input の norm ~1、決定性、負例 (wrong manifest sha、
  wrong shape、wrong transpose convention、corruption sha、continuity corruption、
  initial momentum nonzero、wrong order、NS5 output not packed、transpose before split、
  missing tensor)。

## 実行結果 (local private、ignored)

`python scripts/loss1d_pack_fixture.py --capture-dir build/private-data/loss1c-device-c11/run-9fceeca5-7668-432b-94a5-7cb6d9ffa685 --out-dir build/private-data/loss1d-fixture`

- `loss1d_pack_fixture=PASS cases=12 manifest=bb8a0fe6…f8e1
  aggregate=40c1a1df331b7c8d9d1b9a866d622a134dc467bb2677d66faddc60be166f930b`
- momentum relL2 は 12 ケースすべて 0.000e+00。
- packed input の norm は 1 近傍 (0.999–1.001)。
- 12 ケースの `hi_lo_sha256` は `fixture.json` に記録 (private、ignored)。

## 独立 post hoc diagnostic (terminal ではない、packed input ではない)

FP64 の `Wpre - scaled NS5` を、予測 W を f32 に丸めずに観測 post W と比較する:

- post W relL2 は min 2.6446591444059207e-08 (step2.wq) 〜 max 3.9052946595295683e-08
  (step1.wv) で、Astra の独立 post hoc diagnostic 値と一致。
- この NS5 出力は diagnostic 専用であり、packed input には決して使わない。

## ts-3 再利用の評価 (single gated B3/R2 NS5 replay)

ts-3 rev4.3 (`docs/hmx-v81-ts3-rev4.3-runner-registration.md`) の仕組みは再利用可能な部分が
あるが、そのままでは loss-1d の単一 gated B3/R2 NS5 replay には使えない:

- 再利用できる: gate/runner/audit/ownership/identity の安全モデル (capture-11 と同じ
  `gadb` lock pin / sticky loss / EPOCHREALTIME monitor)、HMX ts-3 handler の
  `G = X X^T` (wide) / `X^T X` (tall)、`R = G G`、`B = b G + c R`、`X = a X + B X` (wide) /
  `X = a X + X B` (tall) の NS5 形状、f16 hi/lo split の考え方、CPU oracle の構成。
- 相違 (再利用には新規登録が必要):
  - 係数: ts-3 は a=3.4453125, b=-4.7734375, c=2.03125、lr=.0200042724609375、
    beta=.89990234375 (f16)。loss-1d は a=3.4445, b=-4.775, c=2.0315、lr=.005、
    beta=f32(.95)=.9499999881 (f32)。値が異なる。
  - normalization: ts-3 は W* 生成と A2/NCA を使う 24 ステップの trajectory。loss-1d は
    各 pre-state からの Frobenius + 1e-7 normalization で 1 ステップ (NS5) の単発 replay。
  - 形状: ts-3 は ffn_w1 [64,128] / ffn_w2 [128,64] の 2 形状のみ。loss-1d は 12 ケース
    (6 行列 × 2 step)、canonical wide 64×N。
  - 係数・normalization・step 数が異なるため、ts-3 rev4.3 の frozen prereg/fixture を流用する
    ことはできず、single gated B3/R2 NS5 replay は新規の prereg 登録 (独立 Astra freeze 後) が
    必要。
