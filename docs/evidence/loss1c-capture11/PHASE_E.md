# loss-1c capture-11 Phase E 結果 (LOSS1C_CAPTURE_SUPPORTED contract only、確定)

2027-01-02 JST。対象は branch `codex/hmx-loss1c-capture7-20270102`、origin
`a48b86716cb8e5c92c9bbf53b3288b0f62790d81` (親 `30be793a8eacd6efeb15a7ffe5d1f221e1d6cff6`
→ `1cfa2bcc0038fd150ea18e996740aeb6595b4e4b`)。独立検証者 (Astra) による Phase E の結果は
**LOSS1C_CAPTURE_SUPPORTED (contract only) で確定**。capture-11 の登録・runner・evidence は
保存し置換しない。数値解釈・accuracy claim なし。

phase_e=SUPPORTED_CONTRACT_ONLY

## 独立検証で確認した事項

- origin `a48b867` → parent `30be793` → `1cfa2bc`。
- gate audit 2 記録、ownership、installed hashes、single instrumentation OK。
- raw 5 samples は同一 package、max gap 2.427887 s、coverage OK。
- 新規 UUID 1 個、export manifest sha256
  `bb8a0fe600735301a8f950fb56de1a42a00f16725238c69a3d26835bc893f8e1`。60 ファイルすべての
  SHA-256、有限性、shape / fan_in / fan_out / layer 9、initial CPU W、zero M、continuity を
  確認。

## post hoc diagnostic (terminal ではない)

capture-11 の export に対する独立の post hoc diagnostic (terminal ではない) の結果:

- FP32: B = .95 momentum / Nesterov。
- FP64: norm + 1e-7、NS5、3.4445 / -4.775 / 2.0315、lr .005、
  sqrt(max(1, cols/rows)) を各 pre-state から計算。
- momentum relL2 は 12 ケースすべて zero。
- post W relL2 は min 2.6446591444059207e-08、max 3.9052946595295683e-08。
- synthetic token stream、real QNN gradients、HVX W8。HMX claim はない。

## loss-1d offline 準備 (次)

- c11 のみから pinned manifest を使う再現可能な host fixture packer を実装する。
  manifest の 60 hash と state を検証し、12 ケース (step1 → step2、wq / wk / wv / wo /
  ffn_w1 / ffn_w2 の順) を生成する。
- FP32: 分離した multiply / add で beta = f32(.95) の momentum、その後 Nesterov。
- FP64: Frobenius + 1e-7 の normalization、その後 split f16 hi = RN(x)、lo = RN(x - hi)、
  canonical wide 64×N を transpose tall で。
- 各ケースの row-major LE の hi → lo の digest、orientation、norm を記録する。
  private artifacts は ignored のみ。
- negative tests: wrong manifest、stale/incorrect shape or transpose、corruption。
- ts-3 再利用の評価: single gated B3/R2 NS5 replay に使えるか、係数 / normalization の
  相違を記録する。
- device/ADB/gate/build なし。数値帯・device prereg は独立 Astra freeze まで行わない。
