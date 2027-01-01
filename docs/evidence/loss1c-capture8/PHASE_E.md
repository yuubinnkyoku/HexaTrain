# loss-1c capture-8 Phase E 結果 (LOSS1C_CAPTURE_CONTRACT_FAILED stop 2、確定)

2027-01-02 JST。対象は branch `codex/hmx-loss1c-capture7-20270102`、origin
`91eabf5c0beb7e3ecaae6b491ff180ebff15dca7` (親 `ba4fc5caee0ce2704c5aa0341f525aa07e75b5f2`
→ `9442d1aa76263e747d8c216e00a73ecbdc5294c8`)。独立検証者 (Astra) による Phase E の結果は
**LOSS1C_CAPTURE_CONTRACT_FAILED (stop 2) で確定**。capture-8 の登録・runner・evidence は
保存し置換しない。数値解釈・失敗 capture の再検証は行っていない。

phase_e=CONTRACT_FAILED_STOP_2

## 独立検証で確認した事項

- origin `91eabf5`、parent `ba4fc5c` → `9442d1a`。
- gate audit エントリ 2 件、ownership 維持。
- monitor 6 samples (22:02:02–12Z 被覆、gap <= 3 秒、takeover 0)。
- single test OK。
- export manifest sha256
  `bb8a0fe600735301a8f950fb56de1a42a00f16725238c69a3d26835bc893f8e1`、60 files。

## 報告の訂正 (重要)

- 契約失敗の原因は **initial momentum digest ではない**。initial momentum は 6 行列とも
  すべて zero で正しい。
- 実際の原因は validator の step `effective_lr.momentum` 比較: production の float32 値は
  `0.9499999881` に serialize されるが、validator が decimal `0.95` と `1e-9` tolerance で
  比較していたため不一致となっていた。`step1_momentum` / `step2_momentum` の failure はこれ。
- 数値解釈・失敗 capture の再検証は行わない。

## capture-9 で対応する事項

- versioned validator と新しい synthetic tests。
- production float32 と C++ `setprecision(10)` に基づく厳密な exact serialized step metadata を
  事前登録: frozen step decimals `.005 -> 0.004999999888` (LE `0ad7a33b`)、
  `.0022 -> 0.002199999988` (LE `e02d103b`)、`.95 -> 0.9499999881` (LE `3333733f`)。
- JSON numeric が frozen step decimals と exact 一致し、binary32 とも一致することを要求。
  bool / nonfinite を拒否。nominal provenance literal values は別扱い。
- tolerance の増加はしない。
- synthetic fixture は native serialization を使い、negatives (step での nominal .95、
  両方向の隣接 f32、wrong type、missing、zero initial state corruption) を含める。
- 可能なら genuine host-generated synthetic manifest metadata で offline 検証。capture-8 の
  tensor は再利用しない。
- 安全条件を維持し、新 validator を pin、branch と全 hash を確認、fresh UUID、`bash -n` と
  pure CLI tests。runner/preflight 実行、mock、build、gate/status/ADB/device/PASS は行わない。
- 既存 claim を保持。
