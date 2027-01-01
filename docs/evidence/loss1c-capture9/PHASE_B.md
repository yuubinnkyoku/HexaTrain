# loss-1c capture-9 独立 Phase B 検証記録 (PASS)

2027-01-02 JST。対象は branch `codex/hmx-loss1c-capture7-20270102` の capture-9 登録コミット
`a3455bf2a9f0da3aad798f5e2d7f668fc5528ef3` (親 `91eabf5c0beb7e3ecaae6b491ff180ebff15dca7`)。
独立検証者 (Astra) による Phase B の結果は **PASS**。装置接触 0、追加 build なし。

phase_b=PASS

## 独立検証で確認した項目 (静的レビューのみ)

- remote / branch が一致し、parent が `91eabf5` であること。
- 8 個の hash が一致し、`bash -n` 成功。
- capture-8 との diff が fresh names と validator path/hash のみであること。
- 新しい claim が存在しないこと (既存の capture-5/8 untracked claim のみ)。
- 3 つの FP32 `.10g` decimal と LE bytes を独立に導出し、host synthetic の両 step が一致すること。
- v2 validator が nominal、隣接 ±1 FP32 ULP、false、null、string、NaN、Inf を 3 つとも拒否し、
  nominal provenance は別扱いであること。
- 本登録は **contract capture only** (数値の解釈・accuracy claim なし)。

承認時のみ Phase D を 1 回実行する。retry 0。
