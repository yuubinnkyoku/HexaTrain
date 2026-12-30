# ts-3 Phase B 独立検証 記録 (BLOCKED)

2026-12-30 JST。対象は `codex/hmx-ts3-20261230` の Phase A コミット `da51999`。
独立検証者による Phase B の結果は **BLOCKED**。PASS ではない。
`PREVALIDATION.md` の `phase_b=PASS` は記録しない。装置接触 0、登録 build の追加なし、
登録済み資産の変更なし。

## 独立検証で確認できた項目

- remote HEAD と親 `13fc0530784a88de7f04216fe89024ffe3489309` を確認。
- ローカル 3 バイナリ (skel / host / stub) の SHA-256 が runner の `EXPECT_*_SHA` と一致。
- 12 配列 (2 形状 × 6) の full fixture が一致。
- 144 予測エントリが一致 (最大相対差 4.44e-16)。
- カウンタ: shape 0 P MMA 584 / B 1868、shape 1 P MMA 456 / B 1484。

## ブロッカー

1. `hmx_ts3_host.h` は B 判定を normal 予測のみで行い、`pred_rel_f` を無視している。
   指示書の要求は「全 24 点が normal または全 24 点が FTZ の単一枝」で、
   両形状を通した単一枝を受理し混在を拒否する必要がある。
2. host と証跡契約の失敗ラベルが事前登録と衝突している。
   事前登録の契約不成立ラベルは `B3_R2_RECT_TRAINSTEP_CONTRACT_FAILED` だが、
   現状の host は `HOST_CONTRACT_FAILED` / `TS3_CONTRACT_FAILED` を出力する。
3. runner の serial 確認が 2 つのプロパティの一致だけを見ており、所有端末を pin していない。
   また top-resumed 監視が timestamp のみでも通る形で、`-s` を欠いた早期終了で停止証跡が
   省略される。
4. 転置欠落 (transpose removal) の変異が実変異として示されていない。

## rev2 修復計画 (提案のみ、未実施)

- host: B 判定を normal 全点 / FTZ 全点の 2 枝から選び、両形状で同一枝のみ受理、
  混在を拒否。`pred_rel_f` を判定に使用。
- ラベル: 事前登録の `B3_R2_RECT_TRAINSTEP_CONTRACT_FAILED` に合わせ、host と契約文書の
  失敗ラベルを統一する。
- runner: 端末 serial を pin して 2 プロパティの一致のみで通過しないようにする。
  top-resumed 記録は timestamp だけでなく resumed 内容を必須にし、早期終了時も停止証跡を
  必ず書く。
- 変異: 転置欠落 (transpose removal) の実変異テストを追加し、検出を確認する。
- rev2 は新規登録とし、登録済み資産・stamp・runner を置換しない。
  第 2 の build は所有者の承認まで行わない。