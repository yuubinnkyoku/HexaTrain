# ts-3 rev2.2 独立 Phase B 検証記録

2026-12-31 JST。対象は `codex/hmx-ts3-rev2-20261231` の rev2.2 コミット
`f1aaa18f93dcaa9f8e67ee41d5b576a9229c71d5`。
独立検証者 (Astra) による Phase B の結果は **PASS**。
stamp `0x0C2A6014`、schema `0x0C2A5017`、q=6、trials 1。
装置接触 0、追加 build なし。Phase D は未実行。

phase_b=PASS

## 独立検証で確認した項目

- remote lineage を確認 (親 `2eb2965`、rev2/rev2.1 の履歴・凍結ファイル・runner・バイナリ保存)。
- 算術 handler、cases、expected テーブルが親 `158df15` と不変であることを確認。
- 12 fixture 配列が exact、144 予測エントリの最大相対差 4.44e-16。
- カウンタ: MMA P 584 / 456、B 1868 / 1484。coverage は形状別 P 192 / B 384。
- rev2 の global B normal または FTZ の単一枝判定と契約不成立終端ラベルを確認。
- 変異記録 (F1、store 削除、pristine 混入、転置欠落) をレビュー。
- 3 バイナリのハッシュを再確認。
- literal gate (`/d/npu-gate/gate.sh`、env override なし) と所有者形式、serial ハッシュを確認。
- commit 済み Phase B PASS の claim 前検証と gate 内再検証を確認。
- 同期 monitor と停止処理を確認。

## 補足 (mock harness の範囲)

- Worker の mock 13/13 はレビューのみで、独立検証者による再実行ではない。
- `revoked_after_claim` は既存 claim がある状態での outer の拒否を、
  `revoked_inside_gate` は token がある状態での inner の拒否を別々に実演したもので、
  生きた revoke 競合を再現したものではない。

## 装置実行の前提

本記録の push を独立検証者が確認するまで、装置接触・gate 取得・body 実行を行わない。
予算は build/gate/session/identity/body 各 1、retry 0。