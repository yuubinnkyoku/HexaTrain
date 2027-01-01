# loss-1c capture-7 Phase B 結果 (BLOCKED)

2027-01-02 JST。対象は branch `codex/hmx-loss1c-capture7-20270102` の capture-7 登録
`d74aefa7452d75706eee13a98b61cf8d8ee9370e` (親 `d3ac6fdbe5f8602086cfd7d588ce988e50513219`)。
独立 Phase B の静的レビューで **BLOCKED**。capture-7 の登録・runner・evidence は保存し
置換しない。device 実行・ADB・gate・build は行っていない。

phase_b=BLOCKED

## 指摘

- runner (`scripts/run_loss1c_capture7.sh`) の `BRANCH="codex/hmx-loss1c-20270102"` (line 62) が
  capture-7 の dedicated branch `codex/hmx-loss1c-capture7-20270102` と一致しないため、
  `require_committed_pass` (L223) が branch 不一致で失敗し、Phase D は gate 取得前に停止する。
- 独立検証で origin/parent、8 個の hash、shared helper の init + finalize、Kotlin lexical
  child 修正、WSL regression evidence を確認済み。

## capture-8 で修正する事項

- 同一 branch `codex/hmx-loss1c-capture7-20270102` に capture-8 を runner-only で登録し、
  fresh capture-8 paths と **正確な現在 branch 文字列** `BRANCH="codex/hmx-loss1c-capture7-20270102"`
  を設定する。再ビルドなし、APK は不変、未使用 device 予算を引き継ぐ。
- `BRANCH` リテラルと `git branch --show-current` / origin SHA を比較する static assertion を追加。
- 全 path、README のコマンド、capture-7 との diff、`bash -n` を検証する。
- 既存の untracked `docs/evidence/loss1c-capture5/.gate-claimed/` と新規 claim を明確に区別する。
