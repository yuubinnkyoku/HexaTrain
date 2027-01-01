# ts-3 rev4.1 runner-only 独立 Phase B 検証記録

2027-01-01 JST。対象は `codex/hmx-ts3-rev4-20261231` の rev4.1 登録コミット
`743044d16966aa7f85f22cc7b10c0d1c354e77ff` (親 `3955de33cb7f63a451d4ef05edd44983b512e190`)。
独立検証者 (Astra) による Phase B の結果は **PASS**。
stamp `0x0C2A6016`、schema `0x0C2A5019`、q=6、trials 1、Mode 54。装置接触 0、追加 build なし。
登録以降のコミットはインシデント記録 (`98cce24`) とそのローカル絶対パス除去 (`e460ddb`) の
ドキュメント + `.gitattributes` 追記のみで、登録済み runner・mock・evidence・バイナリは不変。

phase_b=PASS

## 独立検証で確認した項目

- remote の lineage を独立確認 (親 `3955de3`、登録 `743044d`、以降はインシデント docs と
  属性のみ、HEAD `e460ddb`)。
- 4 アーティファクトのハッシュを独立照合: skel `e68f30c6…`、host `ccc794eb…`、stub `04539410…`、
  parser `9d180edf…` が rev4 と同一 (build 0)。
- rev4 の算術・契約・metadata 配置・帯・fixture が不変であることを確認。
- 初回サンプル開始時刻アンカー (`FIRST_START_NS`) を確認。
- monitor 停止: `kill $MON` 廃止、stop flag と `wait` により in-flight の `sample_once` が
  foreground 最終サンプル前に完走することを確認。
- gate (literal `/d/npu-gate/gate.sh`、env override なし) と 2 か所の committed PASS 検証
  (claim 前と gate 内、新 EVID `-r41`) を確認。identity 1 回・body 1 回・単回利用 session を確認。
- mock 証跡 (`mock-harness.txt`) をレビュー (独立再実行ではない)。Git Bash (MSYS) では
  タイミング依存 2 ケースに別の遅延設定を使うことを確認。
- インシデント (2027-01-01 04:17–04:22 JST の gate 外 adb 実行、5 回の identity+body) の
  5 回は登録証跡から除外され、本検証の対象外であることを確認。
