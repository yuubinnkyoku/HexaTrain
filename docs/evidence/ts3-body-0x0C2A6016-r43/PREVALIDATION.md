# ts-3 rev4.3 runner-only 独立 Phase B 検証記録

2027-01-02 JST。対象は `codex/hmx-ts3-rev42-20270102` の rev4.3 登録コミット
`72c41523c8f4e8273da831cc49dfebea6cc3263e` (親 `08a25ddc47520aac1543fccbbe8cc297213abc2c`)。
独立検証者 (Astra) による Phase B の結果は **PASS**。
stamp `0x0C2A6016`、schema `0x0C2A5019`、q=6、trials 1、Mode 54。装置接触 0、追加 build なし。

phase_b=PASS

## 独立検証で確認した項目 (静的レビューのみ)

- 親 `08a25dd`、remote とローカルが一致し作業ツリー clean であることを確認。
- 4 アーティファクトのハッシュを独立照合: skel `e68f30c6…`、host `ccc794eb…`、stub `04539410…`、
  parser `9d180edf…` が rev4 と同一 (build 0)。
- 継承した rev4 の数値契約 (fixture・予測・帯・算術・metadata 配置・カウンタ期待値) が不変で
  あることを確認。
- gate ソースの ownerid 書式 (`<pid>.<epoch>`) と PID の関係を確認し、runner の
  `$PPID` + 固定 ownerid + project のローカルファイルピンが一致すること。
- 内側の全 adb 呼び出し (cleanup を含む) が単一の `gadb` ラッパー経由で、project/pid/ownerid
  の 3 フィールドをコマンド直前に再読込し、不一致で adb を実行しないこと。
- `gate status` を一切呼ばないこと (finish の `gate_status.txt` 出力も削除)。
- identity 1 回・body 1 回、claim 前と gate 内の 2 か所の commit 済み Phase B PASS 検証、
  stop flag + wait の monitor 停止 (kill なし) を確認。

動的テスト・mock harness の実行は claimed していない (Phase A は静的検証のみ)。
