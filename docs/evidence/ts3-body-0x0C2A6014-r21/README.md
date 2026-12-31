# ts-3 rev2.1 runner-only 登録 | Vibe への引き継ぎ

2026-12-31 JST。対象は `codex/hmx-ts3-rev2-20261231`。親 `a001291`。
stamp `0x0C2A6014`、schema `0x0C2A5017`、q=6 は rev2 と同一。3 バイナリと digest は rev2 と同一。
rev2 の凍結ファイル・証跡・runner (`scripts/run_ts3_rev2_body.sh`) は保存し置換していない。
build なし、予算追加なし。装置接触 0。Phase B は未判定。

[登録文書](../../hmx-v81-ts3-rev2.1-device-evidence-contract.md)・
[rev2 事前登録](../../hmx-v81-ts3-rev2-device-prereg.md)・
[rev2 証跡契約](../../hmx-v81-ts3-rev2-device-evidence-contract.md)・
[rev2 PHASE_B_BLOCKED](../ts3-body-0x0C2A6014/PHASE_B_BLOCKED.md)

## rev2.1 の内容

runner のみ `scripts/run_ts3_rev2_1_body.sh` を新規登録する。
outer と inner の責務分離 (outer: 引数検査・不変 digest・prior-run exclusion・claim/token、
inner: commit 済み Phase B PASS・token 完全一致・単回利用 session)、
gate を子プロセス起動して取得失敗でも停止証跡を記録 (成功 inner status を上書きしない)、
gate 外 adb なし、body 前の serial pin 再確認、resumed 内容の欠落/null 拒否と
body 開始/終了を覆う 2 秒連続性検証を追加した。

## オフライン実演

[mock-harness.txt](mock-harness.txt) は隔離一時ディレクトリの fake gate/git/adb による
制御経路の実演 (実機・実 gate・実 evidence 不使用、raw serial は実行時引数のみ)。
[runner-preflight.txt](runner-preflight.txt) は PREFLIGHT_ONLY の引数検査。
最終検証は [Fast PASS](verify-fast-summary.txt) と [Host PASS](verify-host-summary.txt)。