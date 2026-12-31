# ts-3 rev2.2 runner-only 登録 | Vibe への引き継ぎ

2026-12-31 JST。対象は `codex/hmx-ts3-rev2-20261231`。親 `2eb2965`。
stamp `0x0C2A6014`、schema `0x0C2A5017`、q=6 は rev2 と同一。3 バイナリと digest は rev2 と同一。
rev2 と rev2.1 の凍結ファイル・証跡・runner は保存し置換していない。
build なし、予算追加なし。装置接触 0。Phase B は未判定。

[登録文書](../../hmx-v81-ts3-rev2.2-device-evidence-contract.md)・
[rev2 事前登録](../../hmx-v81-ts3-rev2-device-prereg.md)・
[rev2.1 PHASE_B_BLOCKED](../ts3-body-0x0C2A6014-r21/PHASE_B_BLOCKED.md)

## rev2.2 の内容

runner のみ `scripts/run_ts3_rev2_2_body.sh` を新規登録する。
claim/gate 前の commit 済み PASS 必須化と gate 内再検証、本番 GATE literal 固定 (env override なし)、
継承 env EP の cleanup 防止、body 前の同期検証済み resumed サンプル、2 秒間隔と最終サンプル、
gate log の運用者可視化を追加した。

## オフライン実演

[mock-harness.txt](mock-harness.txt) は隔離一時ディレクトリの fake gate/git/adb による
制御経路の実演 (実機・実 gate・実 evidence 不使用、raw serial は実行時引数のみ)。
[runner-preflight.txt](runner-preflight.txt) は PREFLIGHT_ONLY の引数検査。
最終検証は [Fast PASS](verify-fast-summary.txt) と [Host PASS](verify-host-summary.txt)。