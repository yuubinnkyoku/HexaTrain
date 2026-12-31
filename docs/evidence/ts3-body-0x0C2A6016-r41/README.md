# ts-3 rev4.1 runner-only 登録 | Vibe への引き継ぎ

2027-01-01 JST。対象は `codex/hmx-ts3-rev4-20261231`、親 `3955de3`。
stamp `0x0C2A6016`、schema `0x0C2A5019`、q=6、trials 1、Mode 54。
3 バイナリと digest は rev4 と同一 (再ビルドなし、build 0)。fixture・予測・帯・算術・
metadata 配置・契約は rev4 と同一。
予算は build 0、gate / session / identity / body 各 1、retry 0。Phase B は未判定。
rev1〜rev4 の登録・証跡・claim・バイナリ・履歴は保存し置換しない。

[登録文書](../../hmx-v81-ts3-rev4.1-runner-registration.md)・
[rev4 事前登録](../../hmx-v81-ts3-rev4-device-prereg.md)・
[rev4 証跡契約](../../hmx-v81-ts3-rev4-device-evidence-contract.md)・
[rev4 PHASE_D_RESULT](../ts3-body-0x0C2A6016/PHASE_D_RESULT.md)・
[rev4 POSTVALIDATION](../ts3-body-0x0C2A6016/POSTVALIDATION.md)

## rev4.1 の内容

rev4 は契約 PASS だが、body 終了時の `kill $MON` が background の `sample_once` 実行中に走り、
private raw の 19:08:07 サンプルが committed `top-resumed.txt` から欠落して 4 秒ギャップとなり
STOP_STATUS=6 で停止した。rev4.1 は runner `scripts/run_ts3_rev4_1_body.sh` のみを差し替える。
`kill $MON` を廃止し、private の stop flag ファイルを body 終了後に作成、background ループは
サンプル間 (ループ先頭と sleep 後) に flag を確認して終了し、実行中の `sample_once` は最後まで
完走して TR へ追記する。`wait $MON` の後に foreground 最終サンプル。証跡ディレクトリは
`docs/evidence/ts3-body-0x0C2A6016-r41/`、gate project は `hexatrain-ts3rev4`、DEVDIR は
`/data/local/tmp/ts3rev4`。rev4 の全安全条件 (引数検査、不変 digest 3 バイナリ + parser、
新 EVID の commit 済み Phase B PASS を claim 前と gate 内で確認、literal gate、EP/SER unset と
OWNED、lock 所有権、serial pin と body 前再確認、digest triple、strict identity、単回利用
session、停止証跡、raw dumpsys private、takeover 0、gap <= 3 秒、被覆、retry 0) は不変。

## Phase B 独立検証の依頼記録

独立検証者は rev4 の Phase B 確認項目に加え、次を確認する。

1. 3 バイナリ + parser の SHA-256 と stamp/schema/fixture/予測/帯/契約が rev4 と同一であること
   (build 0)。
2. `scripts/run_ts3_rev4_1_body.sh` が `kill $MON` を持たず、stop flag (private、開始時 rm、
   body 終了後に作成、サンプル間で確認、in-flight の `sample_once` 完走、`wait` 後 foreground
   最終サンプル、異常終了経路でも kill しない) を実装していること。
3. 新 EVID (`-r41`) の PREVALIDATION.md を claim 前と gate 内で commit 済み確認すること、
   rev4 の安全条件が一切弱められていないこと。
4. [mock-harness.txt](mock-harness.txt): 既存 24 ケース + 新ケース
   `inflight_slow_at_body_end` (rev4.1: 3 レコード欠落 0、gap <= 3、STOP_STATUS=0) +
   負の対照 `rev4_inflight_slow_negative_control` (旧 rev4 runner: 同じ条件で
   STOP_STATUS=6 かつ TR レコード < 3)。mock は WSL bash と Git Bash の両方で PASS。
5. [parser-tests.txt](parser-tests.txt) の 49 テスト (parser 不変)、
   [runner-preflight.txt](runner-preflight.txt)、[Fast](verify-fast-summary.txt)・
   [Host](verify-host-summary.txt) PASS、文書の整合。

Phase B 結果は独立検証者が記録し、DSH が `PREVALIDATION.md` に `phase_b=PASS` を
commit するまで装置接触禁止。retry 0。
