# ts-3 rev3.1 runner-only 登録 | Vibe への引き継ぎ

2027-01-01 JST。対象は `codex/hmx-ts3-rev3-20261231`、親 `f4174b5`。
stamp `0x0C2A6015`、schema `0x0C2A5018`、q=6、trials 1、Mode 54。
3 バイナリと digest は rev3 と同一 (再ビルドなし、build 0)。fixture・予測・帯・算術は rev3 と同一。
予算は build 0、gate / session / identity / body 各 1、retry 0。Phase B は未判定。
rev1 / rev2 / rev2.1 / rev2.2 / rev3 の登録・証跡・claim・バイナリ・履歴は保存。

[登録文書](../../hmx-v81-ts3-rev3.1-runner-registration.md)・
[rev3 事前登録](../../hmx-v81-ts3-rev3-device-prereg.md)・
[rev3 証跡契約](../../hmx-v81-ts3-rev3-device-evidence-contract.md)・
[rev3 PHASE_D_RESULT](../ts3-body-0x0C2A6015/PHASE_D_RESULT.md)

## rev3.1 の内容

runner `scripts/run_ts3_rev3_1_body.sh` と監視パーサ `scripts/ts3_top_resumed_parser.sh`
を新規登録する。topResumedActivity= 優先、mResumedActivity:/ResumedActivity: は top が無い
場合のみ、null/欠落/曖昧/衝突/malformed は fail closed。コマンド状態と解析状態を分離し、
生の dumpsys 出力は ignored private にのみ保存。body 前の同期サンプルを基準に
focus_takeover_count=0 を要求、2 秒 cadence は開始時刻基準のスケジュール、gap <= 3 秒。
rev3 の gate / pinning / commit 済み PASS (claim 前と gate 内) / digest triple (parser 含む) /
停止証跡を維持。

## Phase B 独立検証の依頼記録

独立検証者は rev3 の Phase B 確認項目に加え、次を確認する。

1. 3 バイナリと stamp/schema/fixture/予測/帯が rev3 と同一であること。
2. parser の SHA-256 (`parser.sha256`) と runner の `EXPECT_PARSER_SHA` の一致。
3. [parser-tests.txt](parser-tests.txt) の 49 合成テストと
   [mock-harness.txt](mock-harness.txt) の 23 ケース (長い body、遅い dumpsys、gap、
   不正な最初のサンプル、衝突、takeover、body 失敗)。
4. runner が rev3 の安全条件を弱めていないこと、生出力が commit 証跡に入らないこと。

Phase B 結果は独立検証者が記録し、DSH が `PREVALIDATION.md` に `phase_b=PASS` を
commit するまで装置接触禁止。retry 0。