# Mode 54 rev3.1 runner-only 登録

2027-01-01 JST。親 `f4174b5817c9d792fad388ce5ec948ebcedba7a2`、`codex/hmx-ts3-rev3-20261231`。
stamp `0x0C2A6015`、schema `0x0C2A5018`、q=6、trials 1、Mode 54 は rev3 のまま。
3 バイナリ (skel / host / stub) と digest は rev3 と同一で再ビルドなし (build 0)。
fixture・予測・帯・算術・閾値も rev3 と同一。
rev1 / rev2 / rev2.1 / rev2.2 / rev3 の登録・証跡・claim・バイナリ・履歴は保存し置換しない。
予算は build 0、gate / session / identity / body 各 1、retry 0。

rev3 の Phase D は body 前の同期 top-resumed サンプルが空内容で停止した (STOP_STATUS=6、
[PHASE_D_RESULT](evidence/ts3-body-0x0C2A6015/PHASE_D_RESULT.md))。原因は未確定
(`dumpsys activity activities` の生出力は rev3 では保存していなかった)。
rev3.1 は runner と監視パーサのみを差し替える新登録。

## rev3.1 runner の変更点

1. **監視パーサの分離登録**: `scripts/ts3_top_resumed_parser.sh` (single-pass awk)。
   `topResumedActivity=` を優先し、無い場合のみ `mResumedActivity:` / `ResumedActivity:` を
   単一かつ曖昧さなしの条件で許可。null / 欠落 / 曖昧 / 衝突 / malformed は fail closed。
   検証済みの user と component のみ出力し生テキストは出さない。
   runner の hash preflight で parser の SHA-256 も束縛する (`EXPECT_PARSER_SHA`)。
2. **コマンド状態と解析状態の分離**: 各サンプルは `<utc>|<OK or ERR:reason>|<adb_rc>|<user>|<component>`。
   adb の終了コードは別フィールドに記録し、失敗は parse/validation の失敗として扱う。
3. **生出力は private (ignored)**: `dumpsys` の生テキストは
   `build/ts3-rev31-private/dumpsys-raw.txt` にのみ保存し、commit する証跡には入れない
   (private app 識別子を commit しない)。
4. **foreground 監視と takeover**: body 前の同期サンプルを基準パッケージとし、
   全サンプルが同一パッケージであること (`focus_takeover_count=0`) を要求する。
   UI 変更・前面化は行わない (Tier 2 headless)。
5. **2 秒 cadence の timestamp スケジュール**: サンプル開始時刻 + 2 秒を基準に sleep する
   (sleep 2 + parser 処理時間の累積を避ける)。gap は <= 3 秒を要求。
   同期の最初のサンプルは body 前に検証し、body 後に最終サンプルを取得。
   body 開始/終了の被覆 (first <= start、last >= end) を維持。
6. それ以外の rev3 の安全条件は同一: 引数検査 (`6 54` 単一実行行)、不変 digest 検査、
   claim/gate 前と gate 内の commit 済み Phase B PASS 検証、literal gate `/d/npu-gate/gate.sh`
   (env override なし)、EP/SER unset と OWNED、lock 所有権確認、serial pin 2 プロパティと body 前
   再確認、digest triple、strict identity、単回利用 session、gate log の可視化、停止証跡。
7. **証跡ディレクトリ**: `docs/evidence/ts3-body-0x0C2A6015-r31/`
   (PREVALIDATION.md もこのディレクトリ)。

## オフライン制御経路の実演

隔離一時ディレクトリの mock harness (fake gate/git/adb のみ、実機・実 gate・実 evidence 不使用、
raw serial は実行時引数のみ) `scripts/mock_ts3_rev3_1_runner.sh <owner serial>`。
既存の全制御ケースに加え、長い body (6 秒)、遅い dumpsys (0.4 秒)、gap (3.5 秒遅延)、
不正な最初のサンプル (top null)、衝突、takeover、body 失敗 (見かけ上 PASS のテキスト) を検証する。
結果は [mock-harness.txt](evidence/ts3-body-0x0C2A6015-r31/mock-harness.txt)。
parser 単体の 49 合成テストは [parser-tests.txt](evidence/ts3-body-0x0C2A6015-r31/parser-tests.txt)。