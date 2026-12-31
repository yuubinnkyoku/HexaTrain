# ts-3 rev3.1 runner-only Phase A 報告

2027-01-01 JST。親 `f4174b5817c9d792fad388ce5ec948ebcedba7a2`、`codex/hmx-ts3-rev3-20261231`。
stamp `0x0C2A6015`、schema `0x0C2A5018`、q=6、trials 1、Mode 54。
3 バイナリは rev3 と同一 (skel `d2f43ea6…` 1440280 B、host `fb8d31ff…` 9910008 B、
stub `04539410…` 8128 B)。build 0、gate/session/identity/body/retry すべて 0。
装置接触 0。Phase B は未判定。

## rev3 Phase D 停止の修復 (runner と監視パーサのみ)

rev3 は body 前の同期 top-resumed サンプルが空内容で STOP_STATUS=6 となった
([PHASE_D_RESULT](../ts3-body-0x0C2A6015/PHASE_D_RESULT.md))。原因は未確定 (生 dumpsys を
保存していなかった)。rev3.1 は次を変更した。

1. 監視パーサ `scripts/ts3_top_resumed_parser.sh` を分離登録 (single-pass awk、
   実行時 49 テストで 0.45 秒)。`topResumedActivity=` 優先、secondary は top 不在時のみ
   単一で曖昧さなしに許可。null/欠落/曖昧/衝突/malformed は fail closed。
   runner は `EXPECT_PARSER_SHA` で parser の SHA-256 を束縛。
2. サンプルは `<utc>|<OK or ERR:reason>|<adb_rc>|<user>|<component>`。adb 終了コードと
   解析状態を分離し、adb 失敗は検証失敗。
3. 生 dumpsys 出力は `build/ts3-rev31-private/dumpsys-raw.txt` (ignored) のみ。commit 証跡に
   生テキスト・private app 識別子を入れない。
4. body 前の同期サンプルのパッケージを基準とし `focus_takeover_count=0` を要求 (UI 変更なし)。
5. 2 秒 cadence はサンプル開始時刻 + 2 秒でスケジュール (sleep 2 + 処理時間の累積なし)。
   gap <= 3 秒、最初 <= body 開始、最後 >= body 終了、body 後に最終サンプル。
6. rev3 の引数検査・不変 digest・commit 済み PASS (claim 前と gate 内)・literal gate・
   EP/SER unset と OWNED・lock 所有権・serial pin と body 前再確認・digest triple・
   strict identity・単回利用 session・gate log・停止証跡を維持。

## 検証

- `bash -n` 構文、PREFLIGHT_ONLY ([runner-preflight.txt](runner-preflight.txt))。
- parser 49 合成テスト PASS ([parser-tests.txt](parser-tests.txt))。
- mock harness 23 ケース PASS ([mock-harness.txt](mock-harness.txt)): 既存 13 ケース
  (inner_success、prior_session、missing_pass、gate_fail、wrong_owner、null/empty/missing、
  revoked_after_claim、revoked_inside_gate、double_entry、inner_double_entry、inherited_ep) と、
  top_ok、top_with_mResumed、top_first_invalid (6)、top_conflict (6)、takeover (6, count=1)、
  long_body (6 秒 body で 5 サンプル、gap 2 秒、takeover 0)、slow_dumpsys (0.4 秒遅延で
  PASS)、gap (3.5 秒遅延で 6)、body_fail_valid_text (見かけ上 PASS のテキストでも body rc=1 で STOP_STATUS=1)。全ケースで gate 外 adb 0。
- [Fast PASS](verify-fast-summary.txt)・[Host PASS](verify-host-summary.txt)。
- 3 バイナリのハッシュは rev3 の Phase D 実機 digest と一致 (変更なし)。