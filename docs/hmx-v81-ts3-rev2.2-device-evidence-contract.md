# Mode 54 rev2.2 runner-only 登録

2026-12-31 JST。親 `2eb2965`、`codex/hmx-ts3-rev2-20261231`。
stamp `0x0C2A6014`、schema `0x0C2A5017`、q=6、trials 1 は rev2 のまま。
3 バイナリ (skel / host / stub) とその digest は rev2 と同一で変更しない。
rev2 と rev2.1 の凍結ファイル・証跡・runner は保存し置換しない。
build なし、予算追加なし (build/gate/session/identity/body 各 1、retry 0 のまま)。

rev2.1 の Phase B 独立検証は BLOCKED
([rev2.1 PHASE_B_BLOCKED](evidence/ts3-body-0x0C2A6014-r21/PHASE_B_BLOCKED.md))。
rev2.2 は runner のみを修復する新登録 `scripts/run_ts3_rev2_2_body.sh`。

## rev2.2 runner の変更点

1. **claim と gate の前に commit 済み Phase B PASS を必須化**: 引数 preflight と
   PREFLIGHT_ONLY の後、不変 digest 検査、commit 済み PASS 検査 (branch, `HEAD:PREVALIDATION.md` の
   `phase_b=PASS`, runner と記録の diff なし)、prior-run exclusion、claim、gate の順。
   PASS 不在では claim も gate 呼出も adb も行わない。gate 内でも PASS を再検証する
   (claim 後の revoke を検出)。
2. **本番 GATE は literal `/d/npu-gate/gate.sh`**: 環境変数 override を廃止。
   mock は隔離一時コピー内でこの 1 行のみ置換する。
3. **継承 env EP の cleanup 防止**: 起動直後に `EP` / `SER` を unset し、
   所有権確認 (lock ownership) 成功後のみ `OWNED=1` として device dir cleanup を許可する。
   所有権確認前の終了は adb を呼ばない。
4. **同期検証済みの最初の resumed サンプルを body 前に取得**: 最初のサンプルを同期で取得し、
   内容 (`mResumedActivity`、非空、非 null) を検証してから body を起動する。
   その後 2 秒間隔で採樣し、body 終了後に最終サンプルを取得する。
   body 開始前の検証失敗は body を実行せず stop_status=6。
5. **gate log の運用者可視化**: outer は gate 子プロセスの出力を `/gate.log` に保存し、
   成功・停止の双方で `gate_log=<path>` と内容を標準出力に出す。
   停止時 (gate 取得失敗を含む) も `gate_failure.txt` / `run_utc.txt` を残す。
6. 引数検査 (`6 54` 単一実行行・旧 mode 行なし・全実行行 2)、不変 digest 検査、
   serial pin (2 プロパティ、SHA-256、生 serial 非掲載)、body 前再確認、
   resumed の 2 秒連続性と body 開始/終了の被覆、単回利用 session は維持。

## 証跡

証跡ディレクトリは `docs/evidence/ts3-body-0x0C2A6014-r22/`。

## オフライン制御経路の実演

隔離一時ディレクトリの mock harness (fake gate/git/adb のみ、実機・実 gate・実 evidence 不使用、
raw serial は実行時引数のみ) `scripts/mock_ts3_rev2_2_runner.sh <owner serial>` が次を検証する。

|ケース|期待|
|---|---|
|inner_success|gate 内で claim/token 一致、body 1 回、stop_status=0、gate.log あり・表示、top-resumed 内容あり|
|prior_session|既存 `run_utc.txt` で gate 未取得・claim なし・adb 0 のまま 91|
|missing_pass|PASS 不在で claim 0・gate 呼出 0・adb 0 のまま 91|
|gate_fail|gate 76、outer が `gate_failure.txt` と `run_utc.txt` を記録、gate.log 表示、adb 0|
|wrong_owner|lock project 不一致で inner 15、adb 0|
|null_resumed / empty_resumed / missing_monitor|body 前の同期サンプルで stop_status=6、body 0 回|
|revoked_after_claim|claim 後に PASS 不在: gate 内再検証で 91、body 0 回|
|revoked_inside_gate|inner 直接で PASS 不在: 91|
|double_entry / inner_double_entry|再実行 91 / session 既存で inner 93|
|inherited_ep|継承 EP + wrong_owner で adb 0、stop_status=15|

結果は [mock-harness.txt](evidence/ts3-body-0x0C2A6014-r22/mock-harness.txt)。