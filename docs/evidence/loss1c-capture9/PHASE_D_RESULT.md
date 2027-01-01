# loss-1c capture-9 Phase D 結果 (gate 取得、instrumentation PASS、monitor 停止 stop 6、export なし)

2027-01-02 JST。branch `codex/hmx-loss1c-capture7-20270102`、Phase B PASS 記録コミット
`3b5c18ddf6a0b671039efe84f0ccbcd18c8236bc` (親 `a3455bf2a9f0da3aad798f5e2d7f668fc5528ef3`)。
承認済み Phase D を capture-9 runner (`scripts/run_loss1c_capture9.sh`) で **1 回だけ**実行した。
retry なし。数値解釈・accuracy claim なし。

## 結果

- 実行: `bash scripts/run_loss1c_capture9.sh > docs/evidence/loss1c-capture9/session.txt 2>&1`
- `RUNNER_EXIT=4`、`LOSS1C_CAPTURE9_SESSION_COMPLETE STOP_STATUS=6`
- 停止位置: step 6 前 (monitor 検証) `LOSS1C_CAPTURE9_STOP top-resumed content/adb/parse/takeover or 2s coverage broken`
- 予算使用: gate 1、session 1、identity check 1、identity recheck 1、instrumentation 1、retry 0。
- gate 取得: あり (`gate-log.txt`, `gate_exit_rc=4`)。
- active run: CLEAR。install: app/test とも Success、installed APK hash 一致。
- pre-capture listing: `pre_capture_missing_root=0 pre_capture_entries=1` (既存 entry あり)。
- instrumentation: 1 回実行、`OK (1 test)`、`INSTRUMENTATION_CODE: -1` (PASS)。
- monitor: `n=6`、focus_takeover_count=0。sample は 22:14:47, 22:14:51, 22:14:53, 22:14:56,
  22:14:59, 22:15:01Z。最初の間隔が 4 秒 (> 3 秒) のため coverage 条件で停止。
- capture: post-capture listing / diff には進んでいない。export なし (`build/private-data/loss1c-device-c9`
  は存在しない)。

## 証跡

- 生出力の原本は ignored な `build/loss1c-capture9-private/originals/` に保存。
- committed の Phase D evidence はローカル絶対パス・ユーザー名・第三者 package 名を
  sanitize 済み (`<repo>/`, `<user>`, `<third-party-package>/<third-party-activity>`)。
- raw dumpsys 等の生 device テキストは `build/loss1c-capture9-private/` (ignored) のみ。
- `.gate-claimed` / `.session-claimed` はローカルのみ (非 commit)。capture-5/8 の untracked
  claim はそのまま保持。
- 追加 run / retry は行っていない。
