# loss-1c capture-5 Phase D 結果 (gate 取得済み、instrumentation 失敗、capture なし)

2027-01-02 JST。branch `codex/hmx-loss1c-20270102`、Phase B PASS 記録コミット
`9596a56868a361cc5d25dc3ad608b623e176c4c3` (親 `87bbac1d09fa1c98118f326b8a3d8a51046f771e`)。
承認済み Phase D を capture-5 runner (`scripts/run_loss1c_capture5.sh`) で **1 回だけ**実行した。
retry なし。数値解釈・accuracy claim なし。

## 結果

- 実行: `bash scripts/run_loss1c_capture5.sh > docs/evidence/loss1c-capture5/session.txt 2>&1`
- `RUNNER_EXIT=4`、`LOSS1C_CAPTURE5_SESSION_COMPLETE STOP_STATUS=7`
- 停止位置: step 6 (`LOSS1C_CAPTURE5_STOP capture diff invalid (NEW_COUNT_0)`)。
- 予算使用: gate 1、session 1、identity check 1、identity recheck 1、instrumentation 1、
  retry 0。
- gate 取得: あり (`gate.log`、`gate_exit_rc=4`、`.gate-claimed`/`.session-claimed` はローカル
  のみで非 commit)。
- active run: CLEAR。install: app/test とも Success、installed APK hash 一致。
- instrumentation: 1 回実行 (`am instrument -w -r -e class ...#fixedSyntheticQnnHtpBackwardToHvx8WorkerCapture`)。
  `Tests run: 1, Failures: 1`。テストの assertion:
  `capture must succeed (not FAILED): LOSS1C_HEADLESS_CAPTURE status=FAILED
  failure_classification=OUTPUT_PATH error=LOSS1C_OUTPUT_PATH_REJECTED`。
- capture: なし (`pre_capture_missing_root=1`、post に新規 UUID なし、export なし)。
- monitor: `n=4 focus_takeover_count=0`、gap/coverage 条件は runner 検証済み。

## 解釈 (contract-only、数値なし)

dedicated instrumentation test が loss-1c headless JNI を呼び、native capture が
`OUTPUT_PATH` (`LOSS1C_OUTPUT_PATH_REJECTED`) を返して失敗した。runner は capture UUID が
0 件のため step 6 で停止 (stop_status=7) した。数値・テンソルの解釈は行わない。Phase E は
Astra に残す。

## 証跡

- 生出力の原本は ignored な `build/loss1c-capture5-private/originals/` に保存。
- committed の Phase D evidence はローカル絶対パス・ユーザー名・第三者 package 名を
  sanitize 済み (`<repo>/`, `<user>`, `<third-party-package>/<third-party-activity>`)。
- raw dumpsys 等の生 device テキストは `build/loss1c-capture5-private/` (ignored) のみ。
- 追加 run / retry は行っていない。
