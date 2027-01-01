# loss-1c capture-8 Phase D 結果 (gate 取得、instrumentation PASS、capture export、contract FAILED)

2027-01-02 JST。branch `codex/hmx-loss1c-capture7-20270102`、Phase B PASS 記録コミット
`ba4fc5caee0ce2704c5aa0341f525aa07e75b5f2` (親 `9442d1aa76263e747d8c216e00a73ecbdc5294c8`)。
承認済み Phase D を capture-8 runner (`scripts/run_loss1c_capture8.sh`) で **1 回だけ**実行した。
retry なし。数値解釈・accuracy claim なし。

## 結果

- 実行: `bash scripts/run_loss1c_capture8.sh > docs/evidence/loss1c-capture8/session.txt 2>&1`
- `RUNNER_EXIT=4`、`LOSS1C_CAPTURE8_SESSION_COMPLETE STOP_STATUS=2`
- terminal: `LOSS1C_CAPTURE_CONTRACT_FAILED`
  (`failure=step1_momentum`, `failure=step2_momentum`)
- 予算使用: gate 1、session 1、identity check 1、identity recheck 1、instrumentation 1、retry 0。
- gate 取得: あり (`gate-log.txt`, `gate_exit_rc=4`)。
- active run: CLEAR。install: app/test とも Success、installed APK hash 一致。
- instrumentation: 1 回実行、`OK (1 test)`、`INSTRUMENTATION_CODE: -1` (PASS)。
- capture: 新規 UUID 1 個を検出し export (`build/private-data/loss1c-device-c8/<uuid>/` に
  manifest + 60 files、ignored)。
- monitor: n=6、focus_takeover_count=0。
- offline validator: `LOSS1C_CAPTURE_CONTRACT_FAILED` (contract-only)。数値・テンソルの
  解釈は行わない。

## 証跡

- 生出力の原本は ignored な `build/loss1c-capture8-private/originals/` に保存。
- committed の Phase D evidence はローカル絶対パス・ユーザー名・第三者 package 名を
  sanitize 済み (`<repo>/`, `<user>`, `<third-party-package>/<third-party-activity>`)。
- raw dumpsys 等の生 device テキストは `build/loss1c-capture8-private/` (ignored) のみ。
- `.gate-claimed` / `.session-claimed` はローカルのみ (非 commit)。capture-5 の untracked
  claim はそのまま保持。
- 追加 run / retry は行っていない。
