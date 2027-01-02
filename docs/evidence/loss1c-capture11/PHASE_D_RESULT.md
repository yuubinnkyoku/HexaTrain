# loss-1c capture-11 Phase D 結果 (gate 取得、instrumentation PASS、export OK、contract terminal SUPPORTED)

2027-01-02 JST。branch `codex/hmx-loss1c-capture7-20270102`、Phase B PASS 記録コミット
`30be793a8eacd6efeb15a7ffe5d1f221e1d6cff6` (親 `1cfa2bcc0038fd150ea18e996740aeb6595b4e4b`)。
承認済み Phase D を capture-11 runner (`scripts/run_loss1c_capture11.sh`) で **1 回だけ**実行した。
retry なし。数値解釈・accuracy claim なし。

## 結果

- 実行: `bash scripts/run_loss1c_capture11.sh > docs/evidence/loss1c-capture11/session.txt 2>&1`
- `RUNNER_EXIT=0`、`LOSS1C_CAPTURE11_SESSION_COMPLETE STOP_STATUS=0`
- terminal: `LOSS1C_CAPTURE_SUPPORTED` (contract-only)
- 予算使用: gate 1、session 1、identity check 1、identity recheck 1、instrumentation 1、retry 0。
- gate 取得: あり (`gate-log.txt`, `gate_exit_rc=0`)。
- active run: CLEAR。install: app/test とも Success、installed APK hash 一致。
- instrumentation: 1 回実行、`OK (1 test)`、`INSTRUMENTATION_CODE: -1` (PASS)。
- monitor: n=5、focus_takeover_count=0、first_start_us=1798863506577739、
  body_start_us=1798863508493747、body_end_us=1798863513409392。全 interval <= 3s、
  no regression、coverage OK。
- capture: 新規 UUID `run-9fceeca5-7668-432b-94a5-7cb6d9ffa685` を検出し export
  (`build/private-data/loss1c-device-c11/<uuid>/` に manifest + 60 files、ignored)。
- export manifest sha256 `bb8a0fe600735301a8f950fb56de1a42a00f16725238c69a3d26835bc893f8e1`。
- offline validator: `LOSS1C_CAPTURE_SUPPORTED` (contract-only)。数値・テンソルの解釈は行わない。

## 証跡

- 生出力の原本は ignored な `build/loss1c-capture11-private/originals/` に保存。
- committed の Phase D evidence はローカル絶対パス・ユーザー名・第三者 package 名を
  sanitize 済み (`<repo>/`, `<user>`, `<third-party-package>/<third-party-activity>`)。
- raw dumpsys 等の生 device テキストは `build/loss1c-capture11-private/` (ignored) のみ。
- `.gate-claimed` / `.session-claimed` はローカルのみ (非 commit)。capture-5/8/9 の untracked
  claim はそのまま保持。
- 追加 run / retry は行っていない。
