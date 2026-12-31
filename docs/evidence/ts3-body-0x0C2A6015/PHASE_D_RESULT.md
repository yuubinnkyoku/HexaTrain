# ts-3 rev3 Phase D 実機結果 (停止)

**STOP_STATUS=6 (body 前の top-resumed サンプル無効)**。契約不成立。数値解釈なし。
Phase E なし、retry なし。登録済みの 1 予算 (gate / session / identity / body 各 1) を消費した。
body は未実行。

## 実行

- 対象: `codex/hmx-ts3-rev3-20261231`。Phase B PASS `e5b137d` (親 `4ea4dfc`)。
  stamp `0x0C2A6015`、schema `0x0C2A5018`、q=6、trials 1、Mode 54。
- 登録 runner `scripts/run_ts3_rev3_body.sh` を 1 回だけ実行。Git Bash から
  literal gate `/d/npu-gate/gate.sh with --project hexatrain-ts3rev3 --min-mem 1` 経由。
  別 ADB なし、別 gate なし、build なし、mock 環境変数なし。
- gate 取得 1、session 1、identity 1 (PASS)、body 0 (未実行)、retry 0。
- UTC 2026-12-31 13:48:48–13:49:04。gate は実行後に解放済み (lock: free)。
- 実行前検査: Phase B PASS commit 確認 (claim/gate 前と gate 内)、claim token 一致、
  lock owner 一致、online endpoint 1 (所有者 serial pin SHA-256 一致)、active run なし、
  deploy 後の 3 バイナリ device digest 一致 (skel `d2f43ea6…` / host `fb8d31ff…` /
  stub `04539410…`)。
- strict identity (6 30 -strict-build-id): `IDENTITY_OK=PASS`、`build_id_status=MATCH`、
  dsp_build_id=0x0c2a6015、dsp_identity=MATCH、close_status=0、exit_code=0。
  host は rev3 の bare basename リンクにより起動成功。
- body 前の serial pin 再確認: `TS3_BODY_SERIAL_RECHECK_OK`。

## 停止原因

body 実行前の同期 top-resumed サンプル (`dumpsys activity activities` の
`mResumedActivity`) が空内容で返り、runner の事前検証が fail closed で停止した
(STOP_STATUS=6)。記録は `top-resumed.txt` の 1 行 `<utc>|` (内容なし)。
body は起動しておらず、slots/meta は生成されていない。

## 結果と扱い

- 数値 (slots / meta) は生成されていない。body 未実行のため relL2・帯判定・収束はなし。
- 契約判定なし (body 前停止)。数値解釈禁止。Phase E は行わない。
- focus takeover 監視は body 未到達のため未取得。
- 予算 (build/gate/session/identity/body 各 1、retry 0) は消費済み。retry なし。
  次回は新規登録が必要 (runner の top-resumed サンプル取得方法の見直しを含む)。

## 証跡

- [session.txt](session.txt) (ローカルパス・PID・一覧を除去した公開用)
- [gate-log.txt](gate-log.txt) (同上)、[gate_status.txt](gate_status.txt) (PID は `<redacted>`)、
  [identity.txt](identity.txt)、[device_dir.txt](device_dir.txt)、[run_utc.txt](run_utc.txt)、
  [gate_exit_rc.txt](gate_exit_rc.txt)、[top-resumed.txt](top-resumed.txt)
- 登録済みバイナリの SHA-256 は rev3 の `skel.sha256` / `host.sha256` / `stub.sha256` と同じ。
- 生の private 原本 (sanitize 前の session/gate.log/gate_status、claim token を含む
  `.gate-claimed` / `.session-claimed`) はローカルの `build/ts3-phase-d-private-rev3/` に保存し、
  commit しない。