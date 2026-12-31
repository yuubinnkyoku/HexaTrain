# ts-3 rev3.1 Phase D 実機結果 (停止)

**STOP_STATUS=6 (body 後の top-resumed 検証で停止)、body は 1 回実行され契約 FAIL
(`B3_R2_RECT_TRAINSTEP_CONTRACT_FAILED`、first_bad=iters)**。数値解釈なし。Phase E なし、retry なし。
登録済みの 1 予算 (gate / session / identity / body 各 1) を消費した。

## 実行

- 対象: `codex/hmx-ts3-rev3-20261231`。Phase B PASS `ac6d4cf` (親 `bd70bad`)。
  stamp `0x0C2A6015`、schema `0x0C2A5018`、q=6、trials 1、Mode 54。
- 登録 runner `scripts/run_ts3_rev3_1_body.sh` と監視パーサ `scripts/ts3_top_resumed_parser.sh`
  (SHA-256 `9d180edf…`) を 1 回だけ実行。Git Bash から literal gate
  `/d/npu-gate/gate.sh with --project hexatrain-ts3rev3 --min-mem 1` 経由。
  別 ADB なし、別 gate なし、build なし、mock 環境変数なし。
- gate 取得 1、session 1、identity 1 (PASS)、body 1 (rc=8)、retry 0。
- UTC 2026-12-31 16:11:52–16:12:20。gate は実行後に解放済み (lock: free)。
- 実行前検査: Phase B PASS commit 確認 (claim/gate 前と gate 内)、claim token 一致、
  lock owner 一致、online endpoint 1 (所有者 serial pin SHA-256 一致)、active run なし、
  deploy 後の 3 バイナリ device digest 一致 (skel `d2f43ea6…` / host `fb8d31ff…` /
  stub `04539410…`)、parser digest 一致。
- strict identity (6 30 -strict-build-id): `IDENTITY_OK=PASS`、`build_id_status=MATCH`、
  dsp_build_id=0x0c2a6015、close_status=0、exit_code=0。body 前 serial pin 再確認 OK。

## 停止原因

1. **body 契約 FAIL**: body (6 54) は rc=8 で終了。`ts3_contract=FAIL first_bad=iters`、
   `ts3_label=B3_R2_RECT_TRAINSTEP_CONTRACT_FAILED`。metadata の `COMPLETED_ITERS` が
   0 で `ITERS`=24 と不一致。rpc_status=0、capture=1、guards/guard echo/address_gate/cleanup/
   restore/coverage (P 384 / B 768)/build_id は一致しているが、契約は不成立。
2. **monitor 検証失敗 (STOP_STATUS=6)**: top-resumed は 5 サンプル
   (16:12:06, 10, 12, 14, 17)、全て `OK|0`、focus_takeover_count=0 だが、最初のサンプル
   (16:12:06、body 開始前の同期) から次のサンプル (16:12:10) までの間隔が 4 秒 (> 3 秒) で
   検証が失敗。原因は runner の background ループ初期化: 同期サンプルの dumpsys が約 2 秒
   かかるため、ループ開始時 (サンプル終了後) に `last_start_ns` を設定すると次回期限が
   +2 秒後になり、サンプル開始時刻の間隔が 4 秒になる。mock の slow_dumpsys (0.4 秒) では
   顕在化しなかった。次回は同期サンプル開始時刻をループの基準にする必要がある。

## 結果と扱い

- 契約不成立のため数値解釈を行わない (relL2・帯判定・収束は未評価)。
- body は 1 回実行済み。retry なし。予算 (build 0、gate/session/identity/body 各 1) は消費済み。
- Phase E なし。次回は新規登録が必要 (監視スケジュール修正と COMPLETED_ITERS 不一致の原因調査)。

## 証跡

- [session.txt](session.txt) (ローカルパス・PID・一覧・private app 識別子を除去)
- [gate-log.txt](gate-log.txt) (同上)、[gate_status.txt](gate_status.txt) (PID `<redacted>`)、
  [identity.txt](identity.txt)、[device_dir.txt](device_dir.txt)、[run_utc.txt](run_utc.txt)、
  [gate_exit_rc.txt](gate_exit_rc.txt)、[top-resumed.txt](top-resumed.txt)
  (timestamp/status/adb rc を保持し user/component は `<redacted>`)、
  [body-stdout.txt](body-stdout.txt)、[body-slots.csv](body-slots.csv)、[body-meta.csv](body-meta.csv)
  (数値キャプチャ、private 情報なし)。
- 登録バイナリと parser の SHA-256 は `skel.sha256` / `host.sha256` / `stub.sha256` /
  `parser.sha256` の通り (変更なし)。
- 生の private 原本 (sanitize 前の session/gate.log/gate_status/top-resumed、claim token を含む
  `.gate-claimed` / `.session-claimed`、生 dumpsys 出力) はローカルの
  `build/ts3-phase-d-private-r31/` と `build/ts3-rev31-private/` に保存し、commit しない。