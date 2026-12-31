# ts-3 rev2.2 Phase D 実機結果 (停止)

**STOP_STATUS=12 (identity 実行不能)**。契約不成立。数値解釈なし。Phase E なし、retry なし。
登録済みの 1 予算 (gate / session / identity / body 各 1) を消費した。

## 実行

- 対象: `codex/hmx-ts3-rev2-20261231`。Phase B PASS `f0408ff`、実行対象 `f1aaa18`。
  stamp `0x0C2A6014`、schema `0x0C2A5017`、q=6、trials 1、Mode 54。
- 登録 runner `scripts/run_ts3_rev2_2_body.sh` を 1 回だけ実行。
  Git Bash から literal gate `/d/npu-gate/gate.sh with --project hexatrain-ts3rev2 --min-mem 1` 経由。
  別 ADB なし、別 gate なし、build なし、mock 環境変数なし。
- gate 取得 1、session 1、identity 1 回試行、body 0 (未到達)、retry 0。
- UTC 2026-12-31 12:58:17–12:58:29。gate は実行後に解放済み (lock: free)。
- 実行前検査: Phase B PASS commit 確認、claim/session なし、gate free、3 バイナリ SHA-256 一致。
- 実行中の確認: claim token 一致、commit 済み PASS 再検証、lock owner 一致、
  online endpoint 1 (所有者 serial pin SHA-256 一致)、active run なし、
  deploy 後の 3 バイナリ device digest 一致 (skel `0f25a8f9…` / host `2ce9e10e…` / stub `04539410…`)。
- identity (6 30 -strict-build-id) の実行で host が起動できず停止。

## 停止原因

identity の host 実行が次のエラーで rc=1:

`CANNOT LINK EXECUTABLE "./hexatrain_hmx_acc_residual_test": library "build\n1host\libhexatrain_hmx_acc_residual.so" not found: needed by main executable`

登録済み host バイナリ (SHA-256 `2ce9e10ea4c9b1d833073bc120a2fb457e072cc28df97cd0d513279cf922982b`) の
DT_NEEDED が `build\n1host\libhexatrain_hmx_acc_residual.so` (相対パス・バックスラッシュ) になっており、
device 上では `libhexatrain_hmx_acc_residual.so` (DEV dir に push 済み) を解決できない。
ts-2 の host は `libhexatrain_hmx_acc_residual.so` を DT_NEEDED に持つ。これは登録済みバイナリの
ビルド時リンク指定の問題であり、runner の実行手順・環境の問題ではない。
device 上には skel/stub/host と DEV evidence ディレクトリが残っている (body 未実行)。

## 結果と扱い

- 数値 (slots / meta) は生成されていない。body 未実行のため relL2・帯判定・収束はなし。
- 契約判定なし (identity 停止)。数値解釈禁止。Phase E は行わない。
- 予算 (build/gate/session/identity/body 各 1、retry 0) は消費済み。retry なし。
  次回は新規登録 (host バイナリのリンク修正を含む新ビルドと新 stamp/schema) が必要。
- focus takeover 監視 (2 秒 top-resumed) は body 到達前に停止したため未取得。

## 証跡

- [session.txt](session.txt) (ローカルパス・PID・一覧を除去した公開用)
- [gate-log.txt](gate-log.txt) (同上)、[gate_status.txt](gate_status.txt) (PID は `<redacted>`)、
  [identity.txt](identity.txt)、[device_dir.txt](device_dir.txt)、[run_utc.txt](run_utc.txt)、
  [gate_exit_rc.txt](gate_exit_rc.txt)
- 登録済みバイナリの SHA-256 は rev2.2 の `skel.sha256` / `host.sha256` / `stub.sha256` と同じ。
- 生の private 原本 (sanitize 前の session/gate.log/gate_status、claim token を含む
  `.gate-claimed` / `.session-claimed`) はローカルの `build/ts3-phase-d-private/` に保存し、
  commit しない。