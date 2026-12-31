# ts-3 rev2.1 runner-only Phase A 報告

2026-12-31 JST。親 `a001291`、`codex/hmx-ts3-rev2-20261231`。
stamp `0x0C2A6014`、schema `0x0C2A5017`、q=6、trials 1。3 バイナリ (skel 1440280 bytes,
host 9910152 bytes, stub 8128 bytes) と digest は rev2 と同一で再ビルドなし。
rev2 の凍結ファイル・証跡・runner は保存。装置接触 0、build/gate/session/identity/body 追加 0、
retry 0。Phase B は未判定。

## rev2 Phase B BLOCKED の修復 (runner のみ)

[rev2 PHASE_B_BLOCKED](../ts3-body-0x0C2A6014/PHASE_B_BLOCKED.md) の runner 項目を修復した。

1. outer の prior-run exclusion と inner の commit 済み Phase B PASS + claim/token 完全一致 +
   単回利用 session (`mkdir .session-claimed`) を分離。outer が `run_utc.txt` を先に作って
   inner が拒否する経路を廃止。
2. gate を `exec` せず子プロセスとして起動し、取得失敗時も outer が `gate_failure.txt` と
   `run_utc.txt` を書く。inner 成功時の `gate_status.txt` / `run_utc.txt` は上書きしない。
3. outer は adb も gate status も呼ばない。cleanup (device dir / gate status) は gate 保持中の
   inner 終了処理のみ。
4. body 直前に `ro.serialno` / `ro.boot.serialno` の両方を再取得し SHA-256 pin を再確認。
5. resumed 内容の欠落・空・`null` を拒否し、記録が body 開始前から終了後までを覆うこと
   (先頭 <= 開始、末尾 >= 終了、連続差 <= 3 秒) を検証。
6. 引数検査 (`6 54` 単一実行行・旧 mode 行なし・全実行行 2) と不変 digest 検査は維持。

## 検証

- `bash -n` 構文、PREFLIGHT_ONLY 引数検査 ([runner-preflight.txt](runner-preflight.txt))。
- 隔離一時 mock harness (fake gate/git/adb のみ) で 10 ケース PASS
  ([mock-harness.txt](mock-harness.txt)): inner_success (mock body 1 回, stop_status=0)、
  prior_session (91)、missing_pass (91)、gate_fail (76, adb 0)、wrong_owner (15)、
  null_resumed / empty_resumed / missing_monitor (6)、double_entry (91)、inner_double_entry (93)。
  全ケースで gate 外 adb 0。
- [Fast PASS](verify-fast-summary.txt)・[Host PASS](verify-host-summary.txt)。