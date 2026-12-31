# ts-3 rev2.2 runner-only Phase A 報告

2026-12-31 JST。親 `2eb2965`、`codex/hmx-ts3-rev2-20261231`。
stamp `0x0C2A6014`、schema `0x0C2A5017`、q=6、trials 1。3 バイナリ (skel 1440280 bytes,
host 9910152 bytes, stub 8128 bytes) と digest は rev2 と同一で再ビルドなし。
rev2 / rev2.1 の凍結ファイル・証跡・runner は保存。装置接触 0、追加予算 0、retry 0。Phase B は未判定。

## rev2.1 Phase B BLOCKED の修復 (runner のみ)

[rev2.1 PHASE_B_BLOCKED](../ts3-body-0x0C2A6014-r21/PHASE_B_BLOCKED.md) の全項目を修復した。

1. PREFLIGHT_ONLY の後、claim と gate の前に commit 済み Phase B PASS を必ず検証し、
   gate 内でも再検証。missing_pass は claim 0・gate 呼出 0・adb 0。claim 後 revoke は別ケースで検出。
2. 本番 GATE を literal `/d/npu-gate/gate.sh` に固定し env override を廃止。
   mock は隔離一時コピー内でこの 1 行のみ置換 (置換回数 1 を検証)。
3. 起動直後に EP/SER を unset し、所有権確認成功後のみ OWNED=1 で device dir cleanup。
   継承 EP + wrong_owner で adb 0。
4. body 前に同期で最初の resumed サンプルを取得し内容を検証 (欠落/null は body を実行せず 6)。
   その後 2 秒間隔と body 終了後の最終サンプルを取得し、被覆と連続性を検証。
5. gate 子プロセスの出力を `gate.log` に保存し、成功・停止の双方で `gate_log=` と内容を表示。
6. 引数検査、不変 digest 検査、serial pin (2 プロパティ)、body 前再確認、単回利用 session は維持。

## 検証

- `bash -n` 構文、PREFLIGHT_ONLY ([runner-preflight.txt](runner-preflight.txt))。
- 隔離一時 mock harness (fake gate/git/adb のみ) で 13 ケース PASS
  ([mock-harness.txt](mock-harness.txt)): inner_success (mock body 1 回, stop_status=0, gate.log 表示)、
  prior_session (91)、missing_pass (91, claim/gate/adb 0)、gate_fail (76, adb 0, gate.log 表示)、
  wrong_owner (15, adb 0)、null_resumed / empty_resumed / missing_monitor (6, body 0)、
  revoked_after_claim (91)、revoked_inside_gate (91)、double_entry (91)、inner_double_entry (93)、
  inherited_ep (15, adb 0)。全ケースで gate 外 adb 0。
- [Fast PASS](verify-fast-summary.txt)・[Host PASS](verify-host-summary.txt)。