# Mode 54 rev2.1 runner-only 登録

2026-12-31 JST。親 `a001291`、`codex/hmx-ts3-rev2-20261231`。
stamp `0x0C2A6014`、schema `0x0C2A5017`、q=6、trials 1 は rev2 のまま。
3 バイナリ (skel / host / stub) とその digest は rev2 と同一で変更しない。
rev2 の凍結ファイル・証跡・runner (`scripts/run_ts3_rev2_body.sh`) は保存し置換しない。
build なし、予算追加なし (build/gate/session/identity/body 各 1、retry 0 のまま)。

rev2 の Phase B 独立検証は BLOCKED
([rev2 PHASE_B_BLOCKED](evidence/ts3-body-0x0C2A6014/PHASE_B_BLOCKED.md))。
rev2.1 は runner のみを修復する新登録 `scripts/run_ts3_rev2_1_body.sh`。

## rev2.1 runner の変更点

1. **outer と inner の分離**: outer は引数検査・不変 digest 検査・
   prior-run exclusion (既存 `run_utc.txt` / `body-stdout.txt` / claim / session の存在で停止)・
   claim dir と token の発行のみ。inner (gate 内) は commit 済み Phase B PASS
   (branch, `HEAD:PREVALIDATION.md` の `phase_b=PASS`, runner と記録の diff なし) と
   claim token の完全一致を検証し、`mkdir .session-claimed` による単回利用 session を強制する。
2. **gate を子プロセスとして起動** (exec しない)。gate 取得失敗でも outer が停止証跡を書く。
   gate 失敗 status は `gate_failure.txt` と (inner 未実行時のみ) `run_utc.txt` に記録し、
   inner 成功時の `gate_status.txt` / `run_utc.txt` を上書きしない。
3. **gate 外の adb を禁止**: outer は adb も gate status も呼ばない。cleanup (device dir, gate status) は
   inner (gate 保持中) の終了処理のみ。`TS3_GATE` は mock 専用 override (既定 `/d/npu-gate/gate.sh`)。
4. **body 前の serial pin 再確認**: `ro.serialno` と `ro.boot.serialno` の両方を再取得し
   SHA-256 pin (ASCII、改行なし、生 serial 非掲載) と一致することを確認する。
5. **resumed 内容と 2 秒連続性**: `mResumedActivity` の内容を必須とし、欠落・空・`null` を拒否。
   記録は body 開始前から終了後までを覆い、先頭 <= body 開始、末尾 >= body 終了、
   連続する timestamp の差 <= 3 秒を要求する。
6. 引数検査 (`6 54` の単一実行行、旧 mode 行の不在、全実行行 2) と不変 digest 検査
   (`EXPECT_SHA` / `EXPECT_HOST_SHA` / `EXPECT_STUB_SHA`) は rev2 と同一に維持。

## 証跡

証跡ディレクトリは `docs/evidence/ts3-body-0x0C2A6014-r21/`。
実行時は `.gate-claimed/token`、`gate.log`、`gate_exit_rc.txt` または `gate_failure.txt`、
`run_utc.txt` (start/end, stop_status)、`gate_status.txt`、`identity.txt`、
`body-stdout.txt`、`body-slots.csv`、`body-meta.csv`、`top-resumed.txt`、
`body_start_utc.txt`、`body_end_utc.txt`、`device_dir.txt`、`skel.sha256` を保存する。

## オフライン制御経路の実演

隔離一時ディレクトリの mock harness (fake gate/git/adb のみ、実機・実 gate・実 evidence 不使用、
mock 専用に一時生成、raw serial は実行時引数のみで repo に置かない) で全制御経路を実演する。
`scripts/mock_ts3_rev2_1_runner.sh <owner serial>` が次を検証する。

|ケース|期待|
|---|---|
|inner_success|gate 内で claim/token 一致、body 1 回、stop_status=0、top-resumed 内容あり、gate_status HELD|
|prior_session|既存 `run_utc.txt` で gate 未取得のまま 91|
|missing_pass|commit 済み PASS なしで inner が 91|
|gate_fail|gate が 76 で失敗、outer が `gate_failure.txt` と `run_utc.txt` を記録、adb 0 回|
|wrong_owner|lock project 不一致で inner 15|
|null_resumed / empty_resumed / missing_monitor|resumed 内容の欠落・null で stop_status=6|
|double_entry|同一証跡で再実行は 91|
|inner_double_entry|session 既存で inner 93|

結果は [mock-harness.txt](evidence/ts3-body-0x0C2A6014-r21/mock-harness.txt)。
gate 外 adb は全ケースで 0 回。