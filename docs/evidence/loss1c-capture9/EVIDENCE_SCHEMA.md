# loss-1c capture-9 凍結 evidence schema (sanitized)

2027-01-02 JST。capture-9 の実行で `docs/evidence/loss1c-capture9/` に書かれるサニタイズ済み
evidence と、ignored な private 出力の構造を凍結する。raw serial / endpoint / 生の device
テキスト / 生 capture tensor は committed evidence に含めない。

## committed evidence (`docs/evidence/loss1c-capture9/`)

| file | 内容 | 備考 |
| --- | --- | --- |
| `README.md` | 登録内容・hashes・commands・gaps | Phase A |
| `EVIDENCE_SCHEMA.md` | この schema | Phase A |
| `static-checks.txt` | runner/v2 validator 静的チェック結果 | Phase A |
| `validator-v2-fixtures.txt` | v2 validator の native-serialization synthetic fixture 結果 | Phase A |
| `validator-v1-fixtures.txt` | v1 validator fixture 結果 (保存確認) | Phase A |
| `PHASE_B.md` | 独立 Phase B の `phase_b=PASS` 行 | Phase B (runner が要求) |
| `run_utc.txt` | `start_utc`, `test_class`, `end_utc`, `stop_status` | 実行時 |
| `ownership.txt` | lock 所有権の真偽値のみ | 実行時 |
| `gate-log.txt` | gate のログ (tracked `*.log` は禁止のため `.txt`) | 実行時 |
| `gate_exit_rc.txt` / `gate_failure.txt` | gate 終了コード | 実行時 |
| `install-app.txt` / `install-test.txt` | `install -r -t` の出力 | 実行時 |
| `pre_capture_listing.txt` / `post_capture_listing.txt` | app-private `no_backup/loss1c` の UUID 一覧 | 実行時 |
| `instrumentation-stdout.txt` / `instrumentation-stdout-norm.txt` | `am instrument -w -r` 出力と CRLF 正規化版 | 実行時 |
| `instrumentation_start_utc.txt` / `instrumentation_end_utc.txt` | 計測開始/終了 UTC | 実行時 |
| `top-resumed.txt` | `<utc>\|OK\|<adb_rc>\|<user>\|<component>` | 実行時 |
| `session.txt` | runner の stdout/stderr | 実行時 |

- `finish` は device 読みを一切行わない。
- 生の serial / endpoint / ownerid / pid は記録しない (真偽値と sha256 pin のみ)。
- `terminal` は contract-only: `LOSS1C_CAPTURE_SUPPORTED` / `LOSS1C_CAPTURE_CONTRACT_FAILED`、
  infrastructure は `BLOCKED`。accuracy claim や数値 acceptance band は含めない。
- v2 validator は step `effective_lr` の serialized exact 値を要求し、失敗時は
  `step<N>_momentum_serialized_exact` 等の failure 名を返す。

## ignored private 出力

- `build/loss1c-capture9-private/`: `lock-lost`, `monitor.stop`, `dumpsys-raw.txt`,
  `pidof.txt`, `services.txt`, `packages.txt`, `headless-status.txt`, `pre-listing.txt`,
  `post-listing.txt`, `capture-listing.txt`, `validation.txt`, `validation-norm.txt`,
  `validation.json`。
- `build/private-data/loss1c-device-c9/<run-uuid>/`: binary-safe export した `manifest.json` と
  固定 60 ファイル。manifest は schema `loss1c.headless_capture.v1`。
- これらは commit しない。
- capture-9 の claim (`docs/evidence/loss1c-capture9/.gate-claimed/`, `.session-claimed/`) は
  runner 実行時に作成され、commit しない。既存の untracked
  `docs/evidence/loss1c-capture5/.gate-claimed/` と `docs/evidence/loss1c-capture8/.gate-claimed/`
  はそのまま保持する。
