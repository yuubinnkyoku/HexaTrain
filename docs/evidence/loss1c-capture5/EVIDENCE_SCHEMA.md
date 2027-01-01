# loss-1c capture-5 凍結 evidence schema (sanitized)

2027-01-02 JST。capture-5 の実行で `docs/evidence/loss1c-capture5/` に書かれるサニタイズ済み
evidence と、ignored な private 出力の構造を凍結する。raw serial / endpoint / 生の device
テキスト / 生 capture tensor は committed evidence に含めない。

## committed evidence (`docs/evidence/loss1c-capture5/`)

| file | 内容 | 備考 |
| --- | --- | --- |
| `README.md` | 登録内容・hashes・commands・gaps | Phase A |
| `EVIDENCE_SCHEMA.md` | この schema | Phase A |
| `static-checks.txt` | runner 静的チェック結果 | Phase A |
| `path-smoke.txt` | Git Bash MSYS_NO_PATHCONV=1 の pure CLI smoke 結果 | Phase A |
| `helper-fixtures.txt` | helper v2 の pure offline test 結果 | Phase A |
| `validator-fixtures.txt` | validator synthetic fixture / negative 結果 | Phase A |
| `PHASE_B.md` | 独立 Phase B の `phase_b=PASS` 行 | Phase B (runner が要求) |
| `run_utc.txt` | `start_utc`, `test_class`, `end_utc`, `stop_status` | 実行時 |
| `ownership.txt` | lock 所有権の真偽値のみ (raw pid/ownerid なし) | 実行時 |
| `gate.log` | gate のログ | 実行時 |
| `gate_exit_rc.txt` / `gate_failure.txt` | gate 終了コード | 実行時 |
| `install-app.txt` / `install-test.txt` | `install -r -t` の出力 | 実行時 |
| `pre_capture_listing.txt` / `post_capture_listing.txt` | app-private `no_backup/loss1c` の UUID 一覧 (pre は `# MISSING_ROOT` sentinel 可) | 実行時 |
| `instrumentation-stdout.txt` | `am instrument -w -r` の生出力 | 実行時 |
| `instrumentation-stdout-norm.txt` | CRLF 正規化後の出力 (検証対象) | 実行時 |
| `instrumentation_start_utc.txt` / `instrumentation_end_utc.txt` | 計測開始/終了 UTC | 実行時 |
| `top-resumed.txt` | `<utc>\|OK\|<adb_rc>\|<user>\|<component>` | 実行時 |
| `session.txt` | runner の stdout/stderr | 実行時 |

- `finish` は device 読みを一切行わず、local evidence のみを書く。
- 生の serial / endpoint / ownerid / pid は記録しない (真偽値と sha256 pin のみ)。
- `terminal` は contract-only: `LOSS1C_CAPTURE_SUPPORTED` / `LOSS1C_CAPTURE_CONTRACT_FAILED`、
  infrastructure は `BLOCKED`。accuracy claim や数値 acceptance band は含めない。

## ignored private 出力

- `build/loss1c-capture5-private/`: `lock-lost`, `monitor.stop`, `dumpsys-raw.txt`,
  `pidof.txt`, `services.txt`, `packages.txt`, `headless-status.txt`, `pre-listing.txt`,
  `post-listing.txt`, `capture-listing.txt`, `validation.txt`, `validation-norm.txt`,
  `validation.json`。
- `build/private-data/loss1c-device-c5/<run-uuid>/`: binary-safe export した `manifest.json` と
  固定 60 ファイル。manifest は schema `loss1c.headless_capture.v1`、`flags`、`provenance`、
  `steps[2]` (step, batch_ids, loss, effective_lr, status, qnn, hvx, tensors[30])。
- これらは commit しない。

## validator terminal と exit code

- `LOSS1C_CAPTURE_SUPPORTED` exit 0: 全 contract 検査 PASS。
- `LOSS1C_CAPTURE_CONTRACT_FAILED` exit 1: manifest/tensor の contract 違反。
- `BLOCKED` exit 2: capture dir / manifest / loss-1a reference が読めない等の infrastructure 問題。
