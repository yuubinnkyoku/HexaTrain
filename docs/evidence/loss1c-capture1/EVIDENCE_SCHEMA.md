# loss-1c capture-1 凍結 evidence schema (sanitized)

2027-01-02 JST。capture-1 の実行で `docs/evidence/loss1c-capture1/` に書かれる
サニタイズ済み evidence と、ignored な private 出力の構造を凍結する。raw serial /
endpoint / 生の device テキスト / 生 capture tensor は committed evidence に含めない。

## committed evidence (`docs/evidence/loss1c-capture1/`)

| file | 内容 | 備考 |
| --- | --- | --- |
| `README.md` | 登録内容・hashes・commands・gaps | Phase A で作成 |
| `EVIDENCE_SCHEMA.md` | この schema | Phase A で作成 |
| `static-checks.txt` | runner 静的チェック結果 | Phase A で作成 |
| `validator-fixtures.txt` | validator synthetic fixture / negative 結果 | Phase A で作成 |
| `PHASE_B.md` | 独立 Phase B の `phase_b=PASS` 行 | Phase B で追加 (runner が要求) |
| `run_utc.txt` | `start_utc`, `test_class`, `end_utc`, `stop_status` | 実行時 |
| `ownership.txt` | lock 所有権の真偽値のみ (raw pid/ownerid なし) | 実行時 |
| `gate.log` | gate のログ | 実行時 |
| `gate_exit_rc.txt` / `gate_failure.txt` | gate 終了コード | 実行時 |
| `install-app.txt` / `install-test.txt` | `install -r -t` の出力 (Success 行のみ確認) | 実行時 |
| `pre_capture_listing.txt` / `post_capture_listing.txt` | app-private `no_backup/loss1c` の UUID 名一覧 | 実行時 |
| `instrumentation-stdout.txt` | `am instrument -w -r` の生出力 (class/method 名のみ含む) | 実行時 |
| `instrumentation_start_utc.txt` / `instrumentation_end_utc.txt` | 計測開始/終了 UTC | 実行時 |
| `top-resumed.txt` | `<utc>\|OK\|<adb_rc>\|<user>\|<component>` のサニタイズ record | 実行時 |
| `session.txt` | runner の stdout/stderr | 実行時 |

- `top-resumed.txt` の `component` は foreground activity の package/component 名で、
  生の device テキスト (raw dumpsys) は `build/loss1c-capture1-private/dumpsys-raw.txt`
  (ignored) のみに置く。
- 生の serial / endpoint / ownerid / pid は一切記録しない (真偽値と sha256 pin のみ)。
- `terminal` は contract-only: `LOSS1C_CAPTURE_SUPPORTED` /
  `LOSS1C_CAPTURE_CONTRACT_FAILED`、infrastructure は `BLOCKED`。accuracy claim や
  数値 acceptance band は含めない。

## ignored private 出力

- `build/loss1c-capture1-private/`: `lock-lost`, `monitor.stop`, `dumpsys-raw.txt`,
  `validation.txt`, `validation.json`。
- `build/private-data/loss1c-device/<run-uuid>/`: 実行後に binary-safe export した
  `manifest.json` と固定 60 ファイル (`step{1,2}.{pre_w,pre_momentum,gradient,post_w,post_momentum}.{wq,wk,wv,wo,ffn_w1,ffn_w2}.f32`)。
  manifest は schema `loss1c.headless_capture.v1`、`flags` (`host_only=false`,
  `qnn_evidence=true`, `qnn_comparison=true`, `synthetic_only=true`,
  `numerical_terminal=false`, `capture_adapter=true`)、`provenance` (model, seed,
  initializer, stream, batches, batch_size, tokens, effective_lr, momentum, nesterov,
  ns_steps, note)、`steps[2]` (step, batch_ids, loss, effective_lr, status, qnn, hvx,
  tensors[30])。tensor record は name/file/role/suffix/layer/shape/fan_out/fan_in/
  elements/offset/bytes/sha256。
- これらは commit しない (`build/private-data/` は ignored)。

## validator terminal と exit code

- `LOSS1C_CAPTURE_SUPPORTED` exit 0: 全 contract 検査 PASS。
- `LOSS1C_CAPTURE_CONTRACT_FAILED` exit 1: manifest/tensor の contract 違反。
- `BLOCKED` exit 2: capture dir / manifest / loss-1a reference が読めない等の
  infrastructure 問題。
