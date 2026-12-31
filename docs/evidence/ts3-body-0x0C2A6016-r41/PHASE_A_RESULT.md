# ts-3 rev4.1 runner-only Phase A 報告

2027-01-01 JST。親 `3955de33cb7f63a451d4ef05edd44983b512e190`、`codex/hmx-ts3-rev4-20261231`。
stamp `0x0C2A6016`、schema `0x0C2A5019`、q=6、trials 1、Mode 54。
3 バイナリは rev4 と同一 (skel `e68f30c6…` 1440280 B、host `ccc794eb…` 9910216 B、
stub `04539410…` 8128 B)、parser `9d180edf…` も同一。build 0、gate/session/identity/body/retry
すべて 0。装置接触 0。Phase B は未判定。

## rev4 Phase D 停止の修復 (runner のみ)

rev4 は契約 PASS (`B3_R2_RECT_TRAINSTEP_WITHIN_PREREG_BAND`) だが、body 終了時の `kill $MON` が
background の `sample_once` 実行中に走り、private raw に書いた 19:08:07 サンプルが committed
`top-resumed.txt` から欠落して 4 秒ギャップとなり STOP_STATUS=6 で停止した
([POSTVALIDATION](../ts3-body-0x0C2A6016/POSTVALIDATION.md))。rev4.1 は runner のみを差し替える。

1. **monitor 停止の修正**: `scripts/run_ts3_rev4_1_body.sh` は `kill $MON` を廃止。private の
   stop flag `build/ts3-rev41-private/monitor.stop` (開始時 rm) を body 終了後に作成。
   background ループはサンプル間 (ループ先頭と sleep 後・サンプル前) に flag を確認して終了し、
   実行中の `sample_once` は最後まで完走して `top-resumed.txt` へ追記する。`wait $MON` の後に
   foreground 最終 `sample_once`。異常終了経路 (`finish`) でも kill せず flag を作成して `wait`。
2. **証跡ディレクトリ**: `docs/evidence/ts3-body-0x0C2A6016-r41/`。device 側は
   `/data/local/tmp/ts3rev4/evidence/ts3-body-0x0C2A6016-r41`。gate project は rev4 と同じ
   `hexatrain-ts3rev4`、DEVDIR は rev4 と同じ `/data/local/tmp/ts3rev4`、private raw は
   `build/ts3-rev41-private/dumpsys-raw.txt`。
3. **安全条件の維持**: 引数検査 (2 adb 行、`6 54` 単一実行行)、不変 digest 検査 (3 バイナリ +
   parser SHA-256)、新 EVID の commit 済み Phase B PASS 検証 (claim/gate 前と gate 内)、
   literal gate `/d/npu-gate/gate.sh` (env override なし)、EP/SER unset と OWNED、lock 所有権、
   serial pin 2 プロパティと body 前再確認、digest triple、strict identity、単回利用 session、
   停止証跡、raw dumpsys は private のみ、focus_takeover_count=0、gap <= 3 秒、body 開始/終了の
   被覆、retry 0。rev4 から弱めた条件はない。

## 検証

- `bash -n` 構文 PASS、PREFLIGHT_ONLY PASS ([runner-preflight.txt](runner-preflight.txt)、
  `6 54` 単一実行行 line 426)。
- parser 49 合成テスト PASS ([parser-tests.txt](parser-tests.txt)、rev4 と同一内容)。
- [mock harness](mock-harness.txt): `scripts/mock_ts3_rev4_1_runner.sh`。既存 24 ケース +
  新ケース `inflight_slow_at_body_end` + 負の対照 `rev4_inflight_slow_negative_control`。
  - 新ケース (dumpsys 遅延 1.4 秒、body 1.1 秒): body 終了時に background の遅い dumpsys
    サンプルが in-flight。rev4.1 は top-resumed 3 レコード (初回・in-flight・最終) で欠落 0、
    gap <= 3 秒、`TS3_BODY_MONITOR_SAMPLES n=3 focus_takeover_count=0`、STOP_STATUS=0、
    stop flag は残らない。
  - 負の対照: 同じ条件で旧 rev4 runner (`kill $MON`) は top-resumed レコード 2 (< 3、欠落) かつ
    STOP_STATUS=6 となる。
  - mock は PATH を POSIX パス (`pwd`) にして WSL bash と Git Bash の両方で mock の
    `git`/`adb`/`gate.sh` が解決される (rev4 mock の `pwd -W` による実ツール誤解決を修正)。
  - 証跡 `mock-harness.txt` は WSL bash 実行の結果 (26 ケース PASS)。Git Bash でも 26/26 PASS:
    Git Bash は `sleep`/プロセス起動オーバーヘッドが ~1 秒/サンプルあるため、タイミング依存の
    2 ケース (`first_sample_slow`、`inflight_slow_at_body_end`) は MSYS 判定で短い遅延を使う
    (WSL は初回遅延 2 秒、in-flight 遅延 1.4 秒 / body 1.1 秒の較正値)。詳細は mock-harness.txt
    の注記。
- [Fast PASS](verify-fast-summary.txt)・[Host PASS](verify-host-summary.txt)。
- 3 バイナリ + parser のハッシュは rev4 の Phase D 実機 digest と一致 (変更なし)。
