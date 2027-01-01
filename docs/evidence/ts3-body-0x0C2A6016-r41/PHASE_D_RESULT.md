# ts-3 rev4.1 Phase D 実行結果 (gate 取得前停止)

**STOP_STATUS=76** (gate `GATE_MEM_LOW`)。gate の取得試行中に端末到達不能が 60 秒続いたため
gate が断念し、**identity も body も実行されていない**。契約は成立しておらず、
公式 terminal は記録しない。数値解釈は行わない。

## 実行

- 対象: `codex/hmx-ts3-rev4-20261231`、Phase B PASS `8d346aa` (親 `e460ddb`)。
  stamp `0x0C2A6016`、schema `0x0C2A5019`、mode 54、q=6、trials 1。
- 登録 runner `scripts/run_ts3_rev4_1_body.sh` を 1 回だけ実行。Git Bash から literal gate
  `/d/npu-gate/gate.sh with --project hexatrain-ts3rev4 --min-mem 1` 経由。
  別 ADB なし、別 gate なし、build なし、mock 環境変数なし。retry 0。
- 実行 UTC 2027-01-01T15:22:42Z (JST 2027-01-02 00:22)。gate ACQUIRE 00:21:46 JST、
  MEM_UNREACHABLE 00:22:41 JST、RELEASE 00:22:41 JST。
- 回数: gate 取得試行 1 (76 で断念)、session 0、identity 0、body 0、retry 0。
  gate は保持されなかった (lock は free に戻った)。
- 使用バイナリ (登録値、未実行): skel `e68f30c6…`、host `ccc794eb…`、stub `04539410…`、
  parser `9d180edf…`。
- 実行前検査: 引数 preflight PASS (`6 54` 単一実行行 line 426)、hash preflight PASS、
  新 EVID の commit 済み Phase B PASS 確認 PASS (claim 前)、claim token 一致。
- gate 出力: `[gate] GATE_MEM_LOW: 端末到達不能のまま60秒経過のため断念 (min-mem=1GB)`。
  `gate status`: `lock: free`、`token: (none)`、`mem: 端末到達不能（adbを確認）`。

## 停止理由

- gate が端末に到達できず (MemAvailable 読み取り不能)、`--min-mem 1` を 60 秒待っても
  回復しなかったため exit 76 で断念した。gate のロックは取得・解放されており、端末への
  adb 操作は実行されていない。
- 予算: gate 取得試行 1 を消費。retry 0。再実行なし。Phase E は独立検証者の指示を待つ。

## 証跡

- [session.txt](session.txt) (ローカルパス除去)、[gate-log.txt](gate-log.txt) (gate 出力)、
  [gate_failure.txt](gate_failure.txt)、[run_utc.txt](run_utc.txt)。
- 生の private 原本 (claim token を含む) はローカルの `build/ts3-phase-d-private-r41/` に保存し、
  commit しない。
