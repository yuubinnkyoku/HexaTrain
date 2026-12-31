# Mode 54 rev4.1 runner-only 登録

2027-01-01 JST。親 `3955de33cb7f63a451d4ef05edd44983b512e190`、`codex/hmx-ts3-rev4-20261231`。
stamp `0x0C2A6016`、schema `0x0C2A5019`、q=6、trials 1、Mode 54 は rev4 のまま。
3 バイナリ (skel / host / stub) と digest は rev4 と同一で再ビルドなし (build 0)。
fixture・予測・帯・算術・閾値・metadata 配置・契約も rev4 と同一。
rev1 / rev2 / rev2.1 / rev2.2 / rev3 / rev3.1 / rev4 の登録・証跡・claim・バイナリ・履歴は
保存し置換しない (rev4 は [POSTVALIDATION](evidence/ts3-body-0x0C2A6016/POSTVALIDATION.md) を追加)。
予算は build 0、gate / session / identity / body 各 1、retry 0。

rev4 の Phase D は契約 PASS (`B3_R2_RECT_TRAINSTEP_WITHIN_PREREG_BAND`) だが、body 終了時の
`kill $MON` が background の `sample_once` 実行中に走り、private raw に書いた 19:08:07 の
サンプルが committed `top-resumed.txt` から欠落して 4 秒ギャップとなり STOP_STATUS=6 で
停止した ([PHASE_D_RESULT](evidence/ts3-body-0x0C2A6016/PHASE_D_RESULT.md)、
[POSTVALIDATION](evidence/ts3-body-0x0C2A6016/POSTVALIDATION.md))。独立検証者の判断で
rev4 セッションはクリーン完了として扱わず、rev4.1 で runner のみを修正する新登録。

## rev4.1 runner の変更点 (`scripts/run_ts3_rev4_1_body.sh`)

1. **monitor 停止の修正**: `kill $MON` を廃止。private (ignored) の stop flag ファイル
   `build/ts3-rev41-private/monitor.stop` (開始時 rm) を body 終了後に作成する。
   background ループはサンプル間 (前のサンプル後のループ先頭と sleep 後・サンプル前) に
   flag を確認して終了し、**実行中の `sample_once` は最後まで完走して TR へ追記する**。
   `wait $MON` の後に foreground 最終 `sample_once`。TR 追記が失われない。
   異常終了経路 (`finish`) でも kill せず flag を作成して `wait` する。
2. **証跡ディレクトリ**: `docs/evidence/ts3-body-0x0C2A6016-r41/` (PREVALIDATION.md も
   このディレクトリ)。device 側は `/data/local/tmp/ts3rev4/evidence/ts3-body-0x0C2A6016-r41`。
   gate project は rev4 と同じ `hexatrain-ts3rev4`。DEVDIR は rev4 と同じ
   `/data/local/tmp/ts3rev4`。private raw は `build/ts3-rev41-private/dumpsys-raw.txt`。
3. それ以外の rev4 の安全条件は一切弱めていない: 引数検査 (`6 54` 単一実行行、2 adb 行)、
   不変 digest 検査 (3 バイナリ + parser SHA-256)、新 EVID の commit 済み Phase B PASS
   検証 (claim/gate 前と gate 内)、literal gate `/d/npu-gate/gate.sh` (env override なし)、
   EP/SER unset と OWNED、lock 所有権確認、serial pin 2 プロパティと body 前再確認、
   digest triple + parser digest、strict identity (`build_id_status=MATCH`)、単回利用 session、
   停止証跡、raw dumpsys は private のみ、focus_takeover_count=0、gap <= 3 秒、
   body 開始/終了の被覆、retry 0。
4. 3 バイナリ・parser の SHA-256 は rev4 と同一:
   - skel `e68f30c69de2d8c70c123b0f88b121ff20e18186c6ca6c97759c00c4043ab8a7` (1440280 B)
   - host `ccc794eb687743fe1f8489801419541366b75a91f877a2728790b705e3cddf29` (9910216 B)
   - stub `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1` (8128 B)
   - parser `9d180edfce8df0aaa1095f31f6b8a7ff1ad05ba4952f060715bfad4f34b3a9db`
   - fixture `frozen.json` は rev4 と同一 (SHA256 `0AB17A31…7D8E8BA`)。

## オフライン制御経路の実演

隔離一時ディレクトリの mock harness (fake gate/git/adb のみ、実機・実 gate・実 evidence 不使用、
raw serial は実行時引数のみ) `scripts/mock_ts3_rev4_1_runner.sh <owner serial>`。
PATH は POSIX パス (`pwd`、`pwd -W` 不使用) にして WSL bash と Git Bash の両方で
mock の `git`/`adb`/`gate.sh` が解決されるようにした (rev4 mock の Git Bash での
実ツール誤解決を修正)。

既存ケースを維持し、**body 終了時に遅い dumpsys サンプルが in-flight のケース**
(`inflight_slow_at_body_end`) を追加する。WSL の較正値は dumpsys 遅延 1.4 秒、body 1.1 秒
(Git Bash は `sleep`/プロセス起動オーバーヘッドが ~1 秒/サンプルあるため MSYS 判定で
遅延 0.5 秒、body 1.2 秒、`first_sample_slow` も 0.5 秒を使う)。
- rev4.1: top-resumed は 3 レコード (初回・in-flight・最終) で欠落 0、gap <= 3 秒、
  `TS3_BODY_MONITOR_SAMPLES n=3 focus_takeover_count=0`、STOP_STATUS=0、stop flag は残らない。
- 負の対照 `rev4_inflight_slow_negative_control`: 同じ条件で旧 rev4 runner は
  top-resumed レコード < 3 (欠落) かつ STOP_STATUS=6 になる。
- 証跡 `mock-harness.txt` は WSL bash 実行 (26 ケース PASS)。Git Bash でも 26/26 PASS。

結果は [mock-harness.txt](evidence/ts3-body-0x0C2A6016-r41/mock-harness.txt)。
parser 単体の 49 合成テストは [parser-tests.txt](evidence/ts3-body-0x0C2A6016-r41/parser-tests.txt)。

## 検証

- `bash -n` 構文、PREFLIGHT_ONLY ([runner-preflight.txt](evidence/ts3-body-0x0C2A6016-r41/runner-preflight.txt))。
- [Fast PASS](evidence/ts3-body-0x0C2A6016-r41/verify-fast-summary.txt)・
  [Host PASS](evidence/ts3-body-0x0C2A6016-r41/verify-host-summary.txt)。

## 実行と独立検証

Phase B では独立検証者が lineage、3 バイナリ + parser digest の rev4 不変性、
runner の monitor 停止差分 (kill 廃止・stop flag・in-flight 完走) と rev4 安全条件の不変、
mock の新ケースと負の対照、parser 49 テスト、Fast/Host、文書の整合を独立照合する。
DSH が結果を commit する。承認時だけ `docs/evidence/ts3-body-0x0C2A6016-r41/PREVALIDATION.md` に
独立行 `phase_b=PASS` を記録する。runner は `hexatrain-ts3rev4`、`--min-mem 1`、
identity 6 30 strict、body 6 54 を各 1 回。session、identity、時刻、stdout、slots、meta、
digest、2 秒間隔の top-resumed 記録を保存。識別子やローカルパスは公開前に除外し、
skel/stub バイナリは commit しない。契約不成立はすべて
`B3_R2_RECT_TRAINSTEP_CONTRACT_FAILED`。実行前停止は BLOCKED。契約違反時に数値判定を
行わず、retry 0。
