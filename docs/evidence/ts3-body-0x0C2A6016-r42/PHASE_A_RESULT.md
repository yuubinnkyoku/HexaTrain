# ts-3 rev4.2 runner-only Phase A 報告

2027-01-02 JST。親 `3990d58da6b4274fffca93e232941511748336a0`、新 branch
`codex/hmx-ts3-rev42-20270102`。stamp `0x0C2A6016`、schema `0x0C2A5019`、q=6、trials 1、
Mode 54。3 バイナリは rev4 と同一 (skel `e68f30c6…` 1440280 B、host `ccc794eb…` 9910216 B、
stub `04539410…` 8128 B)、parser `9d180edf…` も同一。build 0、gate/session/identity/body/retry
すべて 0。装置接触 0。Phase B は未判定。

## rev4.2 登録内容 (runner のみ、rev4.1 からの最小差分)

`scripts/run_ts3_rev4_2_body.sh` を新規登録する。

1. 新規登録: branch `codex/hmx-ts3-rev42-20270102`、EVID
   `docs/evidence/ts3-body-0x0C2A6016-r42/`、device 側
   `/data/local/tmp/ts3rev4/evidence/ts3-body-0x0C2A6016-r42`、gate project
   `hexatrain-ts3rev42`、private `build/ts3-rev42-private/`、新 claim marker。
2. lock 所有権の確認を `gate.sh status` からローカルロックファイル
   (`/d/npu-gate/.lock` の `project` == `hexatrain-ts3rev42`、`pid` 非空、`ownerid` 非空) の
   読み取りに変更。`gate.sh status` は `OWNED=1` かつローカルファイルで所有権が確認できた
   場合の `finish()` のみが呼ぶ。それ以外は status を呼ばない。単独の `gate status` / `mem`
   は実行しない。
3. それ以外は rev4.1 と同一: 引数検査 (`6 54` 単一実行行、2 adb 行)、不変 digest 検査
   (3 バイナリ + parser)、新 EVID の commit 済み Phase B PASS 検証 (claim/gate 前と gate 内、
   branch `codex/hmx-ts3-rev42-20270102`、RECORD は r42 PREVALIDATION.md)、literal gate
   `/d/npu-gate/gate.sh` (`--min-mem 1`、env override なし) を子として呼ぶ、EP/SER unset と
   OWNED、serial pin と body 前再確認、digest triple、strict identity、単回利用 session、
   停止証跡、raw dumpsys private、takeover 0、gap <= 3 秒、被覆、retry 0、monitor stop
   (stop flag + `wait`、kill なし)。

## 経緯の記録 (実行済みの予算とは分離)

- rev4 Phase D: 契約 PASS だが monitor 停止の競合で 4 秒ギャップ → STOP_STATUS=6。クリーン
  完了として扱わない。
- rev4.1 Phase D: gate 取得試行中に端末到達不能 60 秒 → exit 76、内側 session/identity/body
  0 回 (STOP_STATUS=76)。停止原因が端末到達不能の何に由来するかは**確定していない**。
- 2027-01-01 04:17–04:22 JST の gate 外 adb インシデントの 5 回の identity+body は登録証跡
  から除外し、どの登録の予算にも含めない。
- 2027-01-02 01:24:36–01:24:42 JST の接続のみ診断 (`hexatrain-connect-20270102`) は実 gate
  ロック下で CONNECTIVITY_OK。接続診断であり rev4.2 の予算には含めない。

## 検証 (静的・オフラインのみ)

- `bash -n scripts/run_ts3_rev4_2_body.sh` 構文 PASS。
- rev4.1 → rev4.2 の diff 確認 (変更 +/- 行 71、登録名・branch・EVID・project・private・
  lock 所有権確認の差分)。
- ハッシュ照合: 3 バイナリ + parser + frozen.json が登録値と一致。
- 引数/ガード検査: `6 54` 実行行 1、全 adb 実行行 2、旧 mode 引数 0、gate literal 1、
  `TS3_GATE` override 0、`--min-mem 1` 1、非コメントの `kill $MON` 0、`STOP_FLAG` 9、
  `GATE status` 呼び出し 1 (OWNED かつ lock_owned_by_project のガード付き)。
- `lock_owned_by_project` ヘルパーを合成ロックディレクトリでオフライン単体確認
  (一致→owned、別 project→not owned、ownerid 欠落→not owned)。
- 読み取り専用 ELF チェック: 3 ファイルとも ELF マジック `7f 45 4c 46`、サイズ一致。
- rev4.1 以前の登録・runner・mock・evidence が不変であることを diff で確認。

**未実施 (Phase A では行っていない)**: mock harness、PREFLIGHT_ONLY を含む runner 実行、
Fast/Host の verify suite、gate、adb、build、PASS 記録、Phase D。

詳細は [static-checks.txt](static-checks.txt)。
