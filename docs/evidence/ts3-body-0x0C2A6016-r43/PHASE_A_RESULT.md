# ts-3 rev4.3 runner-only Phase A 報告

2027-01-02 JST。親 `08a25ddc47520aac1543fccbbe8cc297213abc2c`、branch
`codex/hmx-ts3-rev42-20270102`。stamp `0x0C2A6016`、schema `0x0C2A5019`、q=6、trials 1、
Mode 54。3 バイナリは rev4 と同一 (skel `e68f30c6…` 1440280 B、host `ccc794eb…` 9910216 B、
stub `04539410…` 8128 B)、parser `9d180edf…` も同一。build 0、gate/session/identity/body/retry
すべて 0。装置接触 0。Phase B は未判定。

## rev4.2 Phase B BLOCKED の修復 (runner のみ)

独立 Phase B は rev4.2 を gate 取得前に BLOCKED した: 行 84 の cleanup adb ls が古い OWNED
のみを見て lock 所有権確認の前にあり、`project` + 非空 `pid`/`ownerid` では同一プロジェクト
へのロック置換を検出できない。rev4.3 は `scripts/run_ts3_rev4_3_body.sh` を新規登録する。

1. **lock 所有権のピン留め**: `$PPID` (直接 Git Bash 子の親 = 実際の gate PID) を
   `PINNED_PID`、lock の `ownerid` を `PINNED_OWNERID`、`project` を `PINNED_PROJECT` に固定。
   `project` == 固定 project、`pid` == `$PPID`、`ownerid` == 固定 ownerid かつ
   `^<PPID>\.[0-9]+$` を要求し、不一致は STOP 15 (adb なし)。同一プロジェクト置換も検出。
2. **単一の検査付きラッパー `gadb`**: 内側の全 adb 呼び出し (monitor の dumpsys、identity、
   body、cleanup を含む) を `gadb` 経由に統一。コマンド直前に lock フィールドを再読込し、
   不一致なら adb を実行せず `lock-lost` マーカーを立てて `exit 70` (finish 内は return 70)。
3. **lock 喪失はセッション無効**: `lock-lost` マーカーがあれば `finish` は `stop_status=15`。
   cleanup は `lock_pin_ok` かつ `gadb` 再確認を通った場合のみ。喪失後は端末アクセスなし。
4. **gate status 完全排除**: `gate.sh status` は一切呼ばない。サニタイズ済みローカル所有権
   真偽値を `ownership.txt` に記録 (生の pid/ownerid は記録しない)。
5. **引数検査 regex 更新**: `gadb` 行を数える (`6 54` 実行行 1、全実行行 2、旧 mode 0、
   `^[[:space:]]*adb ` 0)。
6. その他 (stamp/schema/hash/parser/literal gate `--min-mem 1`、`6 54` 単一実行行、digest
   triple + parser、commit 済み Phase B PASS の claim 前/gate 内確認、strict identity、
   単回利用 session、停止証跡、raw private、takeover 0、gap <= 3 秒、被覆、retry 0、
   monitor stop の stop flag + wait) は rev4.2/rev4.1 と同一。
7. 新規: EVID `docs/evidence/ts3-body-0x0C2A6016-r43/`、device 側 `-r43`、gate project
   `hexatrain-ts3rev43`、private `build/ts3-rev43-private/`、新 claim marker。

## 経緯の記録 (実行済みの予算とは分離)

- rev4 Phase D: 契約 PASS だが monitor 停止の競合で 4 秒ギャップ → STOP_STATUS=6。
- rev4.1 Phase D: gate 取得試行中に端末到達不能 60 秒 → exit 76、内側 0 回 (原因未確定)。
- 2027-01-01 04:17–04:22 JST の gate 外 adb インシデント 5 回は登録証跡から除外。
- 2027-01-02 01:24:36–01:24:42 JST の接続のみ診断 (`hexatrain-connect-20270102`) は
  CONNECTIVITY_OK。接続診断であり予算に含めない。
- rev4.2 (`08a25dd`) は Phase B BLOCKED (gate 未取得、予算未消費)。

## 検証 (静的・オフラインのみ)

- Python テキストアサーション (build/ の static_check_rev43.py): 39 項目 PASS (登録名、
  stamp/hash、gate literal、`--min-mem 1`、引数検査 regex 相当、`gadb` 経由、直接 adb なし、
  gate status なし、`$PPID` ピン、`lock_pin_ok`、`lock-lost` マーカー、finish の喪失無効化、
  monitor/body/identity の `gadb`、stop flag)。
- `bash -n scripts/run_ts3_rev4_3_body.sh` 構文 PASS。
- ハッシュ照合: 3 バイナリ + parser + frozen.json が登録値と一致。

**未実施 (Phase A では行っていない)**: テストシェルスクリプトの実行、mock harness、
verify suite、runner 実行、gate、adb、build、PASS 記録、Phase D。

詳細は [static-checks.txt](static-checks.txt)。
