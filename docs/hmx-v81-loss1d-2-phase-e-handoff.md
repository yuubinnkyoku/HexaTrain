# loss1d-2 rev6 Phase E 引き継ぎチェックリスト (PC-only、検証者ではない)

2027-01-02 JST。**この文書は PC-only の証跡保存と将来の Mode56 実行 (Phase D) 後の Phase E
引き継ぎ用チェックリストであり、検証者 (Phase B) ではない。実行 unlock ではない。**
owner の明示 return と committed `phase_b=PASS` があるまで、device/ADB/gate/status/runner
実行・scheduling・Phase D は行わない。

対象: branch `codex/hmx-loss1d-2-20270102`、runner `scripts/run_loss1d2_rev6_body.sh`、
evidence `docs/evidence/loss1d2-rev6-body-0x0C2A6018/`、private `build/loss1d2-rev6-private/`、
device dir `/data/local/tmp/loss1d2rev6`。

## 1. 実行後に期待される evidence ファイル (runner が作る)

- `run_utc.txt` (start_utc/end_utc/stop_status、gate 失敗時は gate_failure_*)
- `ownership.txt` (lock pin の boolean のみ、生 pid/ownerid は出さない)
- `gate.log` (gate 出力)、`gate_exit_rc.txt` (gate 終了後)
- `identity.txt` (mode 30 `-strict-build-id` の stdout、16 行 allowlist)
- `top-resumed.txt` (2 秒 cadence の top-resumed 記録、microsecond UTC)
- `body_start_utc.txt` / `body_end_utc.txt`
- `body-stdout.txt` (mode 56 body の完全 stdout: identity 行 + `rpc_status=` 行 + `loss1d2_*` 行)
- `body-slots.csv` (`loss1d2_slots=` の中身、196608 値 1 行)
- `body-meta.csv` (`loss1d2_meta=` の中身、1024 値 1 行)
- `skel.sha256` (pinned skel の sha256)
- `device_dir.txt` (device 側 `ls -la $DEV_EVID`、cleanup で lock pin が有効な場合のみ)
- `session.txt` (operator の `bash scripts/run_loss1d2_rev6_body.sh > .../session.txt 2>&1`)

## 2. private originals (`build/loss1d2-rev6-private/`, ignored)

- `procs.txt` (`ps -A -o NAME` 生出力)
- `pidof.txt` (生 `pidof` 出力 + `PIDOF_RC=`)
- `services.txt` (生 `dumpsys activity services` 出力)
- `dumpsys-raw.txt` (monitor の生 dumpsys テキスト — **private、commit しない**)
- `lock-lost` (sticky lock 喪失マーカー、存在すれば session 無効)
- `monitor.stop` (一時 stop flag)

**raw 生出力 (dumpsys-raw.txt、procs/pidof/services、device の絶対パス・シリアル・endpoint) は
commit しない。** 必要な sanitized 抜粋のみ evidence に写す。

## 3. raw → sanitized evidence の対応と hash

- `body-stdout.txt` → `body-slots.csv` / `body-meta.csv` は runner が `loss1d2_slots=` /
  `loss1d2_meta=` 行から抽出 (値の改変なし)。**生 `body-stdout.txt` と CSV を両方保存**し、
  `body-stdout.txt` の sha256 を記録 (後で parser 再実行に使う)。
- `identity.txt` の sha256、`top-resumed.txt` の sha256、`body-slots.csv` / `body-meta.csv` の
  sha256 を Phase E 記録に残す (sanitized hash のみ; 生の private ファイルは commit しない)。
- 生 `body-stdout.txt` には `loss1d2_slots=`/`loss1d2_meta=` の全数値が含まれる (これは
  sanitized 公開可の数値結果)。identity 行の `build_id` は stamp (公開値) のみ。
- `body_start_utc.txt`/`body_end_utc.txt`/`top-resumed.txt` の時刻フィールドは保持
  (truncate しない)。`run_utc.txt` の `stop_status` も保持。
- **raw slots/meta/時刻フィールドを失わない**: 実行後、`body-stdout.txt`、`body-slots.csv`、
  `body-meta.csv`、`top-resumed.txt`、`identity.txt`、`body_start_utc.txt`、
  `body_end_utc.txt` を最優先でバックアップする (上書き・削除・再整形しない)。

## 4. 中断/停止経路 (interrupted stop paths)

- gate 取得前停止 (preflight/hash/Phase B guard 失敗): `run_utc.txt` は無し、`gate_failure.txt`
  のみ。claim なし。再試行は budget 外 (0 retry)。
- gate 内停止 (lock pin 不一致、active-run、identity、digest、deploy 失敗): `run_utc.txt` に
  `stop_status=<rc>`、`ownership.txt`、`gate.log`。`lock-lost` マーカーがあれば session 無効
  (stop_status=15、以後 device アクセスなし)。**再実行しない**。
- body 実行中の中断 (monitor 喪失、lock 喪失、body rc!=0、malformed report): `body-stdout.txt`
  は部分でも保存、`top-resumed.txt` は stop flag 後に in-flight sample を完了してから終了。
  `stop_status` は 1/2/3/5/6/15 のいずれか。`PHASE_B.md` を書かない。
- いずれの停止でも: **retry しない**、evidence ディレクトリを上書き・削除しない、生 private
  ファイルを消さない、`phase_b=PASS` を書かない。

## 5. Phase E 手順 (実行後、owner return 後)

1. `git status` と `run_utc.txt` の `stop_status` を確認 (0 以外なら Phase E は停止報告のみ)。
2. `identity.txt` を `scripts/loss1d2_identity_helpers_v2.py` で再検証 (PASS 要求)。
3. `body-stdout.txt` を `scripts/loss1d2_parse_report.py` で再検証
   (`contract=PASS label=LOSS1D_NS5_WITHIN_PREREG_BAND` または `LOSS1D_NS5_OUT_OF_SET`)。
4. `body-slots.csv` / `body-meta.csv` の長さ (196608 / 1024) と sha256 を記録。
5. sanitized hash (skel/host/stub/parser/identity helpers/body-stdout/CSV/top-resumed) を
   evidence に追記。private 生出力は commit しない。
6. `PHASE_B.md`/`phase_b=PASS` は独立検証者のみが記録する。**D は書かない**。

## 6. 再発防止 (private disclosure 防止)

- commit 前に `docs/evidence/loss1d2-rev6-body-0x0C2A6018/` を sanitize スキャン
  (serial、endpoint、`D:\`、`/d/`、`C:\Users`、raw dumpsys の package 以外の行)。
- `build/loss1d2-rev6-private/` は commit しない (`.gitignore` の `/build/`)。
- `session.txt` に raw endpoint/シリアルが混ざっていないか確認 (runner は serial/endpoint を
  出さない設計だが、operator 環境の出力を確認)。
- 生バイナリ (skel/host/stub `.so`) は commit しない。
