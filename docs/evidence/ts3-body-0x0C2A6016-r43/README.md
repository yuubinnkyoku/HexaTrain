# ts-3 rev4.3 runner-only 登録 | Vibe への引き継ぎ

2027-01-02 JST。対象は `codex/hmx-ts3-rev42-20270102`、親 `08a25dd` (rev4.2 登録)。
stamp `0x0C2A6016`、schema `0x0C2A5019`、q=6、trials 1、Mode 54。
3 バイナリと digest は rev4 と同一 (再ビルドなし、build 0)。fixture・予測・帯・算術・
metadata 配置・契約は rev4 と同一。parser も同一 (`9d180edf…`)。
予算は build 0、gate / session / identity / body 各 1、retry 0 (rev4.2 の未使用予算を
そのまま引き継ぐ)。Phase B は未判定。
rev1〜rev4.2 の登録・証跡・claim・バイナリ・履歴は保存し置換しない。

[登録文書](../../hmx-v81-ts3-rev4.3-runner-registration.md)・
[rev4 事前登録](../../hmx-v81-ts3-rev4-device-prereg.md)・
[rev4 証跡契約](../../hmx-v81-ts3-rev4-device-evidence-contract.md)・
[rev4.2 登録](../../hmx-v81-ts3-rev4.2-runner-registration.md)・
[rev4.2 Phase B BLOCKED](../ts3-body-0x0C2A6016-r42/PHASE_B_BLOCKED.md)・
[rev4.1 PHASE_D_CORRECTION](../ts3-body-0x0C2A6016-r41/PHASE_D_CORRECTION.md)・
[インシデント記録](../npu-gate-incident-20270101/README.md)・
[接続診断](../ts3-connect-20270102/README.md)

## rev4.2 の Phase B BLOCKED 所見と rev4.3 の修正

独立 Phase B は rev4.2 を gate 取得前に BLOCKED した。所見: 行 84 の cleanup adb ls が
古い OWNED のみを見て lock 所有権確認の前にあり、`project` + 非空 `pid`/`ownerid` の
チェックでは**同一プロジェクトへのロック置換**を検出できない。

rev4.3 は runner のみを差し替える:

1. **lock 所有権のピン留め**: 内側プロセスの `$PPID` (直接 Git Bash 子の親 = 実際の
   gate PID) を `PINNED_PID` に、lock ファイルの `ownerid` を `PINNED_OWNERID` に、
   `project` を `PINNED_PROJECT` に固定。lock の `project` == 固定 project、
   `pid` == `$PPID`、`ownerid` == 固定 ownerid かつ `^<PPID>\.[0-9]+$` を要求し、
   不一致は fail closed (STOP 15、adb なし)。
2. **全内側 adb 呼び出しを単一の検査付きラッパー `gadb` に**: monitor の dumpsys、
   identity、body、getprop、meminfo、ps、deploy、digest、cleanup すべて `gadb` 経由。
   `gadb` はコマンド実行直前に lock フィールドを再読込し、不一致なら adb を実行せず
   `exit 70` (finish 内では return 70) + private の `lock-lost` マーカーを立てる。
3. **lock 喪失はセッション無効**: `lock-lost` マーカーがあれば `finish` は
   `stop_status=15` にし、cleanup は `lock_pin_ok` かつ `gadb` の再確認を通った場合のみ。
   喪失後は端末アクセスなし。
4. **gate status の完全排除**: `gate.sh status` は一切呼ばない (`finish` の
   `gate_status.txt` 出力も削除)。代わりにサニタイズ済みのローカル所有権真偽値
   (`ownership.txt`: lock_dir_present、lock_project_matches、lock_pid_matches_parent、
   lock_ownerid_matches_pinned、lock_ownerid_matches_parent_pid、ownership_ok 等) を記録。
5. **引数検査 regex の更新**: `gadb` 行を数える (`6 54` 実行行 1、全実行行 2、旧 mode
   引数 0、`^[[:space:]]*adb ` 行 0 を追加)。
6. その他 (stamp/schema/hash/parser/literal gate `--min-mem 1`、`6 54` 単一実行行、
   digest triple + parser、commit 済み Phase B PASS の claim 前/gate 内確認、strict
   identity、単回利用 session、停止証跡、raw private、takeover 0、gap <= 3 秒、被覆、
   retry 0、monitor stop の stop flag + wait) は rev4.2/rev4.1 と同一。
7. 新規: EVID `docs/evidence/ts3-body-0x0C2A6016-r43/`、device 側 `-r43`、gate project
   `hexatrain-ts3rev43`、private `build/ts3-rev43-private/`、新 claim marker。

## Phase B 独立検証の依頼記録

1. 3 バイナリ + parser の SHA-256 と stamp/schema/fixture/予測/帯/契約が rev4 と同一。
2. `scripts/run_ts3_rev4_3_body.sh` が `$PPID` + 固定 ownerid + project のローカル
   ファイルピンを持ち、全 adb が `gadb` 経由、lock 喪失でセッション無効、status なし。
3. 新 EVID (`-r43`) の PREVALIDATION.md を claim 前と gate 内で commit 済み確認
   (branch `codex/hmx-ts3-rev42-20270102`)。
4. [static-checks.txt](static-checks.txt) の静的検証内容 (Python テキストアサーション、
   `bash -n`、ハッシュ) と、未実施 (mock harness / verify suite / runner 実行 / テスト
   シェルスクリプト実行) の明示。

Phase B 結果は独立検証者が記録し、DSH が `PREVALIDATION.md` に `phase_b=PASS` を
commit するまで装置接触禁止。retry 0。
