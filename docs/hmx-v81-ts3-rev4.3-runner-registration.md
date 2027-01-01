# Mode 54 rev4.3 runner-only 登録

2027-01-02 JST。親 `08a25ddc47520aac1543fccbbe8cc297213abc2c`、branch
`codex/hmx-ts3-rev42-20270102` (rev4.2 と同じ専用 branch)。stamp `0x0C2A6016`、
schema `0x0C2A5019`、q=6、trials 1、Mode 54 は rev4 のまま。3 バイナリ (skel / host / stub)
と parser は rev4/rev4.1/rev4.2 と同一で再ビルドなし (build 0)。fixture・予測・帯・算術・
閾値・metadata 配置・契約も rev4 と同一。rev1〜rev4.2 の登録・証跡・runner・claim・バイナリ・
履歴は保存し置換しない。予算は build 0、gate / session / identity / body 各 1、retry 0
(rev4.2 の未使用予算を引き継ぐ)。

## 経緯 (記録の整理)

- rev4 Phase D: 契約 PASS だが monitor 停止の競合で 4 秒ギャップ → STOP_STATUS=6。
  クリーン完了として扱わない ([POSTVALIDATION](evidence/ts3-body-0x0C2A6016/POSTVALIDATION.md))。
- rev4.1 Phase D: gate 取得試行中に端末到達不能 60 秒 → exit 76、内側 session/identity/body
  0 回 (STOP_STATUS=76)。停止原因は確定していない
  ([PHASE_D_RESULT](evidence/ts3-body-0x0C2A6016-r41/PHASE_D_RESULT.md)、
  [PHASE_D_CORRECTION](evidence/ts3-body-0x0C2A6016-r41/PHASE_D_CORRECTION.md))。
- 2027-01-01 04:17–04:22 JST の gate 外 adb インシデントの 5 回の identity+body は登録証跡
  から除外し、どの登録の予算にも含めない
  ([npu-gate-incident-20270101](evidence/npu-gate-incident-20270101/README.md))。
- 2027-01-02 01:24:36–01:24:42 JST の接続のみ診断 (`hexatrain-connect-20270102`) は実 gate
  ロック下で CONNECTIVITY_OK。接続診断であり rev4.3 の予算には含めない
  ([ts3-connect-20270102](evidence/ts3-connect-20270102/README.md))。
- rev4.2 (`08a25dd`) は独立 Phase B で gate 取得前に BLOCKED: 行 84 の cleanup adb ls が
  古い OWNED のみを見て lock 所有権確認の前にあること、`project` + 非空 `pid`/`ownerid` では
  同一プロジェクトへのロック置換を検出できないこと
  ([PHASE_B_BLOCKED](evidence/ts3-body-0x0C2A6016-r42/PHASE_B_BLOCKED.md))。

## rev4.3 の変更点 (`scripts/run_ts3_rev4_3_body.sh`、rev4.2 からの差分)

1. **lock 所有権のピン留め**: 内側プロセスの `$PPID` (直接 Git Bash 子の親 = 実際の gate
   PID) を `PINNED_PID` に、lock ファイル (`/d/npu-gate/.lock`) の `ownerid` を
   `PINNED_OWNERID` に、`project` を `PINNED_PROJECT` に固定。lock の `project` == 固定
   project、`pid` == `$PPID`、`ownerid` == 固定 ownerid かつ `^<PPID>\.[0-9]+$` を要求し、
   不一致は fail closed (STOP 15、adb なし)。同一プロジェクト置換 (project 同じ、pid/ownerid
   が別) も pid/ownerid 不一致で検出する。
2. **単一の検査付きラッパー `gadb`**: 内側の全 adb 呼び出し (adb server、devices、
   getprop、meminfo、ps、deploy、digest、identity、serial recheck、monitor の dumpsys、
   body、finish の cleanup `ls`) を `gadb` 経由に統一。`gadb` はコマンド実行直前に lock の
   project/pid/ownerid を再読込し、固定値と不一致なら adb を実行せず private の
   `lock-lost` マーカーを立てて `exit 70` (finish 内では return 70)。
3. **lock 喪失はセッション無効**: `lock-lost` マーカーがあれば `finish` は `stop_status=15`
   にし、cleanup は `lock_pin_ok` かつ `gadb` の再確認を通った場合のみ。喪失後は端末アクセス
   なし。monitor subshell の喪失は main が `wait` 後に検出して STOP 15。
4. **gate status の完全排除**: `gate.sh status` は一切呼ばない (finish の
   `gate_status.txt` 出力も削除)。代わりにサニタイズ済みローカル所有権真偽値を
   `ownership.txt` に記録 (lock_dir_present、lock_project_matches、lock_pid_matches_parent、
   lock_ownerid_matches_pinned、lock_ownerid_matches_parent_pid、ownership_ok、
   finish_lock_pin_ok、finish_lock_lost_marker)。生の pid/ownerid は記録しない。
5. **引数検査 regex の更新**: `gadb` 行を数える (`6 54` 実行行 1、全実行行 2、旧 mode 引数 0、
   `^[[:space:]]*adb ` 行 0 を追加)。
6. その他は rev4.2/rev4.1 と同一: 不変 digest 検査 (3 バイナリ + parser)、新 EVID の
   commit 済み Phase B PASS 検証 (claim/gate 前と gate 内、RECORD は r43 PREVALIDATION.md、
   branch `codex/hmx-ts3-rev42-20270102`)、literal gate `/d/npu-gate/gate.sh` (`--min-mem 1`、
   env override なし) を子として呼ぶ、EP/SER unset と OWNED、serial pin と body 前再確認、
   digest triple + parser digest、strict identity、単回利用 session、停止証跡、raw dumpsys
   private、focus_takeover_count=0、gap <= 3 秒、body 開始/終了の被覆、retry 0、monitor stop
   の stop flag + wait (kill なし)。
7. 新規: EVID `docs/evidence/ts3-body-0x0C2A6016-r43/`、device 側
   `/data/local/tmp/ts3rev4/evidence/ts3-body-0x0C2A6016-r43`、gate project
   `hexatrain-ts3rev43`、private `build/ts3-rev43-private/`、新 claim marker。

## 3 バイナリ・parser の SHA-256 (rev4 と同一)

- skel `e68f30c69de2d8c70c123b0f88b121ff20e18186c6ca6c97759c00c4043ab8a7` (1440280 B)
- host `ccc794eb687743fe1f8489801419541366b75a91f877a2728790b705e3cddf29` (9910216 B)
- stub `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1` (8128 B)
- parser `9d180edfce8df0aaa1095f31f6b8a7ff1ad05ba4952f060715bfad4f34b3a9db`
- fixture `frozen.json` は rev4 と同一 (SHA256 `0AB17A31…7D8E8BA`)。

## Phase A の静的検証 (オフラインのみ)

Python テキストアサーション (build/ の static_check_rev43.py、リポジトリには commit しない)
と `bash -n`、ハッシュ照合のみ。テストシェルスクリプトの実行・mock harness・verify suite・
runner 実行・gate・adb・build は行っていない。結果は
[static-checks.txt](evidence/ts3-body-0x0C2A6016-r43/static-checks.txt)。

## 実行と独立検証

Phase B では独立検証者が lineage、3 バイナリ + parser digest の rev4 不変性、rev4.2 からの
差分 (PPID ピン、`gadb` ラッパー、lock 喪失のセッション無効、status 排除、所有権真偽値)、
rev4 の安全条件の不変、文書の整合を独立照合する。DSH が結果を commit する。承認時だけ
`docs/evidence/ts3-body-0x0C2A6016-r43/PREVALIDATION.md` に独立行 `phase_b=PASS` を記録する。
runner は `hexatrain-ts3rev43`、`--min-mem 1`、identity 6 30 strict、body 6 54 を各 1 回。
契約不成立はすべて `B3_R2_RECT_TRAINSTEP_CONTRACT_FAILED`。実行前停止は BLOCKED。
契約違反時に数値判定を行わず、retry 0。
