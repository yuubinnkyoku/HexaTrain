# ts-3 rev4.2 runner-only 登録 | Vibe への引き継ぎ

2027-01-02 JST。対象は `codex/hmx-ts3-rev42-20270102`、親 `3990d58`。
stamp `0x0C2A6016`、schema `0x0C2A5019`、q=6、trials 1、Mode 54。
3 バイナリと digest は rev4 と同一 (再ビルドなし、build 0)。fixture・予測・帯・算術・
metadata 配置・契約は rev4 と同一。parser も同一 (`9d180edf…`)。
予算は build 0、gate / session / identity / body 各 1、retry 0。Phase B は未判定。
rev1〜rev4.1 の登録・証跡・claim・バイナリ・履歴は保存し置換しない。

[登録文書](../../hmx-v81-ts3-rev4.2-runner-registration.md)・
[rev4 事前登録](../../hmx-v81-ts3-rev4-device-prereg.md)・
[rev4 証跡契約](../../hmx-v81-ts3-rev4-device-evidence-contract.md)・
[rev4.1 登録](../../hmx-v81-ts3-rev4.1-runner-registration.md)・
[rev4.1 PHASE_D_RESULT](../ts3-body-0x0C2A6016-r41/PHASE_D_RESULT.md)・
[rev4.1 PHASE_D_CORRECTION](../ts3-body-0x0C2A6016-r41/PHASE_D_CORRECTION.md)・
[インシデント記録](../npu-gate-incident-20270101/README.md)・
[接続診断](../ts3-connect-20270102/README.md)

## 経緯

- rev4 Phase D は契約 PASS だが monitor 停止の競合で 4 秒ギャップ → STOP_STATUS=6
  ([POSTVALIDATION](../ts3-body-0x0C2A6016/POSTVALIDATION.md))。
- rev4.1 (runner-only) は monitor 停止を stop flag + `wait` に修正。Phase B PASS 後 Phase D を
  1 回実行したが、gate 取得試行中に端末到達不能が 60 秒続き exit 76 で断念 (内側
  session/identity/body 0 回、STOP_STATUS=76)。停止原因が端末到達不能の何に由来するかは
  確定していない。
- 2027-01-01 04:17–04:22 JST の gate 外 adb 実行インシデントの 5 回の identity+body は
  登録証跡から除外され、どの登録の予算にも含めない
  ([npu-gate-incident-20270101](../npu-gate-incident-20270101/README.md))。
- 2027-01-02 01:24:36–01:24:42 JST の接続のみ診断 (`hexatrain-connect-20270102`) は実 gate
  ロック下で CONNECTIVITY_OK を確認した ([ts3-connect-20270102](../ts3-connect-20270102/README.md))。
  接続診断であり rev4.2 の予算には含めない。

## rev4.2 の内容

rev4.1 runner からの最小差分で `scripts/run_ts3_rev4_2_body.sh` を新規登録する。

- 新 branch `codex/hmx-ts3-rev42-20270102`、新 EVID
  `docs/evidence/ts3-body-0x0C2A6016-r42/`、device 側
  `/data/local/tmp/ts3rev4/evidence/ts3-body-0x0C2A6016-r42`、gate project
  `hexatrain-ts3rev42`、private `build/ts3-rev42-private/`、新 claim marker。
- lock 所有権の確認を `gate.sh status` からローカルロックファイル (`/d/npu-gate/.lock` の
  `project` == `hexatrain-ts3rev42`、`pid` 非空、`ownerid` 非空) の読み取りに変更。status は
  `OWNED=1` かつローカルファイルで所有権が確認できた場合の `finish()` のみが呼ぶ
  (それ以外は呼ばない)。単独の `gate status` / `mem` は実行しない。
- rev4.1 の安全条件・monitor stop (stop flag + wait、kill なし)・literal gate
  `/d/npu-gate/gate.sh` (`--min-mem 1`)・`6 54` 単一実行行・3 バイナリ + parser digest・
  commit 済み Phase B PASS の claim 前/gate 内確認・strict identity・単回利用 session・
  停止証跡・raw private・takeover 0・gap <= 3 秒・被覆・retry 0 は不変。

## Phase B 独立検証の依頼記録

独立検証者は次を確認する。

1. 3 バイナリ + parser の SHA-256 と stamp/schema/fixture/予測/帯/契約が rev4 と同一であること
   (build 0)。
2. `scripts/run_ts3_rev4_2_body.sh` が rev4.1 からの最小差分であり、lock 所有権をローカル
   ロックファイルで確認し、status を無条件に呼ばないこと (finish の条件付き呼び出しを含む)。
3. 新 EVID (`-r42`) の PREVALIDATION.md を claim 前と gate 内で commit 済み確認すること
   (branch `codex/hmx-ts3-rev42-20270102`)、rev4.1 以前が不変であること。
4. [static-checks.txt](static-checks.txt) の静的検証内容と、未実施 (mock harness / verify suite /
   runner 実行) の明示。mock は Phase A では実行していない。
5. 文書の整合。

Phase B 結果は独立検証者が記録し、DSH が `PREVALIDATION.md` に `phase_b=PASS` を
commit するまで装置接触禁止。retry 0。
