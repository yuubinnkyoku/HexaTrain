# Mode 54 rev4.2 runner-only 登録

2027-01-02 JST。親 `3990d58da6b4274fffca93e232941511748336a0`、新 branch
`codex/hmx-ts3-rev42-20270102`。stamp `0x0C2A6016`、schema `0x0C2A5019`、q=6、trials 1、
Mode 54 は rev4 のまま。3 バイナリ (skel / host / stub) と parser は rev4/rev4.1 と同一で
再ビルドなし (build 0)。fixture・予測・帯・算術・閾値・metadata 配置・契約も rev4 と同一。
rev1 / rev2 / rev2.1 / rev2.2 / rev3 / rev3.1 / rev4 / rev4.1 の登録・証跡・runner・claim・
バイナリ・履歴は保存し置換しない。予算は build 0、gate / session / identity / body 各 1、retry 0。

## これまでの経緯 (記録の整理)

- rev4 Phase D: 契約 PASS (`B3_R2_RECT_TRAINSTEP_WITHIN_PREREG_BAND`) だが monitor 停止の
  `kill $MON` と sample_once の競合で 4 秒ギャップとなり STOP_STATUS=6。独立検証者の判断で
  クリーン完了として扱わない ([POSTVALIDATION](evidence/ts3-body-0x0C2A6016/POSTVALIDATION.md))。
- rev4.1 (runner-only、`scripts/run_ts3_rev4_1_body.sh`): monitor 停止を stop flag + `wait` に
  修正し、Phase B PASS (`8d346aa`) 後 Phase D を 1 回実行。gate 取得試行中に端末到達不能が
  60 秒続き exit 76 で断念 (ACQUIRE 00:21:46 → MEM_UNREACHABLE → RELEASE 00:22:41 JST)。
  内側 session / identity / body は 0 回。STOP_STATUS=76
  ([PHASE_D_RESULT](evidence/ts3-body-0x0C2A6016-r41/PHASE_D_RESULT.md)、
  [PHASE_D_CORRECTION](evidence/ts3-body-0x0C2A6016-r41/PHASE_D_CORRECTION.md))。
  rev4.1 の停止原因が端末到達不能の何に由来するかは**確定していない**。
- 2027-01-01 04:17–04:22 JST の gate 外 adb 実行インシデント
  ([npu-gate-incident-20270101](evidence/npu-gate-incident-20270101/README.md)) の 5 回の
  identity+body は登録証跡から除外され、どの登録の予算にも含めない。
- 2027-01-02 01:24:36–01:24:42 JST の接続のみ診断 (`hexatrain-connect-20270102`,
  [ts3-connect-20270102](evidence/ts3-connect-20270102/README.md)) は実 gate ロック下で
  CONNECTIVITY_OK (online endpoint 1、owner pin 一致、active run なし、MemAvailable 約 5.0 GB)
  を確認した。接続診断であり rev4.2 の予算には含めない。

## rev4.2 の変更点 (`scripts/run_ts3_rev4_2_body.sh`、rev4.1 からの最小差分)

1. **新規登録**: 新 branch `codex/hmx-ts3-rev42-20270102`、新 EVID
   `docs/evidence/ts3-body-0x0C2A6016-r42/`、device 側
   `/data/local/tmp/ts3rev4/evidence/ts3-body-0x0C2A6016-r42`、gate project
   `hexatrain-ts3rev42`、private `build/ts3-rev42-private/`。claim は新 EVID の
   `.gate-claimed` / `.session-claimed` (rev4.1 以前の claim は不変)。
2. **lock 所有権の確認をローカルロックファイルに変更**: 内側の所有権確認は
   `gate.sh status` を呼ばず、`/d/npu-gate/.lock` の `project` (== `hexatrain-ts3rev42`)、
   `pid` (非空)、`ownerid` (非空) のファイル読み取りのみで判定する (純粋なファイル読み取り、
   adb なし)。`finish()` の `gate_status.txt` 出力も `OWNED=1` かつローカルファイルで所有権が
   確認できた場合のみ `gate.sh status` を呼ぶ。それ以外は status を呼ばない。単独の
   `gate status` / `mem` は実行しない。`gate.sh status` は token と meminfo の読み取りに
   adb を使うため、この制約を守る。
3. それ以外は rev4.1 と同一: 引数検査 (`6 54` 単一実行行、2 adb 行)、不変 digest 検査
   (3 バイナリ + parser SHA-256)、新 EVID の commit 済み Phase B PASS 検証 (claim/gate 前と
   gate 内、branch `codex/hmx-ts3-rev42-20270102`、RECORD は r42 PREVALIDATION.md)、
   literal gate `/d/npu-gate/gate.sh` (env override なし) を `--min-mem 1` で子として呼ぶ、
   EP/SER unset と OWNED、serial pin 2 プロパティと body 前再確認、digest triple + parser
   digest、strict identity (`build_id_status=MATCH`)、単回利用 session、停止証跡、raw dumpsys
   は private のみ、focus_takeover_count=0、gap <= 3 秒、body 開始/終了の被覆、retry 0。
   monitor 停止は rev4.1 の stop flag + `wait` (in-flight の `sample_once` を完走、kill なし)
   のまま。
4. 3 バイナリ・parser の SHA-256 は rev4 と同一:
   - skel `e68f30c69de2d8c70c123b0f88b121ff20e18186c6ca6c97759c00c4043ab8a7` (1440280 B)
   - host `ccc794eb687743fe1f8489801419541366b75a91f877a2728790b705e3cddf29` (9910216 B)
   - stub `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1` (8128 B)
   - parser `9d180edfce8df0aaa1095f31f6b8a7ff1ad05ba4952f060715bfad4f34b3a9db`
   - fixture `frozen.json` は rev4 と同一 (SHA256 `0AB17A31…7D8E8BA`)。

## Phase A の静的検証 (オフラインのみ)

- `bash -n scripts/run_ts3_rev4_2_body.sh` 構文 PASS。
- rev4.1 との diff 確認 (登録名・branch・EVID・project・private・lock 所有権確認のみの差分)。
- ハッシュ照合: 3 バイナリ + parser は登録値と一致 (上記)、frozen.json も一致。
- 引数検査 regex の静的確認: `6 54` 実行行 1、全 adb 実行行 2、旧 mode 引数 0。
- gate literal `/d/npu-gate/gate.sh`、`TS3_GATE` override 0、`--min-mem 1` を確認。
- `lock_owned_by_project` ヘルパーを合成ロックディレクトリでオフライン単体確認
  (一致→owned、別 project→not owned、ownerid 欠落→not owned)。
- 読み取り専用 ELF チェック: 3 ファイルとも ELF マジック `7f 45 4c 46`、サイズ一致。
- rev4.1 以前の登録・runner・mock・evidence が不変であることを diff で確認。

**この Phase A では装置接触 0、gate / adb / mock harness / verify suite / runner 実行 / build
はすべて行っていない。** 実行時挙動の検証 (mock harness、PREFLIGHT_ONLY 実行、Fast/Host) は
未実施であり、必要なら Phase B の独立検証者が判断する。

## 実行と独立検証

Phase B では独立検証者が lineage、3 バイナリ + parser digest の rev4 不変性、rev4.1 からの
差分 (lock 所有権のローカルファイル確認、status 制約、EVID/project/branch/private の新規性)、
rev4 の安全条件の不変、文書の整合を独立照合する。DSH が結果を commit する。承認時だけ
`docs/evidence/ts3-body-0x0C2A6016-r42/PREVALIDATION.md` に独立行 `phase_b=PASS` を記録する。
runner は `hexatrain-ts3rev42`、`--min-mem 1`、identity 6 30 strict、body 6 54 を各 1 回。
session、identity、時刻、stdout、slots、meta、digest、2 秒間隔の top-resumed 記録を保存。
識別子やローカルパスは公開前に除外し、skel/stub バイナリは commit しない。契約不成立はすべて
`B3_R2_RECT_TRAINSTEP_CONTRACT_FAILED`。実行前停止は BLOCKED。契約違反時に数値判定を
行わず、retry 0。
