# loss-1c capture-2 登録 (Phase A、offline のみ)

2027-01-02 JST。branch `codex/hmx-loss1c-20270102`、親 `75a23709d78f3aa65e01aca8cdf4dcb1f27a78c3`
(capture-1 登録)。capture-1 は Phase B 静的レビューで BLOCKED
([../loss1c-capture1/PHASE_B_BLOCKED.md](../loss1c-capture1/PHASE_B_BLOCKED.md))。capture-1 の
登録・runner・evidence は保存し置換しない。本登録は runner-only の capture-2 を fresh paths で
登録する Phase A (offline のみ) であり、device 実行・ADB・gate・status・mock runner・
PREVALIDATION/PASS・Phase D は行っていない。APK は capture-1 と同一 (unchanged、build なし)。

## 予算 (capture-1 の未使用予算を引き継ぐ)

capture-1 は Phase B BLOCKED で未実行 (使用 0)。capture-2 の予算: gate 1、session 1、
identity check 1、identity recheck (instrumentation 前) 1、instrumentation 1、retry 0。

## 対象 APK (capture-1 と同一)

- app APK: `app/build/outputs/apk/debug/app-debug.apk`
  sha256 `63f8b755da439c600dfb3532a8c380429a133646ecef62c7699fe6a7281da7a5`
- test APK: `app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk`
  sha256 `ba234c888bac6359a251be87e4fffc1ae945f0acc94992e3f0e8cf79a416a65e`

QAIRT 2.48.40.260702 / build `2.48.40.260702151143`、Hexagon SDK 6.6.0.0 (qaic bin layout)。

## fresh paths (capture-2)

- evidence: `docs/evidence/loss1c-capture2/`
- record: `docs/evidence/loss1c-capture2/PHASE_B.md` (`phase_b=PASS` を Phase B で追加)
- gate project: `hexatrain-loss1c-capture2`
- private: `build/loss1c-capture2-private/`
- export: `build/private-data/loss1c-device-c2/<run-uuid>/` (ignored)
- runner: `scripts/run_loss1c_capture2.sh`

## 固定 hash

| artifact | sha256 |
| --- | --- |
| app APK | `63f8b755da439c600dfb3532a8c380429a133646ecef62c7699fe6a7281da7a5` |
| test APK | `ba234c888bac6359a251be87e4fffc1ae945f0acc94992e3f0e8cf79a416a65e` |
| `scripts/validate_loss1c_capture.py` | `e0ebc29982c57d30d1fa89b714df481c3fd476d7e5a8bcc3075d9f96471b00cd` |
| `scripts/ts3_top_resumed_parser.sh` | `9d180edfce8df0aaa1095f31f6b8a7ff1ad05ba4952f060715bfad4f34b3a9db` |
| `build/reports/qnn-apk-audit-2.48.txt` | `58af05c262373761f77347d15f42d47d2116a2511faa2614a3eb4e597863a850` |
| `build/reports/hvx-apk-audit.txt` | `240e413ec7da362be5aa405d9a2fd8d42ae8c0b52501fb3856154e97fe63a9f9` |
| `build/private-data/loss1a/manifest.json` | `d212bd257fc28fa08f613942dadf7f997547c045499032fc7b6ca4a39d6764b0` |

runner は gate 取得前に上記 7 個の hash を照合し、audit report の `status=SUCCESS` と APK hash
binding・`qairt_build_id=2.48.40.260702151143` を確認する。loss-1a manifest は gate 内の
validator 実行前にも再照合する。

## capture-2 の修正点 (capture-1 Phase B blocker 対応)

1. **finish の device 読み全廃**: `finish` は local evidence のみ (`run_utc.txt` の
   `stop_status`、`ownership.txt`)。wrong device / identity 失敗 / lock 喪失でも device へ
   アクセスせず、既存 evidence を上書きしない。
2. **identity**: 単一 identity check コマンドで両 serial (`ro.serialno`, `ro.boot.serialno`)
   の SHA-256 一致に加え `ro.kernel.qemu` が空 (emulator 拒否)、`arm64-v8a`、sdk >= 26 を
   要求。instrumentation 前に identity を再検証する。
3. **active run fail-closed (install 前)**:
   - `pidof`: remote rc を echo (`PIDOF_RC=`)。rc 0 + pid あり → active (stop)、
     rc 1 + 空 → absent、rc 0 + 空 → unknown (stop)、その他 → stop。
   - `dumpsys activity services`: 読めない/空は unknown (stop)、active service は stop。
   - top activity: pinned parser (`parse_top_resumed`、`topResumedActivity=` と alternate
     `mResumedActivity:` / `ResumedActivity:` 対応) で検証。parse 失敗は unknown (stop)、
     対象 app/test package が top なら stop。
   - headless status: `pm path` で package 在否を判定 (不在は status なし)。在る場合は
     `run-as` の rc と出力で (a) 明示的な missing file (inactive)、(b) rc 0 → JSON を
     strict parse して STARTING/RUNNING は active (stop)、PASSED/FAILED は inactive、
     不正 JSON / 未知 status は unknown (stop)、(c) その他の run-as/transport エラーは
     stop、を区別する。
4. **sequential install**: app APK install が失敗したら test APK は install せず stop。
5. **PRE_LIST / POST_LIST**: コマンド失敗で空に default しない。pre は成功 or 明示的な
   missing-root (`No such file or directory`) のみ sentinel (`# MISSING_ROOT`) を許し、それ以外
   の失敗は stop。post は成功必須。両 listing は安全な `run-<uuid>` のみ・一意を要求し、
   root listing の symlink を拒否、pre ⊆ post (previous entries 保持)、post \ pre が
   ちょうど 1 個であることを要求。
6. **instrumentation**: CRLF を正規化した出力で anchored 検証
   (`^INSTRUMENTATION_STATUS: class=...$`、`^INSTRUMENTATION_STATUS: test=...$`、
   `^INSTRUMENTATION_STATUS_CODE: 1$` / `0$` / `-2$` なし、`^OK (1 test)$` 1、
   `^FAILURES!!!` 0、`^INSTRUMENTATION_FAILED` 0、`^INSTRUMENTATION_CODE: -1$` 1、rc 0、
   class/method を含む全行が exact anchored 行と一致)。先行する monitor 失敗は
   `finish 6` で直ちに処理する。
7. **loss-1a manifest hash** を gate 前 preflight と gate 内 validator 前に pin 照合。
8. **command args / native manifest schema 互換**: runner が呼ぶ validator CLI
   (`--capture-dir`, `--loss1a-manifest`, `--report`) を validator の argparse と照合し、
   実際の host 生成 fixture (`build/private-data/loss1c/host-ok-1/manifest.json`) の
   schema/provenance/steps/tensor フィールドと 60 tensor 名が validator の期待と一致することを
   decision fixture test で確認。
9. rev4.3 の lock pin (`$PPID` / ownerid / project をローカル lock ファイルで pin)、単一 `gadb`
   ラッパー (コマンド直前の再読込、不一致で exit 70)、literal gate 1 回・gate status/mem なし、
   one-shot claim・single-use session、committed Phase B PASS の pre-gate/inside-gate 検証、
   monitor 2 秒 anchor・stop flag (kill なし)・gap 3 秒・takeover 0・start/end 被覆、sanitized
   stop evidence を維持。

## コマンド (実行は Phase B PASS 後・承認時のみ)

```
bash scripts/run_loss1c_capture2.sh > docs/evidence/loss1c-capture2/session.txt 2>&1
```

## 検証 (offline、runner 実行なし)

- `static-checks.txt`: `static_checks=PASS fails=0` (`bash -n` 含む、runner は実行していない)。
- `decision-fixtures.txt`: `decision_fixtures=PASS fails=0` (pure host-only: status JSON
  classifier、run-as/transport エラー、unreadable status/list、pidof rc、listing/sentinel/diff、
  identity/qemu、instrumentation anchored+CRLF、validator CLI/fixture 互換)。
- `validator-fixtures.txt`: `validator_fixtures=PASS fails=0` (capture-1 と同じ validator
  synthetic fixtures)。
- Fast/Host suite、build、gate、status、ADB、device は実行していない。

## gaps

- device 実行 (Phase D) は未実施。gate 取得・install・instrumentation・capture export・
  validator 実行の実機結果はない。
- 独立 Phase B 検証 (`PHASE_B.md` の `phase_b=PASS`) は未実施。runner は Phase B PASS が
  commit されるまで gate 取得前に fail closed する。
- `LOSS1C_CAPTURE_SUPPORTED` は contract-only であり、accuracy claim・数値 acceptance band
  ではない。capture 後の独立 replay は別工程。
- audit report (`build/reports/*.txt`)、APK、loss-1a manifest は ignored build 物であり
  commit しない。runner はこれらの sha256 を固定して実行時に照合する。
