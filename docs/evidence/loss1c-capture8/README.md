# loss-1c capture-8 登録 (runner-only、Phase A、offline のみ)

2027-01-02 JST。branch `codex/hmx-loss1c-capture7-20270102` (capture-7 と同じ dedicated branch)、
親 `d74aefa7452d75706eee13a98b61cf8d8ee9370e` (capture-7 登録)。capture-7 は Phase B 静的レビューで
BLOCKED ([../loss1c-capture7/PHASE_B_BLOCKED.md](../loss1c-capture7/PHASE_B_BLOCKED.md))。
capture-1〜7 の登録・runner・evidence は保存し置換しない。本登録は runner-only の capture-8 を
fresh paths で登録する Phase A (offline のみ) であり、device 実行・ADB・gate・status・runner・
mock・build・Phase B PASS は行っていない。

## capture-7 Phase B の blocker と capture-8 の修正

- capture-7 runner (`scripts/run_loss1c_capture7.sh`) の `BRANCH="codex/hmx-loss1c-20270102"` が
  dedicated branch `codex/hmx-loss1c-capture7-20270102` と不一致のため、`require_committed_pass`
  が branch 不一致で失敗する。
- capture-8 runner (`scripts/run_loss1c_capture8.sh`) は **同一 branch** 上で
  `BRANCH="codex/hmx-loss1c-capture7-20270102"` (正確な現在 branch 文字列) を設定し、fresh
  capture-8 paths を使用する。再ビルドなし、APK と native/Kotlin/fsreg コードは capture-7 と
  同一 (unchanged)。capture-7 との diff は名前・fresh paths・BRANCH リテラルのみ。

## 予算 (未使用 device 予算を引き継ぐ)

capture-7 は device 未実行 (gate/session/body 使用 0)。capture-8 は capture-7 の未使用予算
(gate 1、session 1、identity check 1、identity recheck 1、instrumentation 1、retry 0) を
引き継ぐ。build は行わない (capture-7 の APK pair を再利用)。

## 対象 (unchanged、capture-7 と同一)

- app APK: `app/build/outputs/apk/debug/app-debug.apk`
  sha256 `7be487a81ad3c528cd297fe3d36f0d93134a3115114790f4cd8b025e2cd9872b`
- test APK: `app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk`
  sha256 `3be4dfe5d738afed2be5993fae99da974461562ed458e2623133db2e97ec40ae`
- `scripts/loss1c_capture_helpers_v2.py` `6070859adcc5692b61d60d33961936cbeb57ce38c56acb926e9238442f20d72e`
- `scripts/validate_loss1c_capture.py` `e0ebc29982c57d30d1fa89b714df481c3fd476d7e5a8bcc3075d9f96471b00cd`
- `scripts/ts3_top_resumed_parser.sh` `9d180edfce8df0aaa1095f31f6b8a7ff1ad05ba4952f060715bfad4f34b3a9db`
- `build/reports/qnn-apk-audit-2.48.txt` `3b2ed1571657df8683a9e27ad94c127e9e9a89997ddc0b02690cc75a4c010abf`
- `build/reports/hvx-apk-audit.txt` `45e4b66136c9b0ae2281f0c23902086a9838065de69e35f9e5b44b171cdb5397`
- `build/private-data/loss1a/manifest.json` `d212bd257fc28fa08f613942dadf7f997547c045499032fc7b6ca4a39d6764b0`

QAIRT 2.48.40.260702 / build `2.48.40.260702151143`、Hexagon SDK 6.6.0.0 (qaic bin layout)。

## fresh paths (capture-8)

- evidence: `docs/evidence/loss1c-capture8/`
- record: `docs/evidence/loss1c-capture8/PHASE_B.md` (`phase_b=PASS` を Phase B で追加)
- gate project: `hexatrain-loss1c-capture8`
- private: `build/loss1c-capture8-private/`
- export: `build/private-data/loss1c-device-c8/<run-uuid>/` (ignored)
- runner: `scripts/run_loss1c_capture8.sh`

## claim の区別

- 既存の untracked `docs/evidence/loss1c-capture5/.gate-claimed/` は capture-5 の旧 claim であり、
  そのまま untracked / unstaged で保持する (commit しない)。
- capture-8 の claim (`docs/evidence/loss1c-capture8/.gate-claimed/`, `.session-claimed/`) は
  まだ存在しない (runner 実行時に作成される)。両者を混同しない。

## コマンド (実行は Phase B PASS 後・承認時のみ)

```
bash scripts/run_loss1c_capture8.sh > docs/evidence/loss1c-capture8/session.txt 2>&1
```

## 検証 (offline、runner 実行なし)

- `static-checks.txt`: `static_checks=PASS fails=0` (`BRANCH` リテラル == `git branch --show-current`
  == origin SHA、fresh paths、README command、capture-7 との diff が名前/fresh paths/BRANCH のみ、
  `bash -n`、hash、APK/コード不変、claim の区別を含む)。
- runner は実行していない (preflight も含む)。device/ADB/gate/status/build/suite は実行していない。

## gaps

- Phase D は未実施。Phase B PASS (`PHASE_B.md`) は未実施。runner は Phase B PASS が commit される
  まで gate 取得前に fail closed する。
- `LOSS1C_CAPTURE_SUPPORTED` は contract-only (accuracy claim・数値 band なし)。
- APK、audit report、loss-1a manifest は ignored build 物であり commit しない。
