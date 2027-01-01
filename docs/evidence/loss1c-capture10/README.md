# loss-1c capture-10 登録 (Phase A、offline のみ)

2027-01-02 JST。branch `codex/hmx-loss1c-capture7-20270102` (capture-9 と同じ dedicated branch)、
親 `65b50b17e0b839a6d1cfce92b597926a56d90e32` (capture-9 Phase D evidence)。capture-9 は Phase E で
BLOCKED (stop 6) 確定 ([../loss1c-capture9/PHASE_E.md](../loss1c-capture9/PHASE_E.md))。
capture-1〜9 の登録・runner・evidence は保存し置換しない。本登録は capture-10 の Phase A
(offline のみ) であり、device 実行・ADB・gate・status・runner・mock・build・Phase B PASS は
行っていない。

## capture-9 Phase E の原因と capture-10 の修正

capture-9 の monitor samples は 47/51/53/56/59/01 秒 (gaps 4, 2, 3, 3, 2 秒) で、最初の gap が
3 秒超だったため coverage 条件で停止した (stop 6)。原因は monitor loop の hot path で
`date` / `awk` / `head` / `cut` などの外部プロセスを毎回 spawn していたこと。

capture-10 の変更 (runner のみ):

- **Bash builtins で lock を読む**: every adb の直前に `lock_read_field` が `read -r -d ''` builtin
  で lock file の全体を読む (missing / empty / unexpected multiline / CR で失敗、3 pin 完全一致、
  sticky loss marker)。`cat`/`tr`/`grep` を hot path から除去。
- **parsed fields と first baseline は `IFS read`**: `head`/`cut` を使わない。
- **EPOCHREALTIME の microsecond 整数演算 + builtin `printf`**: timestamps
  (`YYYY-MM-DDTHH:MM:SS.ffffffZ`、`TZ=UTC printf '%(...)T'`) と sleep 時間
  (`printf '%d.%06d'`) を生成。monitor scheduling から外部 `date`/`awk` を除去。
- **subsecond sample starts を記録**し、全 interval に `<= 3000000us` を強制。時間 regression
  (`t_us < prev`) を拒否。2 秒 target、first と final を含む全 sample を保持 (startup sample の
  破棄なし)、coverage (first <= body_start, last >= body_end)、focus takeover 0、n >= 2 は不変。
- **pinned parser は維持** (`source "$PARSER"`, `EXPECT_PARSER_SHA` 不変)。
- 新しい adb 呼び出しや bypass は追加していない。

## 予算 (fresh)

capture-10 は fresh budget: 1 gate、1 session、1 body、retry 0。unchanged APKs と validator v2
(build なし)。

## 対象 (unchanged、capture-9 と同一)

- app APK `7be487a81ad3c528cd297fe3d36f0d93134a3115114790f4cd8b025e2cd9872b`
- test APK `3be4dfe5d738afed2be5993fae99da974461562ed458e2623133db2e97ec40ae`
- `scripts/loss1c_capture_helpers_v2.py` `6070859adcc5692b61d60d33961936cbeb57ce38c56acb926e9238442f20d72e`
- `scripts/validate_loss1c_capture_v2.py` `22591bc623cd0bb96eb3344b3ab26cada7b24a67c957ab9753b7a7068d20956a`
- `scripts/ts3_top_resumed_parser.sh` `9d180edfce8df0aaa1095f31f6b8a7ff1ad05ba4952f060715bfad4f34b3a9db`
- `build/reports/qnn-apk-audit-2.48.txt` `3b2ed1571657df8683a9e27ad94c127e9e9a89997ddc0b02690cc75a4c010abf`
- `build/reports/hvx-apk-audit.txt` `45e4b66136c9b0ae2281f0c23902086a9838065de69e35f9e5b44b171cdb5397`
- `build/private-data/loss1a/manifest.json` `d212bd257fc28fa08f613942dadf7f997547c045499032fc7b6ca4a39d6764b0`

## fresh paths (capture-10)

- evidence: `docs/evidence/loss1c-capture10/`
- record: `docs/evidence/loss1c-capture10/PHASE_B.md` (`phase_b=PASS` を Phase B で追加)
- gate project: `hexatrain-loss1c-capture10`
- private: `build/loss1c-capture10-private/`
- export: `build/private-data/loss1c-device-c10/<run-uuid>/` (ignored)
- runner: `scripts/run_loss1c_capture10.sh`

## コマンド (実行は Phase B PASS 後・承認時のみ)

```
bash scripts/run_loss1c_capture10.sh > docs/evidence/loss1c-capture10/session.txt 2>&1
```

## 検証 (offline、runner 実行なし)

- `static-checks.txt`: `static_checks=PASS fails=0` (`BRANCH` リテラル == `git branch --show-current`
  == origin SHA、fresh paths、hash、claim 区別、`bash -n`、timing tests を含む)。
- `timing-tests.txt`: `capture10_timing_tests=PASS fails=0` (pure host timing decision tests:
  観測 capture-9 gaps の拒否、exact limit 3000000us、1us over、time regression、start/end
  coverage、takeover、n<2、bad content、lock file の missing/empty/multiline/CRLF、iso/utc 変換)。
- runner は実行していない (preflight も含む)。device/ADB/gate/status/build/suite は実行していない。

## gaps

- Phase D は未実施。Phase B PASS (`PHASE_B.md`) は未実施。
- `LOSS1C_CAPTURE_SUPPORTED` は contract-only (accuracy claim・数値 band なし)。
- APK、audit report、loss-1a manifest は ignored build 物であり commit しない。
- 既存の untracked claim (`docs/evidence/loss1c-capture5/.gate-claimed/`,
  `docs/evidence/loss1c-capture8/.gate-claimed/`, `docs/evidence/loss1c-capture9/.gate-claimed/`)
  はそのまま保持する。
