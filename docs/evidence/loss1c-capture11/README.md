# loss-1c capture-11 登録 (Phase A、offline のみ)

2027-01-02 JST。branch `codex/hmx-loss1c-capture7-20270102` (capture-10 と同じ dedicated branch)、
親 `a1490489591d03ac317b13f3e9dc100197f8ceeb` (capture-10 登録)。capture-10 は Phase B 静的レビューで
BLOCKED ([../loss1c-capture10/PHASE_B_BLOCKED.md](../loss1c-capture10/PHASE_B_BLOCKED.md))。
capture-1〜10 の登録・runner・evidence は保存し置換しない。本登録は capture-11 の Phase A
(offline のみ) であり、device 実行・ADB・gate・status・runner・mock・build・Phase B PASS は
行っていない。

## capture-10 Phase B の blocker と capture-11 の修正 (runner のみ)

1. **`lock_read_field` の NUL 受理**: `read -d ''` は NUL で rc=0 を返すが rc を無視していた。
   capture-11 は `rrc=$?` を取得し **通常 EOF (rc=1) のみ**を許容する (NUL を含む suffix/trailing
   は拒否)。さらに readable な **regular non-symlink file** (`-f` かつ `! -L`) のみ、非空、
   CR / multiline を拒否する。
2. **`gadb` の sticky loss marker 未強制**: capture-11 は pure predicate `gadb_precheck` を
   追加し、dispatch のたびに **marker を最初に確認し、pins 一致後にも再確認**する。marker が
   あれば pins が一致していても adb を実行せず fail closed (sticky)。prior marker を **決して
   消さない** (`rm -f "$LOCK_LOST_FILE"` を削除)。開始時に既存 marker があれば **stale private
   state** として拒否する。
3. **EPOCHREALTIME / body timestamp / OK rc**: `now_us_from` で **有効な非ゼロ EPOCHREALTIME**
   (digits、integer part > 0、6 桁小数) を要求し、無効なら fail closed。`body_end >= start` を
   body 取得時と `monitor_decision` の両方で強制。`OK` 行の `rc` は **厳密に `0`** であることを
   要求する (`00` や `1` は拒否)。

monitor 閾値 (2s target、3s max = 3000000us、coverage、takeover 0、n>=2)、pinned parser、lock
pin、すべての安全条件は不変。

## 予算 (capture-10 の未使用予算を引き継ぐ)

capture-10 は device 未実行。capture-11 は fresh paths と未使用予算 (1 gate、1 session、1 body、
retry 0) を引き継ぐ。build なし、unchanged APKs と validator v2。

## 対象 (unchanged、capture-10 と同一)

- app APK `7be487a81ad3c528cd297fe3d36f0d93134a3115114790f4cd8b025e2cd9872b`
- test APK `3be4dfe5d738afed2be5993fae99da974461562ed458e2623133db2e97ec40ae`
- `scripts/loss1c_capture_helpers_v2.py` `6070859adcc5692b61d60d33961936cbeb57ce38c56acb926e9238442f20d72e`
- `scripts/validate_loss1c_capture_v2.py` `22591bc623cd0bb96eb3344b3ab26cada7b24a67c957ab9753b7a7068d20956a`
- `scripts/ts3_top_resumed_parser.sh` `9d180edfce8df0aaa1095f31f6b8a7ff1ad05ba4952f060715bfad4f34b3a9db`
- `build/reports/qnn-apk-audit-2.48.txt` `3b2ed1571657df8683a9e27ad94c127e9e9a89997ddc0b02690cc75a4c010abf`
- `build/reports/hvx-apk-audit.txt` `45e4b66136c9b0ae2281f0c23902086a9838065de69e35f9e5b44b171cdb5397`
- `build/private-data/loss1a/manifest.json` `d212bd257fc28fa08f613942dadf7f997547c045499032fc7b6ca4a39d6764b0`

## fresh paths (capture-11)

- evidence: `docs/evidence/loss1c-capture11/`
- record: `docs/evidence/loss1c-capture11/PHASE_B.md` (`phase_b=PASS` を Phase B で追加)
- gate project: `hexatrain-loss1c-capture11`
- private: `build/loss1c-capture11-private/`
- export: `build/private-data/loss1c-device-c11/<run-uuid>/` (ignored)
- runner: `scripts/run_loss1c_capture11.sh`

## コマンド (実行は Phase B PASS 後・承認時のみ)

```
bash scripts/run_loss1c_capture11.sh > docs/evidence/loss1c-capture11/session.txt 2>&1
```

## 検証 (offline、runner 実行なし)

- `static-checks.txt`: `static_checks=PASS fails=0`。
- `timing-tests.txt`: `capture11_timing_tests=PASS fails=0` (pure isolated tests: NUL suffix/
  trailing/only 拒否、symlink 拒否 (WSL)、marker present + matching pins を pure predicate
  `gadb_precheck` で検証 (adb なし)、restored pins 後も marker が勝つ、reversed body timestamps、
  OK rc 1/00 拒否、exact limit 3000000us / over 1us、observed capture-9 gaps 拒否、boundaries、
  valid nonzero EPOCHREALTIME)。
- runner は実行していない (preflight も含む)。device/ADB/gate/status/build/suite は実行していない。

## gaps

- Phase D は未実施。Phase B PASS (`PHASE_B.md`) は未実施。
- `LOSS1C_CAPTURE_SUPPORTED` は contract-only (accuracy claim・数値 band なし)。
- APK、audit report、loss-1a manifest は ignored build 物であり commit しない。
- 既存の untracked claim (`docs/evidence/loss1c-capture5/.gate-claimed/`,
  `docs/evidence/loss1c-capture8/.gate-claimed/`, `docs/evidence/loss1c-capture9/.gate-claimed/`)
  はそのまま保持する。
