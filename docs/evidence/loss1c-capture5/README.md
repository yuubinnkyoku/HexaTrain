# loss-1c capture-5 登録 (Phase A、offline のみ)

2027-01-02 JST。branch `codex/hmx-loss1c-20270102`、親 `010e7794d7a3d6e09462482674f498f5d9d49c2a`
(capture-4 Phase E 記録)。capture-4 は Phase E で BLOCKED
([../loss1c-capture4/PHASE_E.md](../loss1c-capture4/PHASE_E.md))。capture-1/2/3/4 の登録・
runner・pinned helper/validator・evidence は保存し置換しない。本登録は runner-only の
capture-5 を fresh paths で登録する Phase A (offline のみ) であり、device 実行・ADB・gate・
status・mock runner・PREVALIDATION/PASS・Phase D は行っていない。APK・helper v2・validator・
parser は capture-4 と同一 (unchanged、build なし)。

## 予算 (capture-1/2/3/4 の未使用予算を引き継ぐ)

capture-1/2/3/4 は gate 前で未実行 (使用 0)。capture-5 の予算: gate 1、session 1、identity
check 1、identity recheck (instrumentation 前) 1、instrumentation 1、retry 0。

## 対象 (unchanged)

- app APK: `app/build/outputs/apk/debug/app-debug.apk`
  sha256 `63f8b755da439c600dfb3532a8c380429a133646ecef62c7699fe6a7281da7a5`
- test APK: `app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk`
  sha256 `ba234c888bac6359a251be87e4fffc1ae945f0acc94992e3f0e8cf79a416a65e`
- `scripts/loss1c_capture_helpers_v2.py` sha256 `6070859adcc5692b61d60d33961936cbeb57ce38c56acb926e9238442f20d72e`
- `scripts/validate_loss1c_capture.py` sha256 `e0ebc29982c57d30d1fa89b714df481c3fd476d7e5a8bcc3075d9f96471b00cd`
- `scripts/ts3_top_resumed_parser.sh` sha256 `9d180edfce8df0aaa1095f31f6b8a7ff1ad05ba4952f060715bfad4f34b3a9db`
- `build/reports/qnn-apk-audit-2.48.txt` sha256 `58af05c262373761f77347d15f42d47d2116a2511faa2614a3eb4e597863a850`
- `build/reports/hvx-apk-audit.txt` sha256 `240e413ec7da362be5aa405d9a2fd8d42ae8c0b52501fb3856154e97fe63a9f9`
- `build/private-data/loss1a/manifest.json` sha256 `d212bd257fc28fa08f613942dadf7f997547c045499032fc7b6ca4a39d6764b0`

QAIRT 2.48.40.260702 / build `2.48.40.260702151143`、Hexagon SDK 6.6.0.0 (qaic bin layout)。

## fresh paths (capture-5)

- evidence: `docs/evidence/loss1c-capture5/`
- record: `docs/evidence/loss1c-capture5/PHASE_B.md` (`phase_b=PASS` を Phase B で追加)
- gate project: `hexatrain-loss1c-capture5`
- private: `build/loss1c-capture5-private/`
- export: `build/private-data/loss1c-device-c5/<run-uuid>/` (ignored)
- runner: `scripts/run_loss1c_capture5.sh`

## capture-5 の最小修正 (capture-4 Phase E blocker 対応)

capture-4 Phase D は gate 取得前の hash preflight (exit 92) で停止した。原因は Git Bash から
起動した runner の `helper()` が Windows `python` に Git Bash 形式のパス
(`/d/.../scripts/loss1c_capture_helpers_v2.py`) を渡し、Windows 形式に変換されず helper を
開けなかったこと。

capture-5 の差分は runner のパス式と fresh 名のみ:

- `WT` を repo root で `pwd -W` により取得し、Windows drive form (`^[A-Za-z]:/`) を検証する
  (fallback なし。非 drive form は exit 92)。
- `HELPERS="$WT/scripts/loss1c_capture_helpers_v2.py"` と
  `VALIDATOR="$WT/scripts/validate_loss1c_capture.py"` (Windows drive form)。
- `MSYS_NO_PATHCONV=1` を維持。shell 用パス (`SCRIPT_DIR`, `CHECK_FILE`,
  `source "$PARSER"`) は従来どおり POSIX 形式。
- それ以外 (gate / lock pin / gadb / identity / active-run チェック / sequential install /
  monitor / helper v2 呼び出し / instrumentation 検証 / validator CRLF 正規化 / terminal /
  stop evidence) は capture-4 と同一。

## コマンド (実行は Phase B PASS 後・承認時のみ)

```
bash scripts/run_loss1c_capture5.sh > docs/evidence/loss1c-capture5/session.txt 2>&1
```

## 検証 (offline、runner 実行なし)

- `static-checks.txt`: `static_checks=PASS fails=0` (`bash -n`、capture-4 との diff 確認含む)。
- `path-smoke.txt`: Git Bash `MSYS_NO_PATHCONV=1` で `WT="$(pwd -W)"`、helper audit qnn/hvx
  (実 audit report、Windows-form パス) が両方 OK、validator `--help` OK、synthetic fixture の
  validator CLI が `terminal=LOSS1C_CAPTURE_SUPPORTED` (runner は実行していない)。
- `helper-fixtures.txt`: `helper_v2_fixtures=PASS fails=0`。
- `validator-fixtures.txt`: `validator_fixtures=PASS fails=0`。
- runner は実行していない (preflight も含む)。device/ADB/gate/status/build/Fast/Host suite は
  実行していない。

## gaps

- device 実行 (Phase D) は未実施。gate 取得・install・instrumentation・capture export・
  validator 実行の実機結果はない。
- 独立 Phase B 検証 (`PHASE_B.md` の `phase_b=PASS`) は未実施。runner は Phase B PASS が
  commit されるまで gate 取得前に fail closed する。
- `LOSS1C_CAPTURE_SUPPORTED` は contract-only であり、accuracy claim・数値 acceptance band
  ではない。capture 後の独立 replay は別工程。
- audit report、APK、loss-1a manifest は ignored build 物であり commit しない。
