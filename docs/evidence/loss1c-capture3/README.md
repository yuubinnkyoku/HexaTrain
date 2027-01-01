# loss-1c capture-3 登録 (Phase A、offline のみ)

2027-01-02 JST。branch `codex/hmx-loss1c-20270102`、親 `4e387bc1324392f8c2e8e3ade0bdd06cd3871c6e`
(capture-2 登録)。capture-2 は独立 Phase B 静的レビューで BLOCKED
([../loss1c-capture2/PHASE_B_BLOCKED.md](../loss1c-capture2/PHASE_B_BLOCKED.md))。capture-1/2 の
登録・runner・evidence は保存し置換しない。本登録は runner-only の capture-3 を fresh paths で
登録する Phase A (offline のみ) であり、device 実行・ADB・gate・status・mock runner・
PREVALIDATION/PASS・Phase D は行っていない。APK は capture-1/2 と同一 (unchanged、build なし)。

## 予算 (capture-1/2 の未使用予算を引き継ぐ)

capture-1/2 は Phase B BLOCKED で未実行 (使用 0)。capture-3 の予算: gate 1、session 1、
identity check 1、identity recheck (instrumentation 前) 1、instrumentation 1、retry 0。

## 対象 APK (unchanged)

- app APK: `app/build/outputs/apk/debug/app-debug.apk`
  sha256 `63f8b755da439c600dfb3532a8c380429a133646ecef62c7699fe6a7281da7a5`
- test APK: `app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk`
  sha256 `ba234c888bac6359a251be87e4fffc1ae945f0acc94992e3f0e8cf79a416a65e`

QAIRT 2.48.40.260702 / build `2.48.40.260702151143`、Hexagon SDK 6.6.0.0 (qaic bin layout)。

## fresh paths (capture-3)

- evidence: `docs/evidence/loss1c-capture3/`
- record: `docs/evidence/loss1c-capture3/PHASE_B.md` (`phase_b=PASS` を Phase B で追加)
- gate project: `hexatrain-loss1c-capture3`
- private: `build/loss1c-capture3-private/`
- export: `build/private-data/loss1c-device-c3/<run-uuid>/` (ignored)
- runner: `scripts/run_loss1c_capture3.sh`
- shared helpers: `scripts/loss1c_capture_helpers.py`

## 固定 hash

| artifact | sha256 |
| --- | --- |
| app APK | `63f8b755da439c600dfb3532a8c380429a133646ecef62c7699fe6a7281da7a5` |
| test APK | `ba234c888bac6359a251be87e4fffc1ae945f0acc94992e3f0e8cf79a416a65e` |
| `scripts/validate_loss1c_capture.py` | `e0ebc29982c57d30d1fa89b714df481c3fd476d7e5a8bcc3075d9f96471b00cd` |
| `scripts/loss1c_capture_helpers.py` | `4b45beb2c216dacf17932e7e2c90c706e0d4b4fd682783387106043a7f456fd2` |
| `scripts/ts3_top_resumed_parser.sh` | `9d180edfce8df0aaa1095f31f6b8a7ff1ad05ba4952f060715bfad4f34b3a9db` |
| `build/reports/qnn-apk-audit-2.48.txt` | `58af05c262373761f77347d15f42d47d2116a2511faa2614a3eb4e597863a850` |
| `build/reports/hvx-apk-audit.txt` | `240e413ec7da362be5aa405d9a2fd8d42ae8c0b52501fb3856154e97fe63a9f9` |
| `build/private-data/loss1a/manifest.json` | `d212bd257fc28fa08f613942dadf7f997547c045499032fc7b6ca4a39d6764b0` |

runner は gate 取得前に上記 8 個の hash を照合する。audit は raw file の sha256 検証後に
helper で CRLF を正規化して binding 行 (`status=SUCCESS`、`apk_sha256` / `test_apk_sha256`、
`qairt_build_id`) を確認する。loss-1a manifest は gate 内の validator 実行前にも再照合する。

## capture-3 の修正点 (capture-2 Phase B blocker 対応)

1. **Windows path**: `pwd -W` は `D:/...` を返し `PAIR%%:*` が `D` に切り詰めるため、
   明示的な `check_hash FILE WANT` 関数に変更 (path と digest を別引数で渡す)。
2. **audit CRLF**: 実際の audit report は CRLF (QNN 16 CR / HVX 13 CR)。raw sha256 検証後に
   helper `audit` が CRLF 正規化してから exact 行を照合する。
3. **4096 バイト space-padded status JSON**: `HeadlessTestState` は改行なしで 4096 バイトを
   書くため、run-as sh probe が `STATUS_PRESENT` / `STATUS_MISSING` sentinel と改行区切りの
   `RUNAS_RC=` を出力する。helper `status` が valid JSON を parse し、active/terminal/unknown/
   invalid/run-as error を区別する。
4. **パッケージ不在**: 厳密な成功 `pm list packages` 出力 (全行 `package:<name>`) で不在を
   確立し、エラー/不正出力は unknown (stop)。services は認識済みヘッダ
   (`ACTIVITY MANAGER SERVICES`) とエラー文字列なしを要求。
5. **sentinel と symlink**: 曖昧な "not found" マッチを廃し、run-as sh 内の明示的な
   `STATUS_MISSING` / `ROOT_MISSING` / `ROOT_SYMLINK` / `ROOT_NOT_DIR` / `PARENT_INACCESSIBLE`
   / `DIR_MISSING` / `DIR_SYMLINK` sentinel を使う。root と capture dir の symlink を拒否し、
   parent のアクセス可能性を body 前に検証する。
6. **PRE entries を body 前に検証**する。
7. **`ls -l` の `total N` ヘッダ**: helper `capture` が optional ヘッダを許容し、regular file
   のみ、厳密・一意な名前、61 ファイル (manifest + 60) を要求する。
8. **追加の status/final code 行**: `INSTRUMENTATION_STATUS_CODE:` は 1 と 0 の各 1 のみ、
   `INSTRUMENTATION_CODE:` は -1 の 1 のみを許し、-1/-3 等の追加行を拒否する。
   class/method/code マーカーは行内の occurrence で数え、anchored 行と一致しない行を拒否する。
9. **validator stdout の CRLF 正規化**: Windows Python の `\r\n` を正規化してから
   `terminal=` 行を anchored grep する。
10. **共有 helper**: 判定ロジックを `scripts/loss1c_capture_helpers.py` (pure host Python、
    hash pin) に集約し、runner は helper を呼ぶ。テストは同じ production 関数を直接検証する
    (decision logic の重複なし)。
11. rev4.3 の lock pin、単一 `gadb` ラッパー、literal gate 1 回・gate status/mem なし、
    one-shot claim・single-use session、committed Phase B PASS の pre-gate/inside-gate 検証、
    monitor 2 秒 anchor・stop flag (kill なし)・gap 3 秒・takeover 0・start/end 被覆、
    sanitized stop evidence、`finish` の device 読みなしを維持。

## コマンド (実行は Phase B PASS 後・承認時のみ)

```
bash scripts/run_loss1c_capture3.sh > docs/evidence/loss1c-capture3/session.txt 2>&1
```

## 検証 (offline、runner 実行なし)

- `static-checks.txt`: `static_checks=PASS fails=0` (`bash -n`、`py_compile` 含む)。
- `helper-fixtures.txt`: `helper_fixtures=PASS fails=0` — shared helper の pure offline
  test (4096 padded status、CRLF、実 audit report の CRLF、Windows path、`total N`、
  error 出力、unreadable 入力、追加 code 行 -1/-3 拒否)。
- `validator-fixtures.txt`: `validator_fixtures=PASS fails=0` (capture-1 と同じ validator
  synthetic fixtures)。
- runner は実行していない (preflight も含む)。shell/ADB/gate/status/device/build/Fast/Host
  suite は実行していない。

## gaps

- device 実行 (Phase D) は未実施。gate 取得・install・instrumentation・capture export・
  validator 実行の実機結果はない。
- 独立 Phase B 検証 (`PHASE_B.md` の `phase_b=PASS`) は未実施。runner は Phase B PASS が
  commit されるまで gate 取得前に fail closed する。
- `LOSS1C_CAPTURE_SUPPORTED` は contract-only であり、accuracy claim・数値 acceptance band
  ではない。capture 後の独立 replay は別工程。
- audit report、APK、loss-1a manifest は ignored build 物であり commit しない。
