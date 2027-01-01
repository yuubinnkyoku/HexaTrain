# loss-1c capture-4 登録 (Phase A、offline のみ)

2027-01-02 JST。branch `codex/hmx-loss1c-20270102`、親 `d39cab7d64ad43e3517bb6c9b2ee70a578972567`
(capture-3)。capture-3 は独立 Phase B 静的レビューで BLOCKED
([../loss1c-capture3/PHASE_B_BLOCKED.md](../loss1c-capture3/PHASE_B_BLOCKED.md))。
capture-1/2/3 の登録・runner・pinned helper・evidence は保存し置換しない。本登録は runner-only の
capture-4 を fresh paths と versioned helper v2 で登録する Phase A (offline のみ) であり、
device 実行・ADB・gate・status・mock runner・PREVALIDATION/PASS・Phase D は行っていない。
APK は capture-1/2/3 と同一 (unchanged、build なし)。

## 予算 (capture-1/2/3 の未使用予算を引き継ぐ)

capture-1/2/3 は Phase B BLOCKED で未実行 (使用 0)。capture-4 の予算: gate 1、session 1、
identity check 1、identity recheck (instrumentation 前) 1、instrumentation 1、retry 0。

## 対象 APK (unchanged)

- app APK: `app/build/outputs/apk/debug/app-debug.apk`
  sha256 `63f8b755da439c600dfb3532a8c380429a133646ecef62c7699fe6a7281da7a5`
- test APK: `app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk`
  sha256 `ba234c888bac6359a251be87e4fffc1ae945f0acc94992e3f0e8cf79a416a65e`

QAIRT 2.48.40.260702 / build `2.48.40.260702151143`、Hexagon SDK 6.6.0.0 (qaic bin layout)。

## fresh paths (capture-4)

- evidence: `docs/evidence/loss1c-capture4/`
- record: `docs/evidence/loss1c-capture4/PHASE_B.md` (`phase_b=PASS` を Phase B で追加)
- gate project: `hexatrain-loss1c-capture4`
- private: `build/loss1c-capture4-private/`
- export: `build/private-data/loss1c-device-c4/<run-uuid>/` (ignored)
- runner: `scripts/run_loss1c_capture4.sh`
- versioned helper: `scripts/loss1c_capture_helpers_v2.py`

## 固定 hash

| artifact | sha256 |
| --- | --- |
| app APK | `63f8b755da439c600dfb3532a8c380429a133646ecef62c7699fe6a7281da7a5` |
| test APK | `ba234c888bac6359a251be87e4fffc1ae945f0acc94992e3f0e8cf79a416a65e` |
| `scripts/validate_loss1c_capture.py` | `e0ebc29982c57d30d1fa89b714df481c3fd476d7e5a8bcc3075d9f96471b00cd` |
| `scripts/loss1c_capture_helpers_v2.py` | `6070859adcc5692b61d60d33961936cbeb57ce38c56acb926e9238442f20d72e` |
| `scripts/ts3_top_resumed_parser.sh` | `9d180edfce8df0aaa1095f31f6b8a7ff1ad05ba4952f060715bfad4f34b3a9db` |
| `build/reports/qnn-apk-audit-2.48.txt` | `58af05c262373761f77347d15f42d47d2116a2511faa2614a3eb4e597863a850` |
| `build/reports/hvx-apk-audit.txt` | `240e413ec7da362be5aa405d9a2fd8d42ae8c0b52501fb3856154e97fe63a9f9` |
| `build/private-data/loss1a/manifest.json` | `d212bd257fc28fa08f613942dadf7f997547c045499032fc7b6ca4a39d6764b0` |

capture-3 の pinned helper (`scripts/loss1c_capture_helpers.py`, `4b45beb2…`) は保存し変更しない。

## capture-4 の修正点 (capture-3 Phase B blocker 対応)

1. **exact missing frame**: `STATUS_MISSING` / `ROOT_MISSING` / `PARENT_MISSING` / `DIR_MISSING`
   等の sentinel は exact な 2 行 (`<SENTINEL>` + `RUNAS_RC=0`) のみ許し、body・他 marker・
   LIST_RC・stderr 行があれば `ERROR` (missing 扱いしない)。独立 negative control
   (`Permission denied\nSTATUS_MISSING\nRUNAS_RC=0`、`ROOT_MISSING\nLIST_RC=1\nRUNAS_RC=0`)
   は helper v2 で拒否されることを test で確認。
2. **status probe 厳格化**: cwd の searchable/readable を要求。parent (`files`, `files/headless`)
   の存在・accessible・symlink を検査し、missing parent は accessible parent 下で verified
   absent の場合のみ `PARENT_MISSING`。status file は symlink/nonregular を拒否。
   `cat` 失敗は `CAT_RC` で伝播。present frame は `<padded json>\nSTATUS_PRESENT\nCAT_RC=0\nRUNAS_RC=0`。
3. **stderr を捨てない**: probe は remote `sh -c '...' 2>&1` で stderr を stdout に統合し、
   adb 側でも `2>&1`。余分行は exact frame で拒否される。
4. **`no_backup` 不在**: 初回起動前に genuine に存在しない場合があるため、accessible cwd 下で
   verified absent の `PARENT_MISSING` を PRE のみ許容 (`parse_root_listing(pre=True)` のみ
   `MISSING_ROOT`)。POST では `ERROR`。`no_backup` の symlink は拒否。
5. **capture dir probe**: cwd/parent accessible、`DIR_SYMLINK`、`DIR_MISSING`、`DIR_NOT_DIR`
   (非ディレクトリ/非accessible) を exact frame で扱う。
6. **private decision input write 検査**: `headless-status.txt`、`pre-listing.txt`、
   `post-listing.txt`、`capture-listing.txt`、`pidof.txt`、`services.txt`、`packages.txt`
   への write 失敗を stop する。
7. **helper stdout の LF 化**: helper v2 は `sys.stdout.reconfigure(newline="\n")` で source 側
   から LF を出力し、runner の `helper()` も `tr -d '\r'` で防御的に CR を除去する
   (Windows の multiline CR が command substitution に残る問題)。
8. **helper v2 の `diff` CLI 修正**: capture-3 helper の `diff` が `len(argv) == 5` を要求する
   潜在バグ (`helper diff pre post` は argv 長 4) を v2 で `len(argv) == 4` に修正。
9. **追加の end-to-end 確認**: probe parent symlink 拒否 (`files`, `files/headless`, `no_backup`,
   `$CAPTURE_ROOT`)、`-r` readable 検査、v2 helper の CLI 各コマンド引数長、`audit` CLI、
   validator stdout CRLF 正規化、instrumentation の追加 code 行拒否、`ls -l` `total N`、
   `finish` の device 読みなし、lock pin / gadb / literal gate / claim / session / monitor を維持。

## コマンド (実行は Phase B PASS 後・承認時のみ)

```
bash scripts/run_loss1c_capture4.sh > docs/evidence/loss1c-capture4/session.txt 2>&1
```

## 検証 (offline、runner 実行なし)

- `static-checks.txt`: `static_checks=PASS fails=0` (`bash -n`、`py_compile` 含む)。
- `helper-fixtures.txt`: `helper_v2_fixtures=PASS fails=0` — helper v2 の pure offline test
  (独立 negative controls、exact frame、padded status、`total N`、error 出力、実 audit report
  の CRLF、`sys.executable` subprocess による exact CLI byte 出力 = LF のみ)。
- `validator-fixtures.txt`: `validator_fixtures=PASS fails=0`。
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
