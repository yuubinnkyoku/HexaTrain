# loss-1c capture-9 登録 (Phase A、offline のみ)

2027-01-02 JST。branch `codex/hmx-loss1c-capture7-20270102` (capture-8 と同じ dedicated branch)、
親 `91eabf5c0beb7e3ecaae6b491ff180ebff15dca7` (capture-8 Phase D evidence)。capture-8 は Phase E で
`LOSS1C_CAPTURE_CONTRACT_FAILED` (stop 2) 確定
([../loss1c-capture8/PHASE_E.md](../loss1c-capture8/PHASE_E.md))。capture-1〜8 の登録・runner・
evidence は保存し置換しない。本登録は capture-9 の Phase A (offline のみ) であり、device 実行・
ADB・gate・status・runner・mock・build・Phase B PASS は行っていない。

## capture-8 Phase E の原因と capture-9 の修正

- 契約失敗の原因は initial momentum digest ではない (initial momentum は 6 行列とも zero で正しい)。
- 実際の原因は validator の step `effective_lr.momentum` 比較: production の float32 値は
  `0.9499999881` に serialize されるが、validator (v1) が decimal `0.95` と `1e-9` tolerance で
  比較していたため `step1_momentum` / `step2_momentum` が失敗した。
- capture-9 は versioned validator `scripts/validate_loss1c_capture_v2.py` を pin し、v1 は不変の
  まま保存する。

## 厳密な serialized step metadata (frozen)

production float32 と C++ `std::setprecision(10)` に基づく frozen step decimals と binary32 LE:

| field | JSON numeric (exact) | binary32 LE |
| --- | --- | --- |
| step `effective_lr.muon` | `0.004999999888` | `0ad7a33b` |
| step `effective_lr.aux_adam` | `0.002199999988` | `e02d103b` |
| step `effective_lr.momentum` | `0.9499999881` | `3333733f` |

- step `effective_lr` は JSON numeric が frozen step decimal と exact 一致し、binary32 とも一致する
  ことを要求する。bool / 非有限 / 型違い / 欠落は拒否する。
- tolerance の増加はしない (v1 の tolerance helper は v2 で使わない)。
- provenance の nominal literal values (`0.005`, `0.0022`, `0.95`) は step とは別の exact literal
  チェックとする。

## 新しい synthetic tests (`scripts/test_validate_loss1c_capture_v2.py`)

- native serialization (`'%.10g' % f32(value)`) で fixture を生成する。
- 負例: step での nominal `.95`、隣接 f32 (両方向)、wrong type (bool/string)、missing、
  zero initial state corruption、provenance nominal 改変。
- genuine host-generated synthetic manifest metadata (`build/private-data/loss1c/host-ok-1/manifest.json`)
  を offline で検証する (利用可能な場合)。capture-8 の tensor は再利用しない。

## 予算 (capture-8 の未使用予算を引き継ぐ)

capture-8 は gate/session/instrumentation を 1 回使用し retry 0 (device 実行済み)。
capture-9 は新規予算 (1 gate、1 session、1 instrumentation、retry 0) を要求し、build は行わない
(audited APK pair は不変)。

## 対象 (unchanged、capture-8 と同一)

- app APK `7be487a81ad3c528cd297fe3d36f0d93134a3115114790f4cd8b025e2cd9872b`
- test APK `3be4dfe5d738afed2be5993fae99da974461562ed458e2623133db2e97ec40ae`
- `scripts/loss1c_capture_helpers_v2.py` `6070859adcc5692b61d60d33961936cbeb57ce38c56acb926e9238442f20d72e`
- `scripts/validate_loss1c_capture_v2.py` `22591bc623cd0bb96eb3344b3ab26cada7b24a67c957ab9753b7a7068d20956a`
- `scripts/ts3_top_resumed_parser.sh` `9d180edfce8df0aaa1095f31f6b8a7ff1ad05ba4952f060715bfad4f34b3a9db`
- `build/reports/qnn-apk-audit-2.48.txt` `3b2ed1571657df8683a9e27ad94c127e9e9a89997ddc0b02690cc75a4c010abf`
- `build/reports/hvx-apk-audit.txt` `45e4b66136c9b0ae2281f0c23902086a9838065de69e35f9e5b44b171cdb5397`
- `build/private-data/loss1a/manifest.json` `d212bd257fc28fa08f613942dadf7f997547c045499032fc7b6ca4a39d6764b0`

## fresh paths (capture-9)

- evidence: `docs/evidence/loss1c-capture9/`
- record: `docs/evidence/loss1c-capture9/PHASE_B.md` (`phase_b=PASS` を Phase B で追加)
- gate project: `hexatrain-loss1c-capture9`
- private: `build/loss1c-capture9-private/`
- export: `build/private-data/loss1c-device-c9/<run-uuid>/` (ignored)
- runner: `scripts/run_loss1c_capture9.sh`

## コマンド (実行は Phase B PASS 後・承認時のみ)

```
bash scripts/run_loss1c_capture9.sh > docs/evidence/loss1c-capture9/session.txt 2>&1
```

## 検証 (offline、runner 実行なし)

- `static-checks.txt`: `static_checks=PASS fails=0` (`BRANCH` リテラル == `git branch --show-current`
  == origin SHA、v2 validator pin、fresh paths、capture-8 との diff、`bash -n`、hash、claim 区別、
  v2 fixtures / v1 fixtures / `--help` の pure CLI tests を含む)。
- `validator-v2-fixtures.txt`: `validator_v2_fixtures=PASS fails=0`。
- `validator-v1-fixtures.txt`: `validator_fixtures=PASS fails=0` (v1 保存確認)。
- runner は実行していない (preflight も含む)。device/ADB/gate/status/build/suite は実行していない。

## gaps

- Phase D は未実施。Phase B PASS (`PHASE_B.md`) は未実施。
- `LOSS1C_CAPTURE_SUPPORTED` は contract-only (accuracy claim・数値 band なし)。
- APK、audit report、loss-1a manifest は ignored build 物であり commit しない。
- 既存の untracked claim (`docs/evidence/loss1c-capture5/.gate-claimed/`,
  `docs/evidence/loss1c-capture8/.gate-claimed/`) はそのまま保持する。
