# loss1d-2 rev2 (mode 56, host-only packaging) — Phase A 登録

2027-01-02 JST。branch `codex/hmx-loss1d-2-20270102` (親 `3a2cc2a`)。rev2 は **host-only
packaging registration** であり r1 の retry ではない。r1 の prereg / runner / evidence
(`docs/evidence/loss1d2-body-0x0C2A6018/`、BUILD_STOP 含む) は保存し置換しない。

- binding prereg: [hmx-v81-loss1d-2-device-prereg-rev2.md](../../hmx-v81-loss1d-2-device-prereg-rev2.md)
- DSP skel: r1 で成功した pinned Mode56 skel `build/d8skel/loss1d2-body-r1.so` sha256
  `0c426abf09b7e1ca3a249595d8f066188408c7c78cbc5a00ec68bb85b3bf08db` を再利用 (再ビルドなし)。
- host: `scripts/build_hmx_loss1d2_host_only.ps1` で NDK clang ビルド
  (`build/n1host/loss1d2-rev2/hexatrain_hmx_acc_residual_test`)。r1 host compile 失敗の
  include 修正 (`-I build\loss1d1gen`) 済み。
- runner: `scripts/run_loss1d2_rev2_body.sh` (fresh rev2 evidence/project/private/devdir、
  skel pin = r1 skel sha、host/stub/parser pins は成功した rev2 host build 後に記入)。
- offline audits: `audit_loss1d2_includes.py` (skel/host の実引数から別々の include list、
  host legacy flag 削除の negative が fail、embedded ref 必須、symbol/macro 衝突なし)、
  `audit_loss1d2_rev2_runner.py`、`audit_loss1d2_contract.py`、既存の PC テスト群。

## 保留 (owner return まで)

device/ADB/gate/status/runner 実行、scheduling、Phase B PASS、Phase D は owner の明示 return まで
行わない。
