# loss1d-2 rev3 (mode 56, runner-only fix) — Phase A 登録

2027-01-02 JST。branch `codex/hmx-loss1d-2-20270102` (親 `85e9bc9`)。rev3 は **runner-only fix**
であり r1/rev2 の retry ではない。r1 の prereg/runner/evidence (BUILD_STOP) と rev2 の
prereg/runner/evidence (PHASE_B_BLOCKED) は保存し置換しない。

- binding prereg: [hmx-v81-loss1d-2-device-prereg-rev3.md](../../hmx-v81-loss1d-2-device-prereg-rev3.md)
- rev2 BLOCKED 記録: [../loss1d2-rev2-body-0x0C2A6018/PHASE_B_BLOCKED.md](../loss1d2-rev2-body-0x0C2A6018/PHASE_B_BLOCKED.md)
- runner: `scripts/run_loss1d2_rev3_body.sh` — `WT` は `pwd -W` の drive 形式 (POSIX fallback なし)、
  `REPORT_PARSER="$WT/scripts/loss1d2_parse_report.py"`、active-run fail-closed 強化
  (ps / pidof / services)。
- 同一 build/fixture: skel `build/d8skel/loss1d2-body-r1.so` sha256
  `0c426abf09b7e1ca3a249595d8f066188408c7c78cbc5a00ec68bb85b3bf08db`、host
  `build/n1host/loss1d2-rev2/hexatrain_hmx_acc_residual_test` sha256
  `251df05145cdc2ac1bb38b3b67c460d8e3abf056ab113d3747c56f25a83f76dc`、stub
  `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1`、parser
  `eb64128d0fd308ab59f3bbb672746d7ce62754911b03049de2a8f7f34a2d1481`。
- offline audits: `audit_loss1d2_rev3_runner.py` (path mutation 含む)、`audit_loss1d2_rev2_runner.py`、
  `audit_loss1d2_runner.py`、`audit_loss1d2_contract.py`、`audit_loss1d2_includes.py`、PC テスト群。

## 保留 (owner return まで)

device/ADB/gate/status/runner 実行、scheduling、build、Phase B PASS、Phase D は owner の明示
return まで行わない。
