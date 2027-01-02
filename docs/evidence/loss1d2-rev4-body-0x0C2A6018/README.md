# loss1d-2 rev4 (mode 56, runner-only fix) — Phase A 登録

2027-01-02 JST。branch `codex/hmx-loss1d-2-20270102` (親 `d75fd2d`)。rev4 は **runner-only fix**
であり r1/rev2/rev3 の retry ではない。r1 (BUILD_STOP)、rev2 (PHASE_B_BLOCKED)、rev3
(PHASE_B_BLOCKED) の prereg/runner/evidence は保存し置換しない。

- binding prereg: [hmx-v81-loss1d-2-device-prereg-rev4.md](../../hmx-v81-loss1d-2-device-prereg-rev4.md)
- rev3 BLOCKED 記録: [../loss1d2-rev3-body-0x0C2A6018/PHASE_B_BLOCKED.md](../loss1d2-rev3-body-0x0C2A6018/PHASE_B_BLOCKED.md)
- runner: `scripts/run_loss1d2_rev4_body.sh` — 共有 pure 分類器
  `scripts/loss1d2_active_helpers.py` を pidof/services/procs に使用、chmod rc 必須、identity
  exact unique、WT drive path。
- 同一 build/fixture: skel `0c426abf…08db`、host `251df051…76dc`、stub `04539410…06b1`、
  parser `eb64128d…1481`、helpers `debe305f…dca4`。
- offline audits: `audit_loss1d2_rev4_runner.py`、`test_loss1d2_active_helpers.py`、
  rev3/rev2/r1 runner audits、contract/include audits、PC テスト群。

## 保留 (owner return まで)

device/ADB/gate/status/runner 実行、mock 呼び出し、scheduling、build、Phase B PASS、Phase D は
owner の明示 return まで行わない。
