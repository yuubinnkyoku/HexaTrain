# loss1d-2 rev6 (mode 56, runner-only fix) — Phase A 登録

2027-01-02 JST。branch `codex/hmx-loss1d-2-20270102` (親 `ca03e16`)。rev6 は **runner-only fix**
であり r1–rev5 の retry ではない。r1 (BUILD_STOP)、rev2–rev5 (PHASE_B_BLOCKED) の
prereg/runner/evidence は保存し置換しない。

- binding prereg: [hmx-v81-loss1d-2-device-prereg-rev6.md](../../hmx-v81-loss1d-2-device-prereg-rev6.md)
- rev5 BLOCKED 記録: [../loss1d2-rev5-body-0x0C2A6018/PHASE_B_BLOCKED.md](../loss1d2-rev5-body-0x0C2A6018/PHASE_B_BLOCKED.md)
- runner: `scripts/run_loss1d2_rev6_body.sh` — versioned 共有 pure strict identity 分類器
  `scripts/loss1d2_identity_helpers_v2.py` (実際の host identity 出力の明示 allowlist、重複/未知/
  欠落/負値/矛盾拒否、CRLF 正規化)。
- 同一 build/fixture: skel `0c426abf…08db`、host `251df051…76dc`、stub `04539410…06b1`、
  parser `eb64128d…1481`、active helpers `debe305f…dca4`、identity helpers v2 `6603d893…dd06`。
- offline audits: `audit_loss1d2_rev6_runner.py`、`test_loss1d2_identity_helpers_v2.py`、
  rev5–rev2/r1 runner audits、contract/include audits、PC テスト群。

## 保留 (owner return まで)

device/ADB/gate/status/runner 実行、mock 呼び出し、scheduling、build、Phase B PASS、Phase D は
owner の明示 return まで行わない。
