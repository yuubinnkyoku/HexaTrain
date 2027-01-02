# loss1d-2 rev3 (d75fd2d) 独立 Phase B BLOCKED (記録)

2027-01-02 JST。独立検証者 (Astra) による rev3 (`d75fd2d`) の Phase B は **BLOCKED**。
owner away のため NO phone / ADB / gate / status / device、runner 実行なし。rev3 の登録・evidence は
保存し置換しない。

phase_b=BLOCKED

## 指摘 (active-state fail-open)

- 独立性確認: origin parent `85e9bc9`、5 digests、bash -n、Git Bash CLI 3 report は確認済み。
- **services**: `ACTIVITY MANAGER SERVICES\nPermission Denial: dump failed` が rev3 の
  `grep -Eq 'ACTIVITY MANAGER SERVICES|No services|Services:'` を通過する (header があれば
  Permission Denial でも clear 扱い)。また `Services:` の substring 単独でも受理される。
- **pidof**: `PIDOF_RC=1` と `PIDOF_RC=0` が重複・矛盾していても `head -n 1` が最初の行を
  採用するため受理される。
- 修正方針: 共有 pure 分類器 `scripts/loss1d2_active_helpers.py` (runner と offline test が共有) で
  単一の exact PIDOF_RC frame のみ ABSENT とし、重複/矛盾/余分テキスト/timeout は UNKNOWN → stop。
  services は行頭アンカーの `ACTIVITY MANAGER SERVICES` header を要求し、Permission Denial /
  Error / Exception / Unknown / Unable to / Can't find service / timeout / truncation を拒否。
  ServiceRecord/packageName は ACTIVE → stop。status unknown は fail closed。chmod rc を必須。
