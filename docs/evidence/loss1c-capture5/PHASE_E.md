# loss-1c capture-5 Phase E 結果 (BLOCKED stop 7 NEW_COUNT_0、数値なし)

2027-01-02 JST。対象は branch `codex/hmx-loss1c-20270102`、remote
`c8b242c0beb0141d26b6dd16d6ebec0ac3036b45` (親 `9596a56868a361cc5d25dc3ad608b623e176c4c3`
→ `87bbac1d09fa1c98118f326b8a3d8a51046f771e`)。独立検証者 (Astra) による Phase E の結果は
**BLOCKED** (stop 7 `NEW_COUNT_0`、数値解釈なし)。capture-5 の登録・runner・evidence は
保存し置換しない。

phase_e=BLOCKED

## 独立検証で確認した事項

- remote `c8b242c`、parent `9596a56` → `87bbac1` の lineage を確認。
- gate audit エントリ 2 件、ownership OK、installed digests 一致。
- monitor 4 samples (gaps 3/3/2 秒)、20:58:12–16Z を被覆、focus takeover 0。
- 1 test が失敗: `OUTPUT_PATH_REJECTED` (QNN init より前)。
- missing root → 空の successful list、export なし。

## capture-6 で調査する事項

- native initialize 失敗の offline 調査: `/data/user/0` の platform alias の可能性
  (未確定)。
- canonical app-private `dataDir` を trusted anchor とし、承認済み package root のみで
  exact `no_backup/loss1c` child path を強制する。anchor 配下の symlink (no_backup/root/
  destination) と traversal を拒否し、任意 caller path や bypass を許さない。
  canonical fixed root を commit まで一貫して使う。元の root が context 配下であることを
  mkdir 前に検証する。
- sanitized per-check reason codes (path leakage なし) を追加 (JNI、test alias、symlink、
  traversal、stale dest、valid UUID、host behavior)。
- 数値コードと runner の安全性を保持。fresh capture-6 paths と hash、空 capture 分類の前に
  instrumentation 失敗を判定する。

## 予算 (carry over)

capture-1〜5 は gate 前または instrument 失敗で capture なし。capture-6 は新規予算
(1 build / 1 gate / 1 session / 1 body、retry 0)。
