# ts-3 rev4.2 Phase B 独立検証: BLOCKED (gate 取得前)

2027-01-02 JST。独立検証者 (Astra) による rev4.2 (`08a25dd`) の Phase B は、
gate を取得する前に **BLOCKED** となった。rev4.2 の予算 (gate/session/identity/body) は
未消費。この記録は rev4.2 の登録・runner・証跡を変更しない。

## 所見 (blocking)

- `scripts/run_ts3_rev4_2_body.sh` 行 84 の cleanup `adb -s "$EP" shell "ls -la $DEV_EVID"` は
  古い `OWNED` のみを確認し、lock 所有権確認の**前**にある。
- rev4.2 の所有権確認は `project` + 非空 `pid`/`ownerid` を見るだけで、**同一プロジェクトへの
  ロック置換** (同じ project 名で新しい pid/ownerid に置き換わる) を検出できない。
- そのため lock 喪失後に cleanup が端末へアクセスし得る。

## 対応

rev4.3 (runner-only、`scripts/run_ts3_rev4_3_body.sh`) を新規登録し、次のとおり修正する:
`$PPID` (実際の親 gate PID) + 固定 ownerid + project のローカルファイルピン、全内側 adb
呼び出し (monitor・cleanup を含む) を単一の検査付きラッパー `gadb` に集約 (コマンド直前に
lock フィールド再読込、不一致で adb 不実行)、lock 喪失でセッション無効、`gate status` 完全排除、
サニタイズ済みローカル所有権真偽値の記録。rev4.2 の登録・証跡・runner は保存し置換しない。
詳細は [rev4.3 README](../ts3-body-0x0C2A6016-r43/README.md)。
