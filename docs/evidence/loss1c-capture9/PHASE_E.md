# loss-1c capture-9 Phase E 結果 (BLOCKED stop 6、確定)

2027-01-02 JST。対象は branch `codex/hmx-loss1c-capture7-20270102`、origin
`65b50b17e0b839a6d1cfce92b597926a56d90e32` (親 `3b5c18ddf6a0b671039efe84f0ccbcd18c8236bc`
→ `a3455bf2a9f0da3aad798f5e2d7f668fc5528ef3`)。独立検証者 (Astra) による Phase E の結果は
**BLOCKED (stop 6)** で確定。capture-9 の登録・runner・evidence は保存し置換しない。retry なし、
salvage なし、数値解釈なし。

phase_e=BLOCKED_STOP_6

## 独立検証で確認した事項

- origin `65b50b1` → parent `3b5c18d` → `a3455bf`。
- gate audit エントリ 2 件、lock OK、installed hashes 一致。
- instrumentation 1 回 OK (22:14:50–22:15:00 UTC)。
- monitor samples は 47/51/53/56/59/01 秒 (gaps 4, 2, 3, 3, 2 秒)。最初の gap が 3 秒超 (4 秒) の
  ため coverage 条件で停止。
- takeover なし。export なし。

## capture-10 で対応する事項 (Phase A のみ)

- 同一 branch `codex/hmx-loss1c-capture7-20270102` に fresh paths、fresh budget (1 gate / 1 session /
  1 body、retry 0)、unchanged APKs と validator v2。
- monitor scheduling 変更: 2 秒 target を維持し、first と final を含む全 sample を残す。3 秒 max、
  coverage と no takeover は不変。
- hot-path の Git Bash spawn overhead を除去:
  - every adb の直前に lock を Bash builtins で読む (file 全体を読み、missing/empty/unexpected
    multiline で失敗、3 pin 完全一致、sticky loss)。
  - parsed fields と first baseline は `IFS read` を使い `head`/`cut` を避ける。
  - `EPOCHREALTIME` の microsecond 整数演算と builtin `printf` で timestamps と sleep 時間を
    生成 (UTC、外部 `date`/`awk` scheduling なし)。pinned parser は維持。
- subsecond sample starts を記録し、全 interval に `<= 3000000us` を追加で強制、時間 regression
  なし、startup sample の破棄なし。
- 新しい adb 呼び出しや bypass を追加しない。
- pure host timing decision tests (観測した capture-9 gaps の拒否、exact limit、1us over、bad lock
  files、start/end coverage)、`bash -n`、branch pin、hashes、static diff。
- runner/preflight 実行、adb/gate を呼ぶ mock、device/status、build/suite、PASS は行わない。
- 既存の untracked claim を保持する。
