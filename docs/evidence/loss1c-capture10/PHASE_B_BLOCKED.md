# loss-1c capture-10 Phase B 結果 (BLOCKED)

2027-01-02 JST。対象は branch `codex/hmx-loss1c-capture7-20270102` の capture-10 登録
`a1490489591d03ac317b13f3e9dc100197f8ceeb` (親 `65b50b17e0b839a6d1cfce92b597926a56d90e32`)。
独立 Phase B の静的レビューで **BLOCKED**。capture-10 の登録・runner・evidence は保存し置換しない。
device 実行・ADB・gate・build は行っていない。

phase_b=BLOCKED

## 指摘 (capture-11 で修正)

1. **`lock_read_field` が NUL 入りを受理する**: `IFS= read -r -d ''` は NUL で止まるが rc を無視して
   いるため、bytes `123\0bad` で rc=0・value=`123` を返し「complete field」に反する。
   NUL を含む内容は拒否し、通常 EOF (rc=1) のみ許容する必要がある。
2. **`gadb` が既存の loss marker を確認していない**: command 前に `LOCK_LOST_FILE` が存在しても
   pin が一致していれば実行してしまう。並行して loss が発生した後に pin が復元されると再開できる。
   dispatch のたびに (pins 一致後も含め) sticky loss marker を強制し、prior marker を決して
   消さず、stale private state を拒否する必要がある。
3. **EPOCHREALTIME / body timestamp / OK rc の検証**: 有効な非ゼロ `EPOCHREALTIME` を要求し、
   `body_end >= start`、`OK` 行の `rc` は厳密に `0` であることを要求する必要がある。

## 独立検証で確認した事項 (受理されていた点)

- pure Git Bash で抽出した `monitor_decision` は 3000000us を受理し 3000001us と 4000000us を
  拒否することを確認。
- monitor 閾値 (2s target、3s max、coverage、takeover、n>=2) は維持する。

## capture-11 で行うこと

- 同一 branch に fresh paths、unchanged APKs、未使用予算を引き継ぐ。
- `lock_read_field`: `read -d ''` の成功 (NUL) を拒否し、通常 EOF (rc=1) かつ非空の regular
  non-symlink file のみ、exact field、CR/multiline 拒否。
- `gadb`: pins 一致後も含め dispatch 前に sticky loss marker を強制、prior marker を決して
  消さない、stale private state を拒否。
- 有効な非ゼロ `EPOCHREALTIME`、`body_end >= start`、`OK` rc が厳密に `0`。
- pure isolated tests (NUL suffix/trailing、marker present + matching pins を pure predicate
  で検証、adb なし、reversed body timestamps、boundaries)、`bash -n`、static diff、branch と
  8 pins の確認。
