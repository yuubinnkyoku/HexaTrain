# loss1d-1 (81feb3c) 独立 Phase B BLOCKED (記録)

2027-01-02 JST。独立検証者 (Astra) による `81feb3c` の Phase B は **BLOCKED**。
owner away のため NO phone / ADB / gate / status / device、runner 実行・mocks・scheduling なし。
loss1d-1 の登録・evidence は保存し置換しない。

phase_b=BLOCKED

## 指摘 (loss1d-2 offline draft で対応)

1. **runner の stale 参照**: `CHECK_FILE` が `run_ts3_rev4_3_body.sh` (実際の gate child を含む) を
   指しており、diff guard・evidence の `ts3_` ラベル・hashes/paths が stale。
   → 全 stale 参照を置換し、capture-11 の sticky lock + microsecond monitor、branch、active-run
   安全条件を使う。
2. **host の `load_ref` が一度も呼ばれない**: loss1d の slots/meta 出力がない。生成された pinned
   FP64 reference を ignored header で host に埋め込み、検証し、全 raw slots/meta と正確な verdict
   を出力する必要がある。
3. **DSP の全 chain が `NULL` coverage を渡し、実際の出力 store が coverage を増やさない**:
   実際の 32×32 tile store (hi/lo) を数える (square 8、wide 16、合計 128) 必要。zero counter、
   per-plane pristine と padding の強制。
4. **`ns[1]` が `transpose_right=0` で wide X の OOB**: 全 tile indexing を実際の C handler の
   host emulation (bounds check 付き) で検証、非対称テスト。
5. 係数の初期化、VTCM guards、counter mappings、metadata を EXPECT 定数ではなく観測された操作
   から検証する。
6. 実際の host report + raw output を正しい refs と negative mutants で exercise する。
7. runner の negative を static のみで audit (mock runner なし)。
