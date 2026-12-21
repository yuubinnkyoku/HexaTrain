# B3+R2 realshape stage 1 rev 2 — Mode 50 pre-registration (guard protocol fix)

Status: **Phase A registration; executable only after Phase B PASS is
recorded in the repository.** Date: 2026-12-21. **No device has been touched
for this registration.** Branch `codex/hmx-realshape-2-20261221` from
`fcb578e`; Mode 50, q=6, **schema `0x0C2A500C`, stamp `0x0C2A6009`**.

This is a new registration for the same scientific question as realshape-1
(stage ① of the owner goal「B3+R2 の学習への組み込み」). Realshape-1 ended
`B3_R2_REALSHAPE_HOST_CONTRACT_FAILED` at `first_bad=guard`; Phase E
(`fcb578e`) proved the cause: the Mode50 handler filled the new
`hmx_rs_l2_arena` guards with HVX `vmem` only and omitted the registered
Mode49 scalar refill protocol (`hmx_c2_scalar_refill_guard`). This status
is historical and is not changed.

## §0 NPU排他ゲート（全プロジェクト共通・省略不可）

> **§0 NPU排他ゲート（全プロジェクト共通・省略不可）**
> 端末NX741Jへの操作（adb全般・測定・hash確認・push・プロセス確認を含む）は、例外なくゲート経由で行う。
> 1. 測定1回（モデルロードから rpcmem 解放・プロセス掃除まで）を1つのスクリプトにまとめ、`bash /d/npu-gate/gate.sh with --project <プロジェクト名> [--min-mem <GB>] -- <コマンド>` の1回で包むこと。細切れのadbコマンドをロック外で実行しない。
> 2. **【待機ポリシー】ロックが取れない場合は作業を終了せず、待ち続けること。「待機して後で実行します」と報告して回答を終える行為は禁止**（回答を終えた時点で作業は止まったものとみなす）。待機は `gate with` を `--timeout` なしで実行してその場でブロックすることで行い、取得でき次第、実行・判定・報告まで同じタスク内で完結させること。exit 75 (GATE_TIMEOUT) で打ち切ってBLOCKED報告するのは、指示書に `--timeout` 指示があった場合のみ。
> 3. `--min-mem <GB>`: プロジェクト規定の MemAvailable 要件を指定。ゲートはロック保持したままメモリ回復を待つ。
> 4. 測定報告には必ず `gate status` の出力を添付すること。
> 5. exit 74 (GATE_LOST) が出たらそのrunの結果は無効。破棄して報告すること。
> 6. ゲートを介さない端末使用を疑う要素（トークンの孤児・statusの不整合・見知らぬプロセス）を見つけたら、端末に触らずVibeへ報告すること。
> 7. ハーネスの制限時間や他作業の都合で、`gate with` のブロック待機が現実的でない run は、`D:\npu-gate\jobs\` へのジョブ投入に切り替えてよい（runnerがロック待ち・実行・記録を担う）。**ジョブ投入が完了した時点が、初めて回答を終えてよい時点**である。

## 1. Minimal handler change (only change besides constants/audit/docs)

In `hmx_mode50_rs.h`, replace the two raw L2 guard fills with the mode49
registered guard protocol, at the same position (after bias initialization,
before the S1 plain loop):

```text
hmx_c2_fill_vectors(l2_guard_lo,1,0x5A5A)
hmx_c2_fill_vectors(l2_guard_hi,1,0x5A5A)
qurt_mem_syncht()                         // c1.sync += 1
read volatile u16: guard_lo, guard_hi, l2_guard_lo, l2_guard_hi
metadata[GUARD_ECHO_VTCM] = pack_pair16(vtcm_lo, vtcm_hi) // self read
metadata[GUARD_ECHO_L2]   = pack_pair16(l2_lo, l2_hi)     // self read
hmx_c2_scalar_refill_guard(l2_guard_lo)  // 32 x memw 0x5A5A5A5A
hmx_c2_scalar_refill_guard(l2_guard_hi)
qurt_mem_syncht()                         // c1.sync += 1
```

- The old `tmp_ft` copy of both guard-echo words is deleted; both are now
  Mode50's own scalar reads. Echo remains a **diagnostic, non-gate**
  (`0x5A5A5A5A` landed / `0` not landed / other = new vsplat observation).
  The contract gate remains the final guard bits.
- VTCM guards are not filled again (S0 Mode49 did fill+refill); Mode50
  reads them in the echo and still checks them at the end.
- No other handler change: shapes, tiles, k-steps, operand streaming, result
  and metadata layout (112 words) are identical to realshape-1.

### Sync count re-enumeration

The two new straight-line syncth additions belong to **c1 (S1)**:
S0 stays14 (tmp_ft), S2/S3 stay11. S1 **76→78**
(4 plain×5 +4 B3×14 + guard2), total **112→114**. Contract expected
`HMX_RS_EXPECT_SYNC={14,78,11,11}` and `HMX_RS_EXPECT_TOTAL_SYNC=114`.
`audit_hmx_rs_counters.py` includes the straight-line guard-sync rule
(`hmx_rs_sync(&c1)` exactly2 in the main body) and checks S1=78/total114.

## 2. Unchanged science and records

All frozen bytes stay identical: `hmx_rs_cases.h`, `hmx_rs_expected.h`,
`oracle-double.serialized`, boundary/allowed CSV+serialized and
`policy-digests.csv` are not regenerated. Policy/oracle digests are the
realshape-1 values (boundary `0c38e90c…`, allowed `8016f328…`, oracle
`ddac24df…`); S0 slices remain equal to rev2. The 14,336 policy slots,
all 43,008 result slots, boundary counts, CPU ratios and per-sub numeric
threshold **ratio ≥1.80 / worsened0** are unchanged. S0–S3 definitions
(S1 xorshift64 seed `0xE3C0117E5EEDF00D` 64×64; S2/S3 frozen-truth
transposes) are unchanged.

The complete classification tree is inherited unchanged:
contract fail → corresponding `B3_R2_REALSHAPE_*` class
(operand_log/restore_checksum/stream_counts/operand_fnv →
`OPERAND_SUPPLY_BLOCKED`; sync_count → `SYNC_UNPROVEN`; otherwise
`HOST_CONTRACT_FAILED`); per-sub both-nonzero → LAYOUT;
boundary-out-of-set → BOUNDARY; nonboundary strict bad → FTZ or NUMERICAL;
ratio<1.80 or worsened !=0 → NUMERICAL; else **`B3_R2_REALSHAPE_SUPPORTED`**.
Per-sub attribution is printed; global highest-severity label is used.

The CRLF/LF rule is unchanged: `policy-digests.csv` header hashes are
Windows CRLF bytes (`53171c1e…`, `5abba352…`), Git blob LF digests are
`0f7192fa9463bbfe3b2daa8a6198c3e31f8c0b1cd5d42d5eb445086258341bff` and
`844047b4ad7e30f4b0ee555a1d338a7b9cbde7a6b754c2accd07903382dc16a3`.

## 3. Validation and Phase B

Phase A validation: independent S0-S3 policy audit **25 PASS** (same
expected values); host contract/classifier selftest **30 PASS** (includes
78/114); loop-aware counter audit **37 PASS** with S1=78/114 and the new
straight-line rule; both existing counter negatives still FAIL; disasm
audit **17 PASS** (new: main syncht=2, memuh echo reads=4 added to existing
2, four #0x20 loops of which two contain `0x5A5A5A5A`, combined templates
4/8/6/6/3/26); **new negative** (scalar refill calls removed, object
`realshape-body-r2-negrefill.so`) fails disasm audit with
`four_loop20_blocks_two_bias_two_refill` and
`two_scalar_refill_loops_32x_memw_5a5a5a5a` (`audit-negative-refill.txt`).
Existing three negatives (rev1-style extra++ / loop off-by-one / bias
setbit removal) are re-run and FAIL. Preflight exact one `6 50`, bad copies
6 49/48/47 exit90 before gate. `rs_cpu=PASS`; Fast verify PASS.

**Phase B** must verify lineage from `fcb578e`, frozen bytes (policy
unchanged), minimal handler diff and exact sync table (78/114), guard
protocol disasm, refill negative control, old negatives, hashes, docs.
The only permitted command after Phase B record is:

```bash
bash scripts/run_realshape_body.sh > docs/evidence/realshape-body-0x0C2A6009/session.txt 2>&1
```

§0 gate project `hexatrain-realshape-2`, `--min-mem 1`, no timeout.
Budget: **1 build / 1 gate / 1 session / 1 identity / 1 body / 0 retry**.
Pre-run label: **`B3_R2_REALSHAPE_SYNC_UNPROVEN`**. Historical labels
(including realshape-1 `B3_R2_REALSHAPE_HOST_CONTRACT_FAILED`) unchanged;
`PROVEN` forbidden. Phase E uses the §78 transcription-free method.
