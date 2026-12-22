# ACCUM-FREQ1 — read-frequency control for the six accum-f1 boundary outliers

Status: **Phase A registration; executable only after Phase B PASS is
recorded.** Date 2026-12-23 (JST). Branch
`codex/hmx-accum-freq1-20261222` from the proposal commit `17ce7fa`.
**No device contact.** Mode **50**, q=6, **schema `0x0C2A5010`,
stamp `0x0C2A600D`**.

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

## 1. Scope — only the readout frequency changes

accum-f1 fixed the second convert clear bit (0x1000→0x1001, Rs[0]=1
retain) and reversed accum-1 near_step99.94% into near_cum99.995%.
G3a/G3b/G3c all pass. Six B3 cells remain out-of-set (obs−baseline
−5,+6,+2,+2,+2,+2 ULP; 3 boundary-mask), with relative deviation
0.3–0.5%, much larger than ~2^-20 relative rounding. It is not known
whether repeated per-prefix readout still perturbs ACC (cvt side
effect) or the six are intrinsic to the n-step accumulation.

**unchanged**: same S0-shaped 32×32/1024 cells; same 8 seeds; K16;
same per-step operand PRNG; same accum-1/f1 oracle, baseline, allowed,
boundary (5 policy files byte-identical; do not regenerate); same
retained CVT2 0x1001, RS_PAIR0x10010001, same G1/G2/G3a/b/c/G4 gates,
same five terminal labels and pre-run `B3_R2_ACC_UNPROVEN`.

**changed**: for each seed, variant, and prefix n=1..16:
1. `mxclracc` once;
2. run the first n steps of that chain with **no intermediate
   convert/store/readback** (no `cvt.hf=acc` until the end);
3. at exactly step n, do the normal retained two-convert readout and
   store pos/neg/recon for (seed,variant,prefix n,cell).

Thus accum-f1 prefix n = n steps + (n−1) readouts on one chain;
accum-freq1 prefix n = n steps + 0 readouts on a fresh chain and one
readout at n. Fresh ACC start is identical. All work is one body; no
conditional data-dependent branch.

## 2. Counts/metadata and discriminator

Same 896-word metadata layout, 786,432 raw result ints and 262,144
logical slots. Only counts change for fresh chains (per seed
variant; sum1..16=136 steps; readouts16):

| variant | mma | cvt | store | sync | mx | recon | prologue | mid | mma_plain/b3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| plain | 136 | 32 | 32 | 168 | 16 | 16/256 | 0/0 | 0/0 | 136/0 |
| B3 | 408 | 32 | 32 | 850 | 16 | 16/256 | 680/10880 | 408/6528 | 0/408 |

Per seed sync=1018; init sync2; **TOTAL_SYNC=8146**. Compare accum-f1
(mma16/48, sync48/130, mx1, total1426). Metadata word28 stays
0x10010001; FNV512 and all other fields identical. Counter audit must
independently re-enumerate 136 steps, mx16 (fresh clear each n),
readout16, sync168/850, total8146.

**Discriminator — compare all result values, not just recon**:
accum-freq1 vs accum-f1, all 786,432 ints = (pos,neg,recon) ×
2 variants × 8 seeds × 16 prefixes × 1024 cells. Per-cell B3 and both
variants are recorded. The same operations (operands, retained
convert, layout) must be identical except the schedule, so any
difference is attributable to repeated readout frequency.

- **diff=0 (all 786,432 ints equal)** → repeated readout does not alter
  ACC; six outliers are intrinsic to accumulation/conversion, not a
  repeated-readout side effect. This does **not** assert a 37-bit
  model (that model is not compatible with the 0.3–0.5% deviation).
  Any boundary-policy or mechanism follow-up is a separate
  registration.
- **any diff (six disappear or change)** → readout path affects ACC;
  report the diff set and proceed to sequence isolation; no relabeling
  of accum-f1.
- Gates and terminal labels are the same first-match tree; if H_readout
  eliminates all out-of-set and G3 passes, terminal candidate is
  `B3_R2_ACC_ROUNDING_DOMINATED`; under H_intrinsic the same six would
  yield `B3_R2_ACC_CELL_OUT_OF_SET`. These are predictions only; the
  registered gates decide.

## 3. Validation and budget

CPU: `hmx_accum_cpu_test.py` 12 PASS (baseline unchanged); host
selftest26 PASS; counter audit27 PASS (fresh-chain equation:
Σ1..16=136, readout16, sync168/850, total8146); disasm audit11 PASS
(main syncht11, mxclracc2, no intermediate convert; second convert
0x1001; RS_PAIR0x10010001). Actual disasm has 5 occurrences of
0x5a5a5a5a (compiler branch structuring; site count unchanged meaning).
preflight exact6 50, bad47/48/49 exit90. `verify.ps1 -Profile Fast`
PASS.

Budget **1 build /1 gate /1 session /1 identity /1 body /0 retry**;
gate project `hexatrain-accum-freq1`, `--min-mem 1`, no timeout.
Only runner `scripts/run_accum_freq1_body.sh`; after Phase B PASS record:
```bash
bash scripts/run_accum_freq1_body.sh > docs/evidence/accum-freq1-body-0x0C2A600D/session.txt 2>&1
```
Use a currently live `NPU_ADB_SERIAL`. Phase B verifies base `17ce7fa`,
the schedule code, count re-enumeration, unchanged policy digest,
disasm, preflight and metadata.
