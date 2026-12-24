# ACCUM-CVT1 — same-ACC scale64/scale32 conversion probe

Status: **Phase A registration; executable only after Phase B PASS.**
Date 2026-12-23 JST. Branch `codex/hmx-accum-cvt1-20261223` from
proposal commit `21cc4c7` (base correction adopted). **No device
contact.** Mode **50**, q=6, **schema `0x0C2A5011` / stamp
`0x0C2A600E`**.

> **Erratum (2026-12-24, Phase E) — §2 schedule sentence below.**
> The paragraphs saying "keep accum-f1's read schedule: one chain per
> seed/variant, mxclracc once, (not freq1's fresh chains)" are
> incorrect. The implemented and run schedule is **accum-freq1's
> fresh-chain schedule**: each seed/variant has n=1..16 fresh chains,
> mx=16, mma136/408; the §5 counts, contract EXPECT and actual device
> counters all match that schedule. This prose error has zero
> scientific effect (freq1 already proved schedule diff0; the scale64
> arm reproduced accum-f1 768/768 `accum_sha`). See Phase E
> POSTVALIDATION. Original wording is retained for audit history.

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

## 1. Question and inherited base

accum-freq1 proved diff=0 over all 786,432 result ints versus accum-f1;
readout frequency does not alter the ACC. The six B3 outliers (same
`B3_R2_ACC_CELL_OUT_OF_SET` cells; G3 all pass) are intrinsic to
accumulation/conversion. The deviations (−5,+6,+2,+2,+2,+2 ULP,
relative 0.3–0.5%) are not explained by a 37-bit rounding model. This
trial asks whether the error is **scale-dependent conversion** or
**scale-invariant**.

The inherited fixture is accum-f1/freq1 exactly: same 8 seeds, K16,
same per-step operands, oracle, 5 policy files (same sha256), same
allowed/boundary band, same first-match gates/thresholds/labels.
Policy data are copied byte-identically, not regenerated. Only
conversion scale and readout are extended.

## 2. What changes

Keep accum-f1's read schedule: one chain per seed/variant, `mxclracc`
once at chain start, one readout at each prefix n=1..16 (not freq1's
fresh chains). At each readout, read the same retained ACC twice:

- scale64: bias sets 0/1, shape0/shape4, selectors **0x0001/0x1001**
  (the unchanged accum-f1 primary arm);
- scale32: bias sets 2/3, shape0/shape4, selectors **0x2001/0x3001**,
  same Rs[0]=1 retain.

All four bias sets are loaded once at startup (`bias_loads=4`). Sets
0/1 use the existing BIAS0/BIAS1 buffers. Sets 2/3 use the existing
POS/NEG output buffers as 256-byte staging payloads at init
(`init_bias20(out_pos, scale32=0x5000, shape0)`,
`init_bias20(out_neg, scale32, shape4)`, then
`bias=mxmem2(addr|2)` / `|3`). These payloads are consumed by the bias
register loads before any result writes; POS/NEG are then overwritten
by the first readout. `bias` register persists; no per-prefix bias
reload (analogous to existing bias0/1 loading). Bias set index is the
PRM §2.4 2-bit field, already used for the rev3 set-bit fix. Metadata:
bias_loads27=4, bias_sets29=0x03020100 (packed set ids 0,1,2,3),
rs_pair28=0x10010001, new rs_pair32 word41=0x30012001, bias2 addr42=
4096 (POS), bias3 addr43=6144 (NEG). bias0/1 addr words30/31 remain
10240/10496.

Result array length doubles to **1,572,864 ints**:
`results[0..786431]` is exactly the accum-f1 layout (scale64);
`results[786432..1572863]` repeats the same seed→variant→prefix→half
ordering for scale32. Each block retains pos[1024],neg[1024],recon[1024].
No output block is interleaved. Metadata stays 896 words.

## 3. Expected scale32 data (pre-registered without regeneration)

`baseline32 = (baseline64 − 0x0400) & 0xFFFF` (exponent −1, same
mantissa): 262,144/262,144 equal `RN16(32·oracle)`, all normal (min
|32a| is 117× the smallest fp16 normal; no subnormal/zero), and
`d32 == d64` for every slot. Therefore the existing boundary-mask file
is reused and allowed32 is `baseline32±1` in the same unsigned-bit
interval convention. The CPU test asserts these facts. No new policy
file is written.

## 4. Gates and discriminator

The **primary terminal** is computed on the scale64 arm by the same
first-match tree as accum-f1 (`B3_R2_ACC_CONTRACT_FAILED` →
`B3_R2_ACC_CELL_OUT_OF_SET` → G3 growth/out-of-band →
`B3_R2_ACC_ROUNDING_DOMINATED`; pre-run `B3_R2_ACC_UNPROVEN`).
Scale32 observation uses the same ±1-band and mean/meanabs/g3
diagnostics but is **diagnostic-only**; `accum_cvt32_label` is reported
separately. No new gate threshold is introduced.

1. **Free reproduction check:** scale64 arm first half must equal
   accum-f1's body-slots exactly (all 786,432 ints; f1's raw-slot dump
   is already Phase E verified). A difference is a contract/adapter
   failure, not a scientific result.
2. Compare the B3 out-of-set cell set and ULP deviations at scale32
   against the known scale64 six. Because `d32==d64`, a scale-invariant
   mechanism predicts **the same six, same signed ULP differences**
   (−5,+6,+2,+2,+2,+2) at scale32, and `accum_cvt32_label` reflects
   the same diagnostic prediction if G3 also stays in-band.
3. If the six disappear or a different pattern appears at scale32,
   the effect is scale-dependent (conversion bias/scaling/rounding
   path); report it and design the next conversion-isolation step.
4. **Limit (pre-registered):** scale invariance does **not** uniquely
   mean "wrong ACC value": a conversion error proportional to scale
   would give the same six. It only separates scale-dependent
   conversion rounding from scale-invariant error sources. If the
   same six persist, the next step must separate "ACC value differs"
   from "conversion has a scale-proportional error" using a third
   scale or a direct ACC probe.

## 5. Counts and validation

Per seed/variant (same as accum-f1 steps but two conversions per
readout): mma136(plain)/408(B3), cvt64, store64, sync200(plain)/882(B3),
mx16, recon loops32, recon vectors512, prologue 0/680,
0/10880 vectors, mid 0/408, 0/6528 vectors, mma_plain136/B3 408.
Total sync **8658** (8×1082+2), init2. `HMX_ACCUM_RESULT_INTS=1572864`,
`HMX_ACCUM_RESULT_INTS64=786432`.

CPU: `hmx_accum_cpu_test.py` **14 PASS** (adds scale32 all-normal and
32-oracle baseline assertions); host selftest **28 PASS** (adds
baseline32 gate check); counter audit **34 PASS**; disasm audit
**16 PASS**. Actual disasm: main syncht11, mxclracc2, 4 bias loads;
dual helper has first pair0x0001→0x1001; separate scale32 helper has
0x2001→0x3001 with two cvt each. `verify.ps1 -Profile Fast` PASS.
preflight exact6 50, bad47/48/49 exit90.

Budget **1 build /1 gate /1 session /1 identity /1 body /0 retry**;
gate project `hexatrain-accum-cvt1`, `--min-mem 1`, no timeout.
Only runner `scripts/run_accum_cvt1_body.sh`; after Phase B PASS:
```bash
bash scripts/run_accum_cvt1_body.sh > docs/evidence/accum-cvt1-body-0x0C2A600E/session.txt 2>&1
```
Use a live `NPU_ADB_SERIAL`. Phase B must verify base `21cc4c7`, the
dual-scale code and result ordering, new count/meta fields, unchanged
policy, disasm, preflight.
