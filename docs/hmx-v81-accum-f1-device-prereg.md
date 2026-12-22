# ACCUM-F1 — retained-second-convert confirmation of accum-1's accumulator reset

Status: **Phase A registration; executable only after Phase B PASS is
recorded.** Date 2026-12-22. Branch `codex/hmx-accum-f1-20261222` from
the Phase F proposal commit `05bd37b`. **No device contact.**
Mode **50**, q=6, **schema `0x0C2A500F`, stamp `0x0C2A600C`**.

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

## 1. One change from accum-1

The accum-1 prereg
[hmx-v81-accum-1-device-prereg.md](hmx-v81-accum-1-device-prereg.md),
data, layouts, gates, thresholds, labels and 8 seeds × K16 shape are
inherited **unchanged**. Reuse the five frozen policy artifacts
byte-identically (same sha256): boundary `83e04a0d…`, allowed
`d1dc5b0b…`, oracle `43bf3169…`, cases `4c56c6a6…`, expected
`4583ac59…`. Do not regenerate policy data.

The **only runtime behavior change** is the second convert selector in
the per-prefix readout:

```text
before (accum-1): cvt.hf = acc(0x1000)  // bias set1, Rs[0]=0 CLEAR+SWAP
accum-f1:         cvt.hf = acc(0x1001)  // bias set1, Rs[0]=1 RETAIN
first convert:                         cvt.hf = acc(0x0001) unchanged
```

PRM Table 6 (audited in `docs/hmx-v81-r2-acc-reuse-feasibility.md`
§2.1/2.3) defines Rs[0]=0 as clear accumulator and swap primary, and
Rs[0]=1 as retain. `hmx_b3_r2.h:68-69` names 0x1000 "clear+swap". Thus
the old readout helper cleared after every prefix; accum-f1 keeps the
accumulator across prefixes. `mxclracc` remains once at each variant
chain start; counts/sync/FNV/guards are unchanged.

The contract pair word is updated accordingly:
`HMX_ACCUM_EXPECT_RS_PAIR = 0x10010001` (high16 0x1001 second convert,
low16 0x0001 first; was 0x10000001). **Metadata word 28 must be
0x10010001**; evidence contract and Phase E checklist use that value.
All other meta 896-word offsets/fields are unchanged from accum-1.

Implementation detail: `hmx_mode50_accum.h` overrides
`HMX_RS_RS_CVT2` to `HMX_ACCUM_RS_CVT2` (0x1001) before including the
shared realshape helper; `probe_dsp.c` no longer includes
`hmx_mode50_rs.h` earlier (which would freeze the old 0x1000). The
historical headers are not edited. Build (skel) and host hashes are new;
the stub is **unchanged** (same sha256 `04539410…`, same RPC interface);
policy files are not.

## 2. Gates and class (unchanged from accum-1)

Same first-match tree: G1 contract fail → `B3_R2_ACC_CONTRACT_FAILED`;
G2 B3 recon ±1 out-of-set → `B3_R2_ACC_CELL_OUT_OF_SET`; G3 violation
with the prereg-registered monotonic rule → `B3_R2_ACC_ERROR_GROWTH_DETECTED`;
other G3 violation → `B3_R2_ACC_OUT_OF_BAND`; all pass →
`B3_R2_ACC_ROUNDING_DOMINATED`. Pre-run label `B3_R2_ACC_UNPROVEN`.
History labels unchanged; `PROVEN` forbidden. G2/G3a/b/c definitions,
ULP, threshold and q6 domain are exactly accum-1 prereg §3. The
accum-1-only changes are:

- **contract**: metadata[28] =0x10010001 (not0x10000001); schema/stamp
  above; every other count/FNV/sync remains (plain sync48, B3 sync130,
  total1426, init2, mx1).
- **build/disasm audit**: in `hmx_rs_convert_and_read` the two cvt
  selectors must be 0x0001 then 0x1001; the old 0x1000 clear must not
  remain in that helper. Re-run count audit and preflight exactly.

**Root-cause confirmation criterion (independent of terminal class):**
for B3 prefix n≥2, compute `near_cum` = cells whose recon is within
±1 ULP of the cumulative baseline `round16(64·oracle_n)` and
`near_step` = cells within ±1 ULP of the single-step baseline
`round16(64·(oracle_n−oracle_{n−1}))`. Root cause is confirmed if
`near_cum` is the dominant mode for every seed×prefix n≥2 (e.g.
≥90% each; the exact descriptive counts will be recorded), replacing
accum-1's near-100% `near_step` pattern. Terminal class may still be
any of the five — e.g. boundary out-of-set is allowed — and is decided
only by the registered gates. If the old single-step pattern persists,
the clear-bit hypothesis is refuted and Phase F continues with cvt
side-effect probes.

## 3. Budget / Phase B

Budget **1 build /1 gate /1 session /1 identity /1 body /0 retry**;
§0 gate project `hexatrain-accum-f1`, `--min-mem 1`, no timeout. The
only runner is `scripts/run_accum_f1_body.sh`; the only command after
Phase B record:
```bash
bash scripts/run_accum_f1_body.sh > docs/evidence/accum-f1-body-0x0C2A600C/session.txt 2>&1
```
Use a currently live `NPU_ADB_SERIAL` endpoint. Phase B must verify
lineage (base `05bd37b`), the one-bit change in source and disasm,
RS_PAIR 0x10010001, unchanged frozen data, audits/preflight and the
new evidence strings.

CPU Baseline (same data): 12 CPU checks PASS; host selftest26 PASS;
counter audit23 PASS; disasm audit11 PASS. `verify.ps1 -Profile Fast`
PASS. No run output exists yet.
