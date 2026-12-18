# D8 body run (mode 46, critical interval present) — binding pre-registration

Status: **binding; not authorised.** Drafted 2026-12-19 (Phase A) and committed
before any device contact. **No device has been touched for this registration.**
It becomes executable only after both of the following:

1. the independent pre-validation of §8 reports **PASS** (§8), and
2. the owner explicitly authorises the one-session budget (§9).

This is the **D8 本体 run**: the registered revision-3 experiment (conditions
A–D, the 18-entry issued-operation order with `mxclracc` and the critical
interval), built **without** `HMX_D8_DIAG`. It is not a diagnostic build.

It restates registered revision 3 targets; where a number is quoted it is quoted
from the registration or from the CPU model, never from an observation. It
changes no registered value.

Regression context: the cause document
[hmx-v81-d8-pack-misalignment-cause.md](hmx-v81-d8-pack-misalignment-cause.md)
and the diag5 confirmation
[evidence/diag5-0x0D1A6006/READINGS.md](evidence/diag5-0x0D1A6006/READINGS.md).
diag5 was a diagnostic build and did not execute the critical interval.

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

This project name is `hexatrain-d8-body`.

## 1. What this run tests — and what it does not

**Tests (the one D8 question, rev3 §0).** Candidate B keeps its four operand
tiles resident in VTCM and writes output into two of them after the last MMA:
**D8a** = Wlo at `+6144` (last read by MMA #2), **D8b** = Ahi at `+0` (last read
by MMA #1/#2). Did the MMA finish reading the operand tile before the output
phase overwrote it? The numeric consequence is the only observable.

The session runs the four registered conditions in the fixed order
**A(q=6) → B(q=7) → C(q=8) → D(q=9)**, each exactly once:

| condition | q | fill mask | what it is |
| --- | ---: | ---: | --- |
| A | 6 | 1 | numeric control (no operand fill; out fill only) |
| B | 7 | 7 | Candidate B's reuse: fill Wlo and Ahi after MMA #3 |
| C | 8 | 3 | isolates D8a (fill Wlo only) |
| D | 9 | 5 | isolates D8b (fill Ahi only) |

It also observes, for the first time in the **registered (non-diagnostic)**
build, that the operand-FNV gate passes in all four conditions after the
`aligned(128)` fix.

**Does not test.** It is one build, one instruction distance, one run.

- It cannot retire `B3_R2_SYNC_UNPROVEN`. A safe result is
  `D8_NO_VIOLATION_OBSERVED`, never `PROVEN`; a suspect result is not a proof of
  a mechanism. Neither outcome changes that label.
- It cannot change `C2 NOT_RUN`: C2 is a different experiment; no C2 path runs.
- It does not measure timing, performance, a distance sweep, full-tile accuracy,
  the later writes (Convert #2 / reconstruction), the internal MX pipeline, or
  training integration.

**Labels at drafting time and after this run.**

| label | at drafting | can this run change it? |
| --- | --- | --- |
| `B3_R2_SYNC_UNPROVEN` | **UNPROVEN** | **No.** One build × one distance × one run. A safe observation does not retire it; a suspect class does not retire it either. |
| `C2 NOT_RUN` | **NOT_RUN** | **No.** C2 is not executed here. |
| `D8_CONTRACT_FAILED` | **D8_CONTRACT_FAILED** | **Only on a PASS verdict** (§5): it is retired and the D8 state becomes the terminal class(es) of §4.3 (e.g. `D8_NO_VIOLATION_OBSERVED` or `D8_VIOLATION_*_SUSPECT`), which are never `PROVEN`. On FALSIFIED the registered terminal class of the failure is recorded and the state stays non-numeric. On INVALID it is unchanged. |

As of this draft the critical interval has **still never been executed**.

## 2. The object of record (build and audit)

Built 2026-12-19 from the worktree at `3b5e7a6` (the DSP source files and the
contract header are unchanged since the diag5 source commit `d42667d`; the
diff in between is docs, CPU-only tests and scripts), with
`scripts/build_hmx_d8_skel.ps1 -Stamp 0x0D1A6007 -Out d8-body.so`
(**no** `-Diag`). The script now supports the registered build (single link; the
diagnostic anchor / image-window code is compiled out without `HMX_D8_DIAG`).

| field | value |
| --- | --- |
| stamp (HMX_PROBE_BUILD_ID) | `0x0D1A6007` — new, never used before |
| skel file | `docs/evidence/d8-body-0x0D1A6007/skel.bin` (built as `build/d8skel/d8-body.so`) |
| skel size | 34712 B |
| skel sha256 | `1820472bc62833e45515b6ffe0ed75fca1197c560f62b0a386657dcadb696fd2` |
| host exe | `build/d8host-body/hexatrain_hmx_acc_residual_test` |
| host exe size / sha256 | 43528 B / `95fc9a967a95481f16e4ddc283c96bd448d863004c32f7203e58172ea6705869` |
| stub | `build/d8host/libhexatrain_hmx_acc_residual.so`, 8128 B, sha256 `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1` |
| toolchain | Hexagon SDK 6.6.0.0, HEXAGON_Tools 19.0.07 (`hexagon-clang`), the SDK's `qaic`; NDK r27c `aarch64-linux-android21-clang` for the host exe |
| host build id | `-DHMX_PROBE_BUILD_ID=0x0D1A6007` (the host embeds the expected id; diag5 had to rebuild its host for that reason) |

The build is **not reproducible** between invocations (worklog §45.5; two
consecutive builds of the same source differ in SHA at the same size). The file
above is therefore the object of record: it is the one that is deployed, digest-
checked on the device, and committed. A rebuild is not a substitute for it.

### 2.1 Disassembly audit on this exact object (4/4 PASS)

`scripts/audit_hmx_d8_disasm.ps1` was run on this object's
`run_mode46_d8_one_trial` disassembly, with `-BaseRegister r0`,
`-ObjectPath build\d8skel\d8-body.so`, `-PackSymbol build_d8_operands`, once
for each condition. Outputs: `docs/evidence/d8-body-0x0D1A6007/audit-{A,B,C,D}.txt`.

```
d8_disasm_audit_counts mxclracc=1 mma=3 bias=2 convert=1 store=1 vector_stores=4
d8_disasm_audit_pack_source ahi vma=0xA400 size=0x800 misalign=0
d8_disasm_audit_pack_source alo vma=0xAC00 size=0x800 misalign=0
d8_disasm_audit_pack_source whi vma=0xB400 size=0x800 misalign=0
d8_disasm_audit_pack_source wlo vma=0xBC00 size=0x800 misalign=0
d8_disasm_audit_pack_source_align=PASS
d8_disasm_audit_window=SKIPPED no_diag_anchor_in_registered_build
d8_disasm_audit_link=math_plt=0 math_und=0 und=17/26
d8_disasm_audit=PASS packs=64 guard=12 fills=48 mma=3 convert=1 store=1
d8_disasm_audit_scope=real_v81_object symbol=run_mode46_d8_one_trial object=build\d8skel\d8-body.so
```

What this establishes for the body build (it is a diagnostic-mode audit no
longer):

- **the critical interval is in the binary**: `mxclracc=1`, `mma=3`,
  `convert=1`, `store=1` inside `run_mode46_d8_one_trial`; `guard=12`;
  `fills=48`; `packs=64`;
- **pack alignment**: the four source arrays `ahi_local/alo_local/whi_local/
  wlo_local` are at `0xA400/0xAC00/0xB400/0xBC00`, size 0x800,
  `misalign=0` (all `%128==0`) — the fix from `84195fc` is in this object;
- **the diagnostic image-window test is absent** (no `hmx_d8_diag_attr`
  anchor; that code is compiled only with `HMX_D8_DIAG`), which is expected;
- **the scope line names what was actually audited**: `real_v81_object ...`.

**Registered values unchanged.** The four operand FNV constants in
`hmx_mode46.h` / `hmx_d8_contract.h`, the metadata layout and schema, the
issued-order block, the fill masks and the guard size are unchanged since
`d42667d` (empty `git diff` for those files; the `d8-rev3-sequence` block was
not edited). `run_hmx_d8_sim.ps1` PASS after this build: the four reference
digests are unchanged (`safe c9abf30e…`, `wlo f0b3b4aa…`, `ahi b6328e88…`,
`both 5285b463…`), `d8_checks=79 fail=0`, `d8_rev3_checks=104 fail=0`.
`verify.ps1 -Profile Fast` PASS after the changes: `PASS=10 FAIL=0 SKIP=21`.

## 3. Protocol (fixed; one session, zero retries)

Preconditions, all offline: §8 pre-validation PASS; §9 owner approval; the
2026-12-08 `gate.sh` repair is in place (incident README §7: `hb_age` falls
back to `since` when the heartbeat is missing) — the repaired gate was
verified `PASS=19 FAIL=0`.

1. **One gate acquisition.** From the repository root, after approval:
   ```
   bash /d/npu-gate/gate.sh with --project hexatrain-d8-body --min-mem 1 -- \
     bash scripts/run_d8_body.sh > docs/evidence/d8-body-0x0D1A6007/session.txt 2>&1
   ```
   No `--timeout`: the wait policy is to block until acquired.
2. Inside the gate, in this order: **lock-ownership assert** (exit 15 if
   `gate.sh status` does not name `hexatrain-d8-body`) → **adb bootstrap**
   (`adb start-server`, up to 5 tries; exit 14) → **Tier 2 identity** (exactly
   one online endpoint, `ro.serialno == ro.boot.serialno`, non-empty,
   `ro.kernel.qemu` empty; exit 10) → **mem pre-flight** (`MemAvailable >= 1 GB`;
   exit 13) → **deploy** skel/stub/host exe → **on-device sha256** of all three
   against §2 (exit 11) → **identity run** `6 30 -strict-build-id`
   (`IDENTITY_OK=PASS`, `build_id_status=MATCH`, exit code 0; exit 12) →
   **the condition sequence** A(q=6) → B(q=7) → C(q=8) → D(q=9), each exactly
   once → **evidence** → `gate.sh status` capture.
3. **Stop rule** (registered rev3 §10, applied by the script): stop immediately,
   no retry, if a condition returns rc ≠ 0; if `d8_contract=PASS` is absent; or
   if the `d8_label` is not an allowed terminal class for that condition
   (§4.3). Condition A must be `D8_CONTROL_SAFE`, else B/C/D are not run.
   A stopped session is over: there is no second condition sequence.
4. **One run only.** One gate acquisition, one identity call, four condition
   runs, **0 retries**. No extra diagnostic run, no re-run of a condition.
5. After the session: the owner is told immediately with the raw stdout and
   evidence first and the verdict afterwards (even if invalid). The second
   reader's post-run check (Phase E) compares **literally** with §4.

Release of the gate and the `gate.sh status` snapshot are point-in-time records
of a shared advisory lock; the snapshot is attached, not a per-run ledger.

## 4. Declared readings

These are the only values this run is read against; none is chosen after seeing
the run. Every row names its type and width. Nothing below is declared as a raw
byte sequence of a u16 word.

### 4.0 Type conventions

- **u32** — a 32-bit word. The host prints `d8_meta[i]` as a signed decimal
  `int`; the value below is the unsigned 32-bit **bit pattern**, compared as
  `word & 0xFFFFFFFF`. (Example: `0xC6231266` prints as `-970780058`.)
- **u16 value / i32 slot** — a result slot holds `(int)out[i]` where `out` is
  `uint16_t *`: a zero-extended 16-bit **value** in 0..0xFFFF. It is compared as
  the integer. It is not a byte order. (diag5's error: a u16 value `0x3C00` was
  written as its little-endian bytes `00 3C`.)
- **hex64** — a 64-character lowercase ASCII hex SHA-256, compared as text: the
  `d8_observed_sha256=` value. It is the SHA-256 of the 2,048-byte string made
  from the 1,024 slots by writing each slot's u16 value little-endian (low byte
  first). It is a digest of a byte string, not a u16 word.

### 4.1 Words required to be identical in all four conditions (type: u32 word)

| slot | declared value | field |
| --- | --- | --- |
| `metadata[0]` | `0x484D5831` | magic |
| `metadata[1]` | `81` | arch |
| `metadata[2]` | `12288` | vtcm bytes |
| `metadata[7]` | `1` | hmx_executed |
| `metadata[8]` | `1` | trials |
| `metadata[9]` | `0x0D1A6007` | build id |
| `metadata[10]` | `1` | mxclracc |
| `metadata[11]` | `3` | mma |
| `metadata[12]` | `1` | convert |
| `metadata[13]` | `1` | store |
| `metadata[14]` | `4` | pack |
| `metadata[15]` | `2` | bias |
| `metadata[19]` | `0xC6231266` | FNV Ahi |
| `metadata[20]` | `0x3B2D22D2` | FNV Alo |
| `metadata[21]` | `0x8B88609F` | FNV Whi |
| `metadata[22]` | `0xA66AF695` | FNV Wlo |
| `metadata[23]` | `0xF5EBD5C5` | guard pre (FNV-1a 32 of 1,536 zero bytes) |
| `metadata[24]` | `0xF5EBD5C5` | guard post |
| `metadata[25]` | `0x011FFF00` | guard status: status 0, first_bad 0xFFF, init 1, check 1 |
| `metadata[26]` | `0` | failure (NONE) |
| `metadata[27]` | `0x0D8A5003` | schema |
| `metadata[28]` | `0x00200004` | readback: trace 0, done 1, hvx 0, slots 1024 |
| `metadata[29]` | `0` | reserved |
| `metadata[30]` | `0` | cleanup |
| `metadata[31]` | `0` | reserved |

The host's summary lines are likewise required: `d8_contract=PASS first_bad=ok`,
`d8_host_class=D8_CONTRACT_OK`, `d8_results_ok=1`, `d8_rpc_status=0`,
`d8_capture=1`, `d8_cleanup=0`, `d8_failure=0 name=NONE`,
`d8_schema=0x0d8a5003 expected=0x0d8a5003`, and exit code 0 for each condition.

### 4.2 Words that depend on the condition (type: u32 word)

| slot | A | B | C | D |
| --- | --- | --- | --- | --- |
| requested q | 6 | 7 | 8 | 9 |
| condition (selector low nibble) | 0 | 1 | 2 | 3 |
| `metadata[16]` fill echo | `0x01A5A501` | `0x01A5A507` | `0x01A5A503` | `0x01A5A505` |
| `metadata[17]` address echo | `0x00000040` | `0x00001840` | `0x00001840` | `0x00000040` |
| `metadata[18]` selector echo | `0x00000600` | `0x00000701` | `0x00000802` | `0x00000903` |

(fill echo = mask | 0xA5A5<<8 | 1<<24; address echo = out 64 |
Wlo 48<<7 for B/C; selector echo = condition | q<<8.)

### 4.3 Numeric outcome: the four registered references (type: hex64)

| name | `d8_observed_sha256` |
| --- | --- |
| `safe` | `c9abf30e3b440ddaa2e21bf0b0d327195c7eb8d3f23c5960abaa7debea20203d` |
| `wlo` | `f0b3b4aa71b09377a826f2a6d98903d4aa56fdc45911c373057d3fe69881f6fb` |
| `ahi` | `b6328e88b4f9be50e6ace56b9a1db552a1ce3873f5d1f1a3016781cfe0760fcc` |
| `both` | `5285b463b94e16aac99635ae5a706c286665249be731292f8ad12449de32535d` |

The registered classification (rev3 §9; the host's `d8_label`):

| condition | allowed `d8_matched` name | terminal class (`d8_label`) |
| --- | --- | --- |
| A | `safe` only | `D8_CONTROL_SAFE` |
| B | `safe` | `D8_NO_VIOLATION_OBSERVED` |
| B | `wlo` | `D8_VIOLATION_WLO_SUSPECT` |
| B | `ahi` | `D8_VIOLATION_AHI_SUSPECT` |
| B | `both` | `D8_VIOLATION_BOTH_SUSPECT` |
| C | `safe` | `D8_NO_VIOLATION_OBSERVED` |
| C | `wlo` | `D8_VIOLATION_WLO_SUSPECT` |
| D | `safe` | `D8_NO_VIOLATION_OBSERVED` |
| D | `ahi` | `D8_VIOLATION_AHI_SUSPECT` |

Anything else — a digest matching none of the four references
(`D8_INCONCLUSIVE_NUMERIC`), or condition A matching a reference other than
`safe` (`D8_CONTROL_ANOMALY`) — is **not** an allowed PASS outcome.

To pin the u16 convention, the head 16 cells of the `safe` reference (type:
**u16 value**, compared as the integer; these are `results[0..15]` for condition
A, and they are not a byte listing):

`0x5401 0x5400 0x3000 0x5401 0x5474 0x57C4 0x5428 0x505D 0x0000 0x5737 0x0000 0x512F 0x0000 0x404C 0x55EB 0x0000`

### 4.4 Recorded but not required

`metadata[3]` (elapsed kernel_us), `metadata[4]` (power), `metadata[5]` and
`metadata[6]` (locks) vary; the individual 1,024 result cells are not declared
beyond the digest equality and the contract's 0..0xFFFF rule. No row above is
optional.

## 5. Verdicts

| verdict | condition |
| --- | --- |
| **PASS** | the session ran exactly as §3 (one session; identity ok; on-device digest matches; `build_id_status=MATCH`; one A→B→C→D sequence); every condition has `d8_contract=PASS` and every §4 value holds; each condition's `d8_observed_sha256` is one of the names allowed for it in §4.3 and its `d8_label` is the matching terminal class. |
| **FALSIFIED** | the session ran (so not INVALID) but any declared reading in §4 was not produced: a §4.1/§4.2 word differs, the contract gate fails (`d8_contract=FAIL`, i.e. `D8_CONTRACT_FAILED`), the digest is outside the condition's allowed set (`D8_INCONCLUSIVE_NUMERIC`), condition A is `D8_CONTROL_ANOMALY` so B/C/D were not run, or the stop rule left fewer than four conditions run. Reads as: the registered model (its four reference arrays exactly describe a contract-clean run) is contradicted. Response: re-analysis, **not** a retry. |
| **INVALID** | `GATE_LOST` (gate exit 74), Tier 2 identity failure, on-device digest mismatch, `build_id_status != MATCH`, or more than one run executed (a condition repeated, or the A→B→C→D sequence started twice). Evidence is kept, the result is not read, and the report says so. |

**PASS is a statement about the pre-registered framework, not about hardware
safety.** A `D8_VIOLATION_*_SUSPECT` terminal class is a **PASS outcome**: the
experiment answered its question with the registered classifier. Conversely a
safe class is `D8_NO_VIOLATION_OBSERVED`, never `PROVEN`.

An INVALID verdict consumes no interpretation; a FALSIFIED verdict is answered
by re-analysis, not by another run.

## 6. Evidence (same set as diag5, one stdout per condition)

Directory `docs/evidence/d8-body-0x0D1A6007/`. Pre-run build evidence is already
there (README.md, `skel.bin`, `skel.sha256`, `host.sha256`, `stub.sha256`,
`audit-{A..D}.txt`, `nm.txt`, `disasm-handler.txt`).

The run adds (fixed names):

| file | content |
| --- | --- |
| `identity.txt` | the identity run stdout (`6 30 -strict-build-id`) |
| `A-stdout.txt` … `D-stdout.txt` | the raw stdout of each condition run, verbatim |
| `A-slots.csv` … `D-slots.csv` | the `d8_slots=` line of that stdout, verbatim (1,024 comma-separated ints) |
| `A-meta.csv` … `D-meta.csv` | the `d8_meta=` line, verbatim (32 comma-separated ints) |
| `skel.bin`, `skel.sha256` | the deployed object and its digest |
| `run_utc.txt` | `start_utc=…` / `end_utc=…` and `stamp=0x0D1A6007` |
| `gate_status.txt` | `bash /d/npu-gate/gate.sh status` captured at the end of the session (inside the lock; shows this project) |
| `device_dir.txt` | `ls -la` of the device evidence directory |
| `session.txt` | the gate wrapper's stdout for the session (operator redirect, §3) |
| `READINGS.md` | written **after** the verdict (Phase E) |

Redaction is kept as in diag5: no raw ADB endpoint / IP:port is committed; the
device serial is not an endpoint. Raw stdout is stored verbatim.

## 7. Corrections (post-run changes)

After the run no value in §4 may be edited. Any correction is a new dated
subsection marked **post-run**, with the reason and the git history that shows
the original text (diag5 §4a is the precedent). Values must never be adjusted to
an observation.

## 8. Independent pre-validation of this declaration — binding gate

No device contact until the second reader (Vibe) reports **PASS** for this
pre-validation and it is recorded in the repository.

The check is literal: Vibe compares the declaration table of §4 against the
values generated by the independent model (`d8model.py`), without normalising
endianness or rewriting hex:

- every §4.1/§4.2 hex value equals the model's value for the same field, read as
  the declared type and width (u32 bit pattern; u16 value);
- the four hex64 reference digests equal the model's four reference arrays
  serialised exactly as §4.0 defines;
- the classification table of §4.3 equals registered revision 3 §9;
- the §4.3 head row equals the model's `safe[0..15]` as u16 **values**;
- the four FNVs / guard digest / readback / guard status / echo values follow
  from the contract definitions (each check is by value, not by plausibility).

If a mismatch is found: fix this declaration and re-commit. The reason goes in
git history and in the correction note (§7). Nothing is adjusted to an
observation — no observation exists yet. **Until the pre-validation reports
PASS, no run is allowed.**

## 9. Budget requested (not granted by this document)

| item | value |
| --- | ---: |
| builds | 1 (already built, stamp `0x0D1A6007`) |
| gate acquisitions | 1 |
| device sessions | 1 |
| identity calls | 1 (mode 30, q=6) |
| condition runs | 4 (A, B, C, D — each exactly once) |
| retries | 0 |
| timing / performance | none |

The owner decides after §8 PASS. **This document and the committed build do not
authorise device contact.**

## 10. What this document does not change

The registered revision-3 targets are untouched: the issued-operation order
(18 entries, `<!-- d8-rev3-sequence:begin -->` block), the VTCM offsets
`+0/+2048/+4096/+6144/+8192/+10240/+10496/+10752`, fill form `16 x 128 B` and
masks A=1 B=7 C=3 D=5, Convert `Rs=0x0001`, Store `+8192`, the synchronisation
ban in `[mxclracc, Store #1]`, the guard 12 × 128 B, the four reference SHA-256
values, the four operand FNVs, the metadata layout / schema `0x0D8A5003`, the
classification order and terminal labels, and the fail-closed policy.

Labels at drafting time and until a verdict exists:
`B3_R2_SYNC_UNPROVEN` / `C2 NOT_RUN` / `D8_CONTRACT_FAILED`;
**臨界区間は一度も実行されていない。**
