# D8 body run, second attempt (corrected digest order) — binding pre-registration

Status: **binding; executable after §8 pre-validation PASS only.** It is issued
under the standing owner approval of 2026-12-19 (recorded in worklog §72): a
run is allowed without a further per-run approval when the §8 pre-validation is
PASS and the budget is within the ceiling of §9. **No device has been touched
for this registration.**

This is the D8 本体 run again, after the FALSIFIED verdict of `c117515`: the
registered revision-3 experiment (conditions A–D, the 18-entry issued-operation
order with `mxclracc` and the critical interval), built without `HMX_D8_DIAG`,
with the two defects found by the 2026-12-19 re-analysis fixed:

- **R-1 — the decoder order**: the handler now returns the 1,024 slots in
  decoded cell order `s*32+o` (`results[s*32+o] = out[store(s,o)]`,
  `store(s,o) = (s>>1)*64 + o*2 + (s&1)`), as the evidence contract item 9
  requires. `c117515` returned `out[i]` (raw crouton order) while the host
  hashed the returned order and the reference digests are hashes of the decoded
  order — no PASS was possible. `c117515` and its numbers are **not** edited;
  this is a new registration with new numbers.
- **R-2 — the accumulator model**: the four reference digests are the
  **exact-double accumulation** model of the re-analysis registration §3 (the
  96 products summed exactly, rounded once to FP16, negative→0). Only `safe`
  changes: `c9abf30e…` → `06e042bc…`; `wlo`/`ahi`/`both` are unchanged.
- **A host digest self-test is a pre-run gate** (re-analysis §6 item 2):
  `hmx_d8_exact_refs_test.py` + `probe_d8_digest_selftest.c`, wired into
  `run_hmx_d8_sim.ps1`. Positive: the four exact references hash to the four
  declared digests. Negative: the same `safe` in raw crouton order hashes to
  `9c3f35bb…` (the c117515 observation) and matches none of the four.

Companions: [hmx-v81-d8-body-prereg.md](hmx-v81-d8-body-prereg.md) (`c117515`),
[hmx-v81-d8-reanalysis-registration.md](hmx-v81-d8-reanalysis-registration.md),
[evidence/d8-body-0x0D1A6007/READINGS.md](evidence/d8-body-0x0D1A6007/READINGS.md).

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

Project name: `hexatrain-d8-body`.

## 1. What this run tests — and what it does not

**Tests** (unchanged): **D8a** — did MMA #2 finish reading Wlo at `+6144`
before the output phase wrote it; **D8b** — did MMA #1/#2 finish reading Ahi at
`+0` before the output phase wrote it. Conditions, in this order, each once:

| condition | q | fill mask | what it is |
| --- | ---: | ---: | --- |
| A | 6 | 1 | numeric control (no operand fill) |
| B | 7 | 7 | fill Wlo and Ahi after MMA #3 |
| C | 8 | 3 | isolates D8a |
| D | 9 | 5 | isolates D8b |

It also re-tests whether the corrected comparator and the exact-double reference
model reproduce the device on the same build.

**Does not test**: it is one build, one instruction distance, one run; it cannot
retire `B3_R2_SYNC_UNPROVEN`, cannot change `C2 NOT_RUN`, and does not measure
timing, distance, full-tile accuracy, the later writes or training.

**Labels.** At drafting time: `B3_R2_SYNC_UNPROVEN` (unchanged),
`C2 NOT_RUN` (unchanged), D8 = **`D8_CONTROL_ANOMALY`** (the terminal class of
the c117515 condition A; no numeric D8 answer). After this run:

- PASS → the D8 label becomes the terminal class(es) of §4.3 (e.g.
  `D8_NO_VIOLATION_OBSERVED` or `D8_VIOLATION_*_SUSPECT`; never `PROVEN`);
- FALSIFIED → the registered terminal class of the outcome is recorded, the
  state stays non-numeric;
- INVALID → the label is unchanged.

`B3_R2_SYNC_UNPROVEN` and `C2 NOT_RUN` never change. The critical interval has
been executed once (c117515, condition A only); **this attempt would be the
second execution**.

## 2. The object of record (build and audit)

Built 2026-12-19 from the worktree after the re-analysis commit `d326800`
(source-only changes listed below), with
`scripts/build_hmx_d8_skel.ps1 -Stamp 0x0D1A6008 -Out d8-body-r2.so` (no
`-Diag`). The bundle is **not reproducible**; this file is the object of record.

| field | value |
| --- | --- |
| stamp (HMX_PROBE_BUILD_ID) | `0x0D1A6008` — new |
| skel file | `docs/evidence/d8-body-0x0D1A6008/skel.bin` (built as `build/d8skel/d8-body-r2.so`) |
| skel size / sha256 | 34712 B / `3aa73dc0c7357fda82e0794e07ce7f0a7f2135d1cfd428507326526826cb3b08` |
| host exe | `build/d8host-body-r2/hexatrain_hmx_acc_residual_test`, 43528 B, sha256 `c63702799b7891e37e3a6af70ecf74f9102600d434c4aedfedc4d554e3650987` |
| stub | `build/d8host/libhexatrain_hmx_acc_residual.so`, 8128 B, sha256 `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1` (unchanged) |
| toolchain | Hexagon SDK 6.6.0.0, HEXAGON_Tools 19.0.07, the SDK's `qaic`; NDK r27c `aarch64-linux-android21-clang` for the host exe |
| host build id | `-DHMX_PROBE_BUILD_ID=0x0D1A6008` |

### 2.1 Fixes in this build (only these; c117515 numbers are not edited)

1. `hmx_mode46_d8.h` readback loop — decoded order (flat loop,
   `results[i] = out[(i & ~63) + ((i & 31) << 1) + ((i >> 5) & 1)]`, which is
   `out[store(i>>5, i&31)]`). A first nested-loop form changed the compiler's
   fill-loop register allocation and the audit could not resolve the 3rd fill
   loop; the flat form passes the unchanged audit (below). The flat loop is the
   identical mapping.
2. `hmx_mode46_host.h` `d8_ref_sha[0]` = `06e042bc…` (the exact-double `safe`
   digest); the other three unchanged.
3. New CPU gate: `host_tests/hmx_acc_residual_rpc/hmx_d8_exact_refs_test.py`
   (exact-double reference derivation, 17 checks) and
   `probe_d8_digest_selftest.c` (host digest path + negative control, 17
   checks), both wired into `scripts/run_hmx_d8_sim.ps1`
   (`d8_exact_refs=PASS`, `d8_digest_selftest=PASS`).
4. New run script `scripts/run_d8_body_r2.sh`: the same protocol as
   `run_d8_body.sh` with the new stamp/hashes and one evidence fix — the
   section-6 evidence (`gate_status.txt`, `device_dir.txt`, `end_utc`) is now
   written also when the stop rule ends the session early. The c117515 script
   exited at that point and skipped it.

### 2.2 Disassembly audit (4/4 PASS on this exact object)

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
d8_disasm_audit_scope=real_v81_object symbol=run_mode46_d8_one_trial object=build\d8skel\d8-body-r2.so
```

The critical interval is present, guard=12, fills=48, packs=64, the four pack
sources are 128 B aligned. The audit was not changed; it passed on this object
for all four conditions (outputs in `audit-{A..D}.txt`). The D8 CPU suite
(`run_hmx_d8_sim.ps1`) is PASS with the new self-test gates. The legacy
float32 model (`g_d8_refs` in `hmx_d8_min_sim.c`, `hmx_d8_independent_test.py`)
still passes and is kept as the c117515 model; it is **not** the source of the
§4.3 values of this registration (those come from
`hmx_d8_exact_refs_test.py` / `exact-refs.txt`).

## 3. Protocol (fixed; one session, zero retries)

Preconditions, all offline: §8 pre-validation PASS; the 2026-12-08 `gate.sh`
repair in place (incident README §7); the standing approval (§9) in force.

1. One gate acquisition from the repository root:
   ```
   bash /d/npu-gate/gate.sh with --project hexatrain-d8-body --min-mem 1 -- \
     bash scripts/run_d8_body_r2.sh > docs/evidence/d8-body-0x0D1A6008/session.txt 2>&1
   ```
   No `--timeout`: the wait policy is to block until acquired.
2. Inside the gate, in this order: lock-ownership assert (exit 15) → adb
   bootstrap (exit 14) → Tier 2 identity (exactly one endpoint,
   `ro.serialno == ro.boot.serialno`, non-empty, `ro.kernel.qemu` empty;
   exit 10) → `MemAvailable >= 1 GB` (exit 13) → deploy skel/stub/host exe →
   on-device sha256 of all three against §2 (exit 11) → identity run
   `6 30 -strict-build-id` (`IDENTITY_OK=PASS`, `build_id_status=MATCH`,
   exit 0; exit 12) → the condition sequence A(q=6) → B(q=7) → C(q=8) →
   D(q=9), each exactly once → evidence → `gate.sh status`.
3. Stop rule (registered rev3 §10): stop immediately, no retry, if a condition
   returns rc ≠ 0; if `d8_contract=PASS` is absent; or if `d8_label` is not an
   allowed terminal class for that condition (§4.3). Condition A must be
   `D8_CONTROL_SAFE`. **After a stop the script still writes the section-6
   evidence and exits 4.**
4. One run only: one gate acquisition, one identity call, four condition runs,
   0 retries. No extra diagnostic run, no re-run of a condition.
5. Immediate report: raw stdout and evidence first, verdict afterwards.

### 3a. Pre-run amendment — endpoint selection by serial (2026-12-19, before the run)

At the pre-run check two online endpoints were attached (the NX741J at
`192.168.55.12:5555` and an unrelated Xperia Z3 Tablet `CB5A22PW8X`). That
violated the "exactly one endpoint" wording of §3.2 and also made `gate.sh`'s
`mem_kb` fail (its `adb` without `-s` sees two devices). The owner answered
"-s で指定すればいいのでは". Recorded answer:

**Amendment (no declared reading, build or budget changes):**

- the gate is invoked with the documented `NPU_ADB_SERIAL=192.168.55.12:5555`
  environment variable (`gate.sh` uses `-s` for its own adb calls, including
  the memory check);
- the run script reads the same variable. When it is set, the Tier 2 identity
  step requires that this exact endpoint is one of the online `device`
  entries, and that for that endpoint `ro.serialno == ro.boot.serialno`,
  non-empty, and `ro.kernel.qemu` empty. In this branch the "total online
  endpoints == 1" count is not required. Unset → the original
  exactly-one-endpoint rule (fail closed).
- every other check is unchanged; every adb call in the script already uses
  `-s "$EP"`.

## 4. Declared readings

The same type conventions as c117515 §4.0: **u32** = unsigned 32-bit bit pattern
(`d8_meta[i]` prints signed decimal); **u16 value** = a zero-extended result
slot (`results[i]`); **hex64** = 64-char lowercase SHA-256 of the 1,024 u16
values serialised u16 LE. No value below is a byte-order listing of a u16 word.

### 4.1 Words identical in all four conditions (type: u32 word)

| slot | declared value | field |
| --- | --- | --- |
| `metadata[0]` | `0x484D5831` | magic |
| `metadata[1]` | `81` | arch |
| `metadata[2]` | `12288` | vtcm bytes |
| `metadata[7]` | `1` | hmx_executed |
| `metadata[8]` | `1` | trials |
| `metadata[9]` | **`0x0D1A6008`** | build id |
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
| `metadata[23]` | `0xF5EBD5C5` | guard pre |
| `metadata[24]` | `0xF5EBD5C5` | guard post |
| `metadata[25]` | `0x011FFF00` | guard status |
| `metadata[26]` | `0` | failure (NONE) |
| `metadata[27]` | `0x0D8A5003` | schema |
| `metadata[28]` | `0x00200004` | readback |
| `metadata[29]` | `0` | reserved |
| `metadata[30]` | `0` | cleanup |
| `metadata[31]` | `0` | reserved |

Host summary lines required too: `d8_contract=PASS first_bad=ok`,
`d8_host_class=D8_CONTRACT_OK`, `d8_results_ok=1`, `d8_rpc_status=0`,
`d8_capture=1`, `d8_cleanup=0`, `d8_failure=0 name=NONE`,
`d8_schema=0x0d8a5003 expected=0x0d8a5003`, exit code 0 per condition.

### 4.2 Words that depend on the condition (type: u32 word)

| slot | A | B | C | D |
| --- | --- | --- | --- | --- |
| requested q | 6 | 7 | 8 | 9 |
| condition | 0 | 1 | 2 | 3 |
| `metadata[16]` fill echo | `0x01A5A501` | `0x01A5A507` | `0x01A5A503` | `0x01A5A505` |
| `metadata[17]` address echo | `0x00000040` | `0x00001840` | `0x00001840` | `0x00000040` |
| `metadata[18]` selector echo | `0x00000600` | `0x00000701` | `0x00000802` | `0x00000903` |

### 4.3 Numeric outcome — the four exact-double references (type: hex64)

| name | `d8_observed_sha256` |
| --- | --- |
| `safe` | **`06e042bcc5b876ecae38cbf48b068b9e887a63951eba2da3f086bab4a81ac38d`** |
| `wlo` | `f0b3b4aa71b09377a826f2a6d98903d4aa56fdc45911c373057d3fe69881f6fb` |
| `ahi` | `b6328e88b4f9be50e6ace56b9a1db552a1ce3873f5d1f1a3016781cfe0760fcc` |
| `both` | `5285b463b94e16aac99635ae5a706c286665249be731292f8ad12449de32535d` |

Classification (rev3 §9, unchanged): A `safe` → `D8_CONTROL_SAFE`; B
`safe`→`D8_NO_VIOLATION_OBSERVED`, `wlo`→`D8_VIOLATION_WLO_SUSPECT`,
`ahi`→`D8_VIOLATION_AHI_SUSPECT`, `both`→`D8_VIOLATION_BOTH_SUSPECT`; C
`safe`→`D8_NO_VIOLATION_OBSERVED`, `wlo`→`D8_VIOLATION_WLO_SUSPECT`; D
`safe`→`D8_NO_VIOLATION_OBSERVED`, `ahi`→`D8_VIOLATION_AHI_SUSPECT`.
Anything else: `D8_INCONCLUSIVE_NUMERIC`; A not `safe`: `D8_CONTROL_ANOMALY`.

The head 16 values of the new `safe` reference (type: **u16 value**,
`results[0..15]` for condition A; not a byte listing):

`0x5401 0x5400 0x3000 0x5401 0x5474 0x57C4 0x5428 0x505D 0x0000 0x5737 0x0000 0x512F 0x0000 0x404C 0x55EB 0x0000`

### 4.4 Recorded, not required

`metadata[3]` (elapsed), `[4]` (power), `[5]`, `[6]` (locks); individual result
cells beyond the digest and the 0..0xFFFF rule.

## 5. Verdicts

| verdict | condition |
| --- | --- |
| **PASS** | the session ran exactly as §3 (one session; identity ok; on-device digest matches; `build_id_status=MATCH`; one A→B→C→D sequence); every condition has `d8_contract=PASS` and every §4 value holds; each `d8_observed_sha256` is an allowed name for its condition (§4.3) and `d8_label` is the matching class. |
| **FALSIFIED** | the session ran (not INVALID) but a declared reading in §4 was not produced: a word differs, the contract gate fails, the digest is outside the allowed set (`D8_INCONCLUSIVE_NUMERIC`), condition A is `D8_CONTROL_ANOMALY` so B/C/D were not run, or fewer than four conditions ran. Response: re-analysis, not a retry. |
| **INVALID** | `GATE_LOST` (gate exit 74), Tier 2 identity failure, on-device digest mismatch, `build_id_status != MATCH`, or more than one run executed (a condition repeated, or the A→B→C→D sequence started twice). Evidence kept; nothing interpreted. |

A `D8_VIOLATION_*_SUSPECT` class is a **PASS outcome**; a safe class is
`D8_NO_VIOLATION_OBSERVED`, never `PROVEN`.

## 6. Evidence (same set as diag5 / c117515, per condition)

Directory `docs/evidence/d8-body-0x0D1A6008/`. Pre-run (`skel.bin`, `skel.sha256`,
`host.sha256`, `stub.sha256`, `audit-{A..D}.txt`, `disasm-handler.txt`, `nm.txt`,
`exact-refs.txt`, `README.md`). The run adds: `identity.txt`,
`{A..D}-stdout.txt`, `{A..D}-slots.csv`, `{A..D}-meta.csv`, `run_utc.txt`,
`gate_status.txt`, `device_dir.txt`, `session.txt`, `READINGS.md`.
Redaction as before (no ADB endpoint / IP:port; the worktree prefix is removed
from `session.txt`).

## 7. Corrections (post-run)

After the run no value in §4 may be edited. Any correction is a new dated
subsection marked **post-run**; values are never adjusted to an observation.
The c117515 §4 numbers (incl. `c9abf30e…`) stay as history; the new §4.3 numbers
come from the exact-double model of the re-analysis registration.

## 8. Independent pre-validation — binding gate (Phase B)

No device contact until the second reader reports **PASS** and it is recorded
in the repository. The check is literal, against the independent exact-double
model:

- every §4.1/§4.2 hex value read as declared (u32 bit pattern / u16 value);
- the four hex64 reference digests equal the model's **exact-double** arrays
  (this includes the three values the re-analysis left as "DSH calculation":
  `wlo`/`ahi`/`both` raw-order digests, the 543/777/853 difference counts, and
  the float32 vs exact-double derivation);
- the classification table equals rev3 §9; the §4.3 head row equals
  `safe[0..15]` as u16 values;
- the hash-order convention: the digest is over the **decoded** cell order
  `s*32+o`; the handler now returns that order;

## 9. Budget (standing approval of 2026-12-19; worklog §72)

| item | ceiling |
| --- | ---: |
| gate acquisitions | 1 |
| device sessions | 1 |
| identity calls | 1 (mode 30, q=6) |
| condition runs | ≤ 4 (A, B, C, D each once) |
| retries | 0 |
| device | the same device only |

Within this ceiling with §8 PASS, no further per-run approval is needed. Over
the ceiling, another device, or a new risk class: stop and report. (An INVALID
caused by the environment — GATE_LOST, disconnect, host failure — with the
registration text unchanged is covered by the standing approval for one more
session; a contract/design cause is not.)

## 10. What this document does not change

The registered revision-3 targets are untouched: the issued-operation order,
the VTCM offsets `+0/+2048/+4096/+6144/+8192/+10240/+10496/+10752`, the fill
form `16 x 128 B` and masks A=1 B=7 C=3 D=5, Convert `Rs=0x0001`, Store
`+8192`, the synchronisation ban in `[mxclracc, Store #1]`, guard 12 × 128 B,
the four operand FNVs, metadata layout / schema `0x0D8A5003`, the classification
order, the fail-closed policy. Only the slot order (R-1) and the four reference
digests (R-2) change, both by the re-analysis registration.

Labels at drafting time: `B3_R2_SYNC_UNPROVEN` / `C2 NOT_RUN` /
`D8_CONTROL_ANOMALY`; 臨界区間は 1 回実行済み（条件 A のみ）。
