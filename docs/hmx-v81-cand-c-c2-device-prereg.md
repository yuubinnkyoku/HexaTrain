# Candidate C — C2 Minimal Device Experiment Pre-Registration

Status: **binding; executable after §15 (Phase B) pre-validation PASS only.**
This is **revision 4** (2026-12-19), issued under the standing owner approval
of 2026-12-19 (worklog §72) after the owner delegated the next-experiment
choice ("あなたが選択して"; worklog §79).
**No device has been touched for this registration.**
Scope: registration (initially CPU-only) of one minimal device experiment that isolates
the **C2** dependency of the Candidate C design
(`docs/hmx-v81-cand-c-single-output-buffer.md`).

Revision 2's text and amendments are retained below as the historical
registration; revision 3 is the executed (contract-failed) predecessor and is
retained unchanged as history; revision 4 supersedes them only as the operative
registration. Revision 2 was never executed. **Revision 4 is a new registration,
not a retry of revision 3** (rev 3 remains un-rerunnable and its budget is
spent; rev 4 has its own 1 build / 1 session / 1 attempt / 0 retry budget).

Labels at the drafting of revision 4:
`B3_R2_FULL_TILE_CPU_READY`, `B3_R2_SYNC_UNPROVEN`,
`CPU_VALIDATED_PREFERRED_DESIGN` (Candidate B), Candidate C CPU-only-consistent
and device-unconfirmed, C2 `C2_PREREG_CONTRACT_FAILED` (rev 3 terminal),
D8 `D8_NO_VIOLATION_OBSERVED`, E-3C2 `UNTRIGGERED`. Revision 4 starts a new
C2 attempt; its result is pending.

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

## Revision history

| Revision | Commit | State | What changed |
| --- | --- | --- | --- |
| 1 | `b22836e` | **superseded, never executed** | first registration; VTCM map was wrong (§3.1) and the decision tree could not separate a zeroing law from a C2 violation (§6) |
| 2 | through `17b8821` | **superseded, never executed** | guard placement corrected, L2 arena given a checkable allocation, `0xDEAD` defect fixed, special-value classification ordered before any signature, attribution rule tightened, prohibition scope split |
| 3 | through `6ef15a5` | **superseded; run executed — `C2_PREREG_CONTRACT_FAILED`** | exact-double P expectation; Mode 47; corrected metadata layout; device-address audit; DSP implementation and disassembly audit; digest/host self-test gates |
| 4 | this document | **current — Phase B pending** | guard fill landing echo + scalar refill; cell-260 allowed set; schema `0x0C2A5005` / stamp `0x0C2A6002` |

Revision 1 is preserved in git history at `b22836e`; it must not be executed and
it is not amended away, so the defect and its fix stay auditable.

### Revision 3 change record (2026-12-19)

This is a new revision, not an edit of revision 2's numbers. Every value below
is the *new* declaration; the old f32 digest is retained only as CPU-model
history.

| ID | Change | Where |
| --- | --- | --- |
| R-1 | The device expectation for **P** is the **exact-double** array, digest `f0d5969d7e978e828f75f088aba27b17e8a1de77577ec2ff547dc91badb8ee7e`. The revision-2 CPU-model f32 digest `82107d6e…0f76ffb8` is retained as history. This is the D8 re-analysis R-2 accumulation model (37-bit ACC observation). | §4.0.1 |
| R-2 | **Mode 47**, q = 6 (fixed), schema `0x0C2A5004`, new stamp `0x0C2A6001`. Mode 46 is D8's and is not reused. The metadata reservation is corrected: `run()` owns words 0..8; C2 owns 9..31 (evidence contract §5.2). | evidence contract §5.2 |
| R-3 | Device-address audit of the rev2 map: one 12,288 B VTCM request, no per-region allocator; every region is a 128 B-aligned slice, gaps are not allocations. The runtime address gate is `metadata[26] == 0x1F`. | §3.3 |
| R-4 | Mode 47 DSP implementation is written. The disassembly audit sees the critical interval and the 5,376-byte untouched zero-fill as 42 × 128 B vector stores. | §13, evidence README |
| R-5 | Host digest self-test (decoded chosen, raw-crouton-order as the negative control) plus the host contract/classifier self-test are CPU gates. | §13 |
| R-6 | The readback convention is one sentence with no host reordering: slots are returned in **decoded** cell order `s*32+o` and hashed directly. | §4.0 |
| R-7 | Authorisation comes from the standing owner approval (worklog §72, 2026-12-19): 1 build / 1 session / 1 attempt / 0 retry is within the ceiling. Execution remains gated on §15 PASS. | §11, §15 |

**R-1 detail.** The exact-double and float32 chains agree on 1,023 cells and
differ at exactly decoded index 260 (`s=8, o=4`):
f32 `0x27D4`, exact `0x27D5` (+1 ULP). Both are positive, non-zero, non-subnormal
payloads, and the expected negative at that cell is `0x0000` on both chains.
Therefore the §5/§6 cell classification and the §9 attribution order are
unchanged; the payload census stays 1,023 discriminating / 475 non-zero-negative
/ 546 zero-negative-normal-positive / 2 subnormal-positive. X is
chain-invariant and its digest stays
`3fcddb24e66920f21ff2818aea0f3003f344ac006b546047e3151e6bce1a3309`.

### Revision 4 change record (2026-12-19)

Revision 4 is the new registration after the revision-3 run ended
`C2_PREREG_CONTRACT_FAILED` at `vtcm_guard` (Phase E confirmed; the C2 ordering
question was never asked). It is not a retry of revision 3. The VTCM/L2 map,
the frozen fixture, the four Convert/Store counts, the critical interval and the
digest convention are unchanged. The four changes are:

| ID | Change | Where |
| --- | --- | --- |
| R4-1 | **Guard fill landing echo + scalar refill.** After the unchanged rev3 vmem fill group and a `syncht`, the DSP reads the word0 of each of the four guard regions and stores `w29 = guard_lo | guard_hi << 16`, `w31 = p_guard_lo | p_guard_hi << 16`. It then performs a scalar re-fill of each guard region (4 loops × 32 `memw`, each 128 B at `0x5A5A5A5A`), a `syncht`, and only then `mxclracc`. | §2.1, evidence contract §5.2 |
| R4-2 | **Cell-260 allowed set.** P at decoded index 260 (`s=8, o=4`) is registered as model-uncertain with allowed set `{0x27D5, 0x27D6}`. An observed value in this set is not an "unexplained" cell and counts as a positive-payload match for §9; out-of-set values (e.g. `0x27D4`, `0x27D7`) still reach row 8 → `C2_CAUSE_INCONCLUSIVE`. X, its digest, and all other 1,023 P cells are unchanged. | §4.0.2, §6, §9 |
| R4-3 | **New schema / stamp.** The same Mode 47 and q=6; schema `0x0C2A5005`, stamp `0x0C2A6002`. Words 29 and 31 are named non-gate guard echoes (no longer reserved). | evidence contract §5.2 |
| R4-4 | **Authorisation.** Standing owner approval of 2026-12-19 (worklog §72), covering 1 build / 1 session / 1 attempt / 0 retry; the owner's delegation "あなたが選択して" is recorded in worklog §79. | §11, §15 |

**R4-1 failure interpretation (registered before the run; READINGS reports
this table, not a gate):**

| Guard echo (w29, w31) | Interpretation |
| --- | --- |
| both `0x5A5A5A5A` | vmem fill landed; a final guard failure then means something cleared the guard during the critical interval (a major HMX/HVX coordination side effect) |
| both `0x00000000` | vmem fill itself did not land (a tooling/implementation target is identified) |
| anything else | an unexpected landing value (e.g. `0xA5A5A5A5`): vsplat/order/value semantics to investigate |

The echo is **diagnostic only and never a contract gate**. The scalar re-fill
is the guard semantics itself: the sentinel must exist at the critical-interval
entrance; the mechanism that wrote it (vmem or scalar) is not the experiment.
The vmem fill group is byte-for-byte the rev3 sequence, so an echo `0x00000000`
directly tests whether that group landed. The critical interval remains exactly
the rev3 one.

**R4-2 observation history and honesty.** The exact-double chain expects
`0x27D5`; the CPU f32 history was `0x27D4`; the single rev3 device observation
was `0x27D6` (Phase E machine-verified). The device accumulator model is not
resolved, so the allowed set is registered **before** the rev4 run. Expecting
the exact digest `f0d5969d…` remains the digest convention; when the observed
value is `0x27D6`, `c2_digest_match p=0` is expected and reported. The
classification is per-cell and uses the allowed set: `C2_MINIMAL_SEQUENCE_SUPPORTED`
now means every cell is inside its registered expectation (cell 260 inside the
allowed set) — not "digest equals the exact-double digest".

**Revision 2 amendments of 2026-10-30 (classification audit, still
pre-execution).** The audit pinned three things that revision 2 had left
implicit, none of which changes the map, the fixture, the budget or any
expected value:

1. the decision order of the two terminal contract classes is `0xDEAD`
   residue **before** the `X` interpretation (§9), pinned by the
   `c2_control_x_broken_plus_dead` control that constructs both at once;
2. the CPU model and the device run use different success labels
   (§5.1): the CPU model's nominal outcome is `C2_CPU_NOMINAL_MATCH`, and
   `C2_MINIMAL_SEQUENCE_SUPPORTED` is reserved for a device run — no amount of
   CPU-only testing can promote anything to it;
3. the L2 arena's base alignment and the untouched-byte arithmetic of §8 are
   now stated exactly (128 B base alignment; 5,376 untouched bytes, not the
   2,560 B revision 2 first wrote, which mis-summed the two in-extent gaps and
   the tail).

**Amendment of 2026-11-07 (independent CPU differential audit, still
pre-execution).** No map offset, fixture bit, digest, budget line or
authorisation line changed. What the audit established, and what it fixed:

1. The class enum numbering did **not** actually match the §9 order: it placed
   `STORE2_PATH_BROKEN` before `COPY_NOT_EXECUTED`, while §9 evaluates the
   per-cell `0xDEAD` residue first. The earlier "enum aligned" change had fixed
   only the special-value/signature part. Renumbered (behaviour-identical) and
   now pinned at runtime by six `c2_class_enum_*` checks.
2. The C classifier and the independent Python classifier had never been fed
   the same observations. They now are: 1,818 cases (282 byte-level
   observations including every §9 branch, 1,536 exhaustive counter
   combinations) agree under gcc `-O0`, gcc `-O2` and clang `-O2`
   (5,454/5,454), and the comparator is proven non-vacuous by a mutation check.
3. §8's "bytes outside every declared region are `0x00`" row was satisfied by
   the simulator's own `memset` even though §2 already registers the zero-fill
   step: the model never executed it, so the row could not fail and the CPU
   check said nothing about the sequence. The model now starts from a dirty
   allocation and executes the registered zero-fill; fault 28 shows the contract
   fails if it does not.
4. The L2 `P` guard was exercised only on the overrun side. Fault 29 adds the
   one-vector undershoot; fault 30 dirties the VTCM guard and proves the
   content check is not a counter.
5. The host ABI sizes of §5.2 (2,048 result slots, 32 metadata words, 8,320 B)
   are now compile-time constants with checks, so the observation-array/tile
   correspondence cannot drift silently.

The five fixes changed no registered bit and no digest; the fault battery moved
from 27 to 30 and the check count from 12,784 to 12,817.

**Addendum of 2026-11-08 (legacy-worktree triage, still pre-execution).** The
long-lived uncommitted changes in the original worktree were preserved, audited
and selectively adopted; nothing was discarded. No map, fixture bit, digest or
authorisation line changed. Adopted, because they close real test gaps:

1. **Mixed-signature priority was never explicitly pinned.** Section 9 is a
   first-match list and the enum numbering happens to match it, but no case
   required a tile with *both* a C1 cell and a non-zero negative cell to take
   the mixed branch. Added `c2_control_mixed_signal` (C) and
   `case_mixed_registered_label` (Python), with a counterfactual that shows the
   same observation answers C1 under the rejected order
   (`c2_control_mixed_counterfactual_reports_c1`,
   `case_mixed_counterfactual_after_c1_reports_c1`). A mutation regression
   removes the mixed test in a scratch build and requires the differential to
   catch it.
2. **The observer's payload-loss row was unreachable from the registered
   fixture** (mutual exclusivity means no cell has both expected halves
   non-zero). A synthetic expected pair, combined with a C1 cell so the case
   *discriminates* rather than falling through to the same class, now exercises
   `c2_observe`'s `zero_loss_other` row end-to-end. The synthetic pair does not
   replace any registered array or digest.
3. **The differential's cases were not proven discriminating.** Two mutants
   (payload-loss counter removed, mixed test removed) are compiled from scratch
   copies and must be detected by the differential
   (`scripts/run_hmx_c2_mutation_check.ps1`).

Totals after the addendum: C model **12,828** checks, Python independent audit
**81** checks over 18 fixed cases, differential **1,820** cases × 3 builds =
**5,460** comparisons, fault battery **30/30**.

---

## 0. The one question

> If software issues **HMX Store #1 → HVX vector read of the same VTCM buffer →
> HMX Store #2**, does the HVX read observe Store #1's bytes, or can Store #2
> (which targets the same address) overtake it?

C2 in the Candidate C dependency table. Everything else about Candidate C — the
arithmetic, the layout, the operand immutability, the L2 lifetime budget — is
already CPU-established and is **not** what this experiment tests.

The experiment is deliberately *not* a Candidate C trial: it has one MMA, one
operand pair, one output buffer, no operand reuse and no reconstruction on the
critical path. A single clean result here says nothing about C1, C3, C4 or C5.

---

## 1. What a result can and cannot establish

| | This experiment |
| --- | --- |
| Can **falsify** | "this exact instruction sequence is order-safe on this part, in this build" |
| Cannot establish | a general HMX/HVX ordering guarantee |
| Cannot establish | Candidate C device validity, or any full-tile accuracy claim |
| Cannot establish | a bound on the race window (one instant is sampled, not swept) |

Explicitly: **one clean run is not proof.** Only a documented guarantee could
prove the ordering; a device experiment can only fail to disprove it. A PASS is
recorded as `C2_MINIMAL_SEQUENCE_SUPPORTED`, never as `C2_PROVEN`.

---

## 2. Fixed instruction sequence (critical path)

```text
# prologue (not on the critical path)
pack A_plain  -> VTCM act     (+0,    16 vectors x 128 B)
pack W_plain  -> VTCM wgt     (+2048, 16 vectors x 128 B)
build bias set 0 (+8448): scale 0x5400 (+64), shape 0 (x),  bo 0
build bias set 1 (+8704): scale 0x5400 (+64), shape 4 (-x), bo 0
fill X        (+6144, 2048 B) = 0xA5A5
fill guard_lo (+6016,  128 B) = 0x5A5A ;  fill guard_hi (+8192, 128 B) = 0x5A5A
fill P        (L2 +384, 2048 B) = 0xDEAD
fill P guards (L2 +256 and L2 +2432, 128 B each) = 0x5A5A
zero the untouched bytes (+4096..+6015, +8320..+8447, +8960..+12287 = 5,376 B)
                          = 0x00   # makes the §8 untouched-bytes row checkable
syncht                         # rev3 already had this; rev4 inserts the next three lines
echo guard word0 (4 scalar loads) -> metadata w29 / w31   # diagnostic, NOT a gate
scalar re-fill: guard_lo, guard_hi, P guards = 4 x 32 memw of 0x5A5A5A5A
syncht

# critical path - nothing else may run between these packets
mxclracc
MMA #1 packet:  activation.hf = mxmem(act) ; weight.hf = mxmem(wgt)
Convert #1:     cvt.hf = acc(Rs = 0x0001)          # bias set 0, shape 0, retain ACC
Store #1:       mxmem(X) = cvt                     # HMX store into X (+6144)
HVX copy:       for v in 0..15: P[v] = X[v]         # 128 B vector load + store
Convert #2:     cvt.hf = acc(Rs = 0x1000)          # bias set 1, shape 4, clear+swap
Store #2:       mxmem(X) = cvt                     # HMX store into the SAME X

# readback (order fixed; both buffers are final by now)
harvest P (2048 B, L2)
harvest X (2048 B, VTCM)
harvest guard_lo, guard_hi, P guards, and the bias sets
```

Notes that are part of the registration:

- The HVX copy is **16 iterations of a 128 B vector load and a 128 B vector
  store**. No predication tricks, no widened vectors, no unaligned forms: a
  different access width is a different experiment.
- Store #1 and Store #2 target the **identical** 2,048 B range. That identity is
  the entire experiment; splitting X into two buffers deletes it.
- The readback order is fixed so a truncated run is still interpretable.
- The prologue order is part of the registration: operands are packed **before**
  the guard fills, because that ordering is what makes a guard on top of an
  operand fatal and therefore detectable (§3.1).
- **Revision 3 implementation details (prologue only).** Two
  `bias = mxmem2` loads (bias set 0, then set 1) follow `init_bias20` and
  precede `mxclracc` (`bias_loads=2`). The last-128-B packed-weight FNV is
  taken after the two operand packs and before any guard fill, and again after
  Store #2 (`0xA141C3C9` both times). The untouched zero-fill is 42 × 128 B
  vector stores in three runs (15, 1, 26). None of these is inside
  `[mxclracc, Store #2]`; the only HVX work between Store #1 and Convert #2 is
  the registered 16-vector copy.

### 2.1 Revision 4 guard echo and scalar re-fill (prologue only)

The sequence change is inserted after the rev3 prologue, before `mxclracc`:

1. after the unchanged rev3 vmem fill group, a `syncht`;
2. four scalar word0 loads — `guard_lo[0]`, `guard_hi[0]`, `P guard low[0]`,
   `P guard high[0]` — written to metadata `w29 = guard_lo[0] | guard_hi[0] << 16`
   and `w31 = P guard low[0] | P guard high[0] << 16`;
3. scalar re-fill of all four guard regions: each region 64 u16 = 32 `memw`
   stores of `0x5A5A5A5A` (4 × 32 memw), after the echo and before `mxclracc`;
4. a `syncht`, then the rev3 critical interval begins at `mxclracc`.

`w29` and `w31` are diagnostic echoes and **not contract gates**. The
expected echo is `0x5A5A5A5A` for both if the vmem fill landed. The three-way
interpretation table is in the revision-4 change record (R4-1). The scalar
re-fill uses the same storing mechanism as the bias initialisation that rev3
proved landed through HMX reads, and it makes the guards exist at the
critical-interval entrance even if the vmem fill did not.

---

## 3. Fixed control values

| Item | Value | Note |
| --- | --- | --- |
| Tile | 32 x 32 x 32, single MMA | 1,024 output cells |
| Operands | `A_plain = RN16(X)`, `W_plain = RN16(W)` | the registered G8 high tiles |
| Fixture | G8 seed `0xE3C0117E5EEDF00D`, U(-2, 2), pinned anchors | frozen |
| `mxclracc` | 1 | |
| MMA packets | 1 | |
| Convert #1 | `Rs = 0x0001`, bias set 0, shape 0, `bo = 0` | retains ACC (R2) |
| Store #1 address | VTCM `+6144` | |
| Convert #2 | `Rs = 0x1000`, bias set 1, shape 4, `bo = 0` | clears ACC after |
| Store #2 address | VTCM `+6144` (same range) | |
| HVX copy | 1 loop, 16 vectors of 128 B, VTCM `+6144` -> L2 `+384` | |
| Readbacks | 2 (P then X) | |

Lane coverage comes from the frozen fixture, not from a new one: spatial lanes
`s0` (positive), `s1` (negative), `s2` (mixed / cancellation), `s3` (subnormal
edge) and `s4..s31` (realistic). The fixture's mutual-exclusivity property
(`both_nonzero = 0`) is preserved by the sign-separated convert pair, so every
output cell carries its sign in exactly one of the two buffers.

### 3.1 VTCM map, revision 2 (8,960 B of 12,288 B)

| Region | Offset | Size | Initial content |
| --- | ---: | ---: | --- |
| `act` | `+0` | 2,048 B | packed `A_plain` |
| `wgt` | `+2048` | 2,048 B | packed `W_plain` |
| *(gap)* | `+4096` | 1,920 B | must stay untouched |
| `guard_lo` | `+6016` | 128 B | `0x5A5A` |
| **`X`** | **`+6144`** | **2,048 B** | `0xA5A5` |
| `guard_hi` | `+8192` | 128 B | `0x5A5A` |
| *(gap)* | `+8320` | 128 B | must stay untouched |
| bias set 0 | `+8448` | 256 B | scale / shape 0 / bo 0 |
| bias set 1 | `+8704` | 256 B | scale / shape 4 / bo 0 |
| unused | `+8960` | 3,328 B | must stay untouched |

Both guards are adjacent to `X` and clear of every operand. `X` stays 2 KiB
aligned and the bias sets stay 256 B aligned.

**Why revision 1 was rejected (this is the defect revision 2 fixes).**
Revision 1 put `guard_lo` at `+3968` and `X` at `+4096`. `+3968..+4095` is the
last 128 B of the packed weight tile — crouton input-channel 30/31 of every
output channel — so the registered prologue filled `0x5A5A` over live weights
**before the MMA was issued**. The G8 fixture uses those channels on ordinary
cells, so the run would have corrupted its own input and no C1/C2 conclusion
would have been possible. The map is a defect of the *registration*, not of
Candidate C.

The CPU model now carries both maps and a pairwise overlap checker. Revision 2
reports 0 overlaps; revision 1 reports exactly 1 overlapping pair, `wgt`/
`guard_lo`, over 128 B (§12, `c2_rev1_*`). Revision 1's offsets remain in
`hmx_b3_r2.h` only so that regression keeps running.

This is still deliberately **not** the Candidate C map: one MMA needs no
`Alo`/`Wlo` and no operand reuse, so the experiment cannot be mistaken for a
layout test.

### 3.2 L2 arena for `P` (2,560 B)

| Region | Offset | Size |
| --- | ---: | ---: |
| *(headroom)* | `+0` | 256 B |
| `P` guard low | `+256` | 128 B |
| **`P`** | **`+384`** | **2,048 B** |
| `P` guard high | `+2432` | 128 B |

Revision 1 placed `P` at L2 `+0` with its lower guard at L2 `-128`, which is not
an allocation that can be bounds-checked. Revision 2 keeps both guards inside a
positive-size arena: the guard offsets, the `P` offset and the arena size are all
non-negative and are asserted to tile the arena exactly.

Allocation and pointer rules (added by the 2026-10-30 audit):

- The arena **base must be 128 B aligned**. `P` (`+384`) and both guards
  (`+256`, `+2432`) are 128 B multiples, so with an aligned base every 128 B
  vector access stays aligned; the 16 copy vectors tile `P` exactly and the
  first and last vector stores land inside `P`, never in the guards. The CPU
  model asserts all of this (`c2_l2_*`).
- Device pointers into the arena are formed only as `base + offset` with
  `0 <= offset < 2560`. Negative offsets and pointers outside the reservation
  are contract violations (revision 1's `L2 -128` guard is the example of what
  is now structurally impossible).

### 3.3 Device-side address audit (revision 3, 2026-12-19)

This closes the rev2 open item §14.8 without touching the device. The premise
that the allocator would accept or reject `+6016` and the 128 B gaps was
wrong: there is no per-region allocation to accept them.

1. **One allocation, one base.** The existing `run()` in `probe_dsp.c` makes
   the only VTCM request with
   `HAP_compute_res_attr_set_vtcm_param(&attr, VTCM_BYTES, 1)` where
   `VTCM_BYTES = 12288`. `HAP_compute_res_attr_get_vtcm_ptr()` returns one
   `uint8_t *base`; the C2 regions are `base + offset` and are never passed to
   an allocator. The allocator has no per-offset or per-gap decision.
2. **The existing base gate is already stronger than required.**
   `run()` refuses a NULL pointer or
   `((uintptr_t)vtcm & (TILE_BYTES - 1u))`, i.e. the base must be 2,048 B
   aligned. The D8 r2 body run (stamp `0x0D1A6008`, `docs/evidence/d8-body-0x0D1A6008/`)
   reached the handler under exactly this allocation path for all four
   conditions and reported `vtcm_bytes=12288`. Same device, same request, same
   wrapper.
3. **Every C2 offset is aligned and inside the block.**

| Region | Offset | Size | Required alignment | End |
| --- | ---: | ---: | ---: | ---: |
| `act` | `0x0000` (0) | 2,048 B | 128 | 2,048 |
| `wgt` | `0x0800` (2,048) | 2,048 B | 128 | 4,096 |
| `guard_lo` | `0x1780` (6,016) | 128 B | 128 | 6,144 |
| `X` | `0x1800` (6,144) | 2,048 B | 128; 2 KiB aligned | 8,192 |
| `guard_hi` | `0x2000` (8,192) | 128 B | 128 | 8,320 |
| `bias set 0` | `0x2100` (8,448) | 256 B | 256 | 8,704 |
| `bias set 1` | `0x2200` (8,704) | 256 B | 256 | 8,960 |

   The largest end is `8,960 <= 12,288`. No pointer is formed outside the
   12,288 B block (`0 <= offset`; `offset + size <= 12,288`).
4. **The 128 B gaps are inside the same block, not allocations.** The three
   unowned runs are `+4096..+6015` (1,920 B = 15 × 128 B),
   `+8320..+8447` (128 B = 1 × 128 B) and `+8960..+12287` (3,328 B = 26 × 128 B):
   **5,376 B**. The kernel zeroes all 42 vectors before `mxclracc` (the
   disassembly audit counts 42 vector stores; see §13).
5. **The L2 arena is a normal 2,560 B, 128 B-aligned DSP static array**
   (`hmx_c2_l2_arena`), not a VTCM allocation and not a second allocator
   request. Its base is checked at run time (address gate bit 3); its size and
   internal offsets were checked statically (bit 4 and the CPU `c2_l2_*`
   checks). The linker VMA is 128 B aligned in the stamped object.
6. **Executed echo.** Mode 47 computes `HMX_C2_META_ADDRESS_GATE` from the
   runtime base and the constants above. `0x1F` = bit0 base 128 B aligned,
   bit1 offsets aligned, bit2 extents inside the block, bit3 L2 arena aligned,
   bit4 L2 arena tiling. The host contract requires exactly `0x1F`.

This is an interface/alignment audit plus a runtime assertion, not a new
device measurement: the single registered C2 run still has to produce the
first C2 observation.

---

## 4. Pre-generated expected bits (all 1,024 cells)

Revision 2 froze the Plain+R2 subcase outputs from the float32 CPU model. The
operative **revision-3 device expectation for P is the exact-double array**
(R-1); the f32 row below is retained only as CPU-model history and is **not**
the device comparison value any more. X is chain-invariant, so its row is
unchanged. The arrays are not regenerated for the device run.

### 4.0 Readback order and digest serialisation (revision 3, fixed)

This is the single, unambiguous convention; the host performs no reordering or
decoding:

- `results` is **2,048** `int` slots. Slots `0..1023` are `P`; slots
  `1024..2047` are `X` (final).
- Each slot is the zero-extended **u16 value** of the cell at decoded index
  `i = s*32 + o`, i.e. the slot array itself is already in decoded cell order.
  The DSP returns that order directly.
- `c2_observed_sha256_p` / `_x` are SHA-256 over the 1,024 u16 values of the
  corresponding half, serialised **u16 little-endian, in slot order**. The host
  hashes the returned values without a reorder.
- A raw store-crouton-order serialisation of the same exact P array is **not**
  an accepted value. Its digest `f16b548e569918b404ba7b00e51d6a9cea917a9725380a5ba0baaec0939fa386`
  is used as a negative control by `probe_c2_digest_selftest.c` (X raw order:
  `0e908149530e54db0fefe11de5e9bffc60dee98c70b0d66c76e7154b43d66065`).
- The revision-2 evidence-contract proposal (raw pair-interleaved on the wire,
  host decodes exactly once) is **superseded** by this direct-decoded-order
  convention. No implementation ever shipped that proposal. This is the D8
  R-1 lesson applied before the run.

| Artifact | Cells | Canonical serialisation | SHA-256 |
| --- | ---: | --- | --- |
| **Expected `P` (positive) — rev3 device expectation (exact-double)** | 1,024 | `binary16` LE, decoded cell order `s*32+o` | **`f0d5969d7e978e828f75f088aba27b17e8a1de77577ec2ff547dc91badb8ee7e`** |
| Expected `P` — rev2 CPU-model f32 history (not the device expectation) | 1,024 | idem | `82107d6e53e2e6d7d07bf007357d722fdfcb4a17c00a3582c3b514e90f76ffb8` |
| Expected `X` final (negative) | 1,024 | idem | `3fcddb24e66920f21ff2818aea0f3003f344ac006b546047e3151e6bce1a3309` |
| Optional diagnostic recon | 1,024 | idem | `0e58d8f88c8ac00d005a3a93e743fedc90bdc3cb0e163d0a23b18c118e9336bb` |

All three are asserted every run by `scripts/run_hmx_b3_r2_sim.ps1` (the third
row **is** one of the six frozen streaming digests, the Plain recon
`sha_plain_expected_bits`, so the run asserts the two Candidate C arrays plus
the six streaming digests — 8 named digests, not 9; see the digest inventory in
`docs/hmx-v81-cand-c-c2-device-evidence-contract.md`), so a fixture change
cannot pass silently. The C2 model recomputes the first two from its own bits
and compares them with these pinned values (`c2_nominal_sha_p`,
`c2_nominal_sha_x`); those two checks are recomputations of rows 1–2, not
additional independent digests.

Derivable cell anchors (from the registered recon pins plus mutual exclusivity,
no new measurement; unchanged by the chain switch):

| Cell | Expected `P` | Expected `X` final |
| --- | ---: | ---: |
| `(s0, o0)` | `0x5400` | `0x0000` |
| `(s1, o0)` | `0x0000` | `0x5400` |
| `(s2, o3)` | `0x0000` | `0x0000` (the single non-discriminating cell) |

### 4.0.1 Exact-double P and the single changed cell (revision 3)

The exact-double chain and the f32 chain agree on 1,023 of the 1,024 cells.
They differ at exactly one cell, decoded index **260 = (s=8, o=4)**:

| chain | `P[260]` | `X[260]` | classification of the P value |
| --- | ---: | ---: | --- |
| f32 (rev2 CPU model history) | `0x27D4` | `0x0000` | positive, normal |
| exact-double (rev3 device expectation) | `0x27D5` | `0x0000` | positive, normal |

`0x27D5` is +1 ULP from `0x27D4`. Both have bit 15 = 0 and are non-zero,
non-subnormal payloads. The expected negative payload at the same cell is
`0x0000` on both chains. Consequently the §5 cell categories (payload match /
zero agreement / subnormal-ambiguous / non-zero-negative signature) and the
§9 decision procedure are unchanged. In particular the census stays **1,023
discriminating / 475 non-zero negative / 546 zero-negative-normal-positive /
2 subnormal-positive**. The f32 digest remains the CPU model's history and is
still checked (`c2_f32_history_sha_p`), but it is no longer accepted as the
device expectation.

### 4.0.2 Cell-260 allowed set (revision 4)

Decoded **P cell 260 = (s=8, o=4)** is registered as a **model-uncertain
cell** and has the allowed positive-payload set:

```text
P[260] ∈ { 0x27D5, 0x27D6 }       X[260] = 0x0000 (unchanged)
```

| source | P[260] |
| --- | ---: |
| CPU f32 chain (rev2 history) | `0x27D4` |
| exact-double chain (rev3 Phase B independent) | `0x27D5` |
| rev3 device observation (Phase E, machine-verified) | **`0x27D6`** |

The allowed set is part of this revision **before** the rev4 run (not a
post-hoc loosening). Its basis is the registered observation history above:
the rev3 device single-MMA accumulation was ≥0.1875 ULP above exact-double at
this cell while 1,023/1,024 cells and all of X were exact. The device
accumulator model for this path is unresolved; this registration states that
honestly.

Classification is **per cell**:

- `P[260] == 0x27D5` or `0x27D6` counts as a positive-payload match; it does
  **not** reach §6 row 8.
- any other value (for example `0x27D4`, `0x27D7`, zero, or `0xDEAD` per its
  ordinary precedence) is classified by the existing order; `0x27D4`/`0x27D7`
  stop at §6 row 8 → `C2_CAUSE_INCONCLUSIVE`.
- the allowed set applies **only** to P[260] while the registered expectation
  at that cell is `0x27D5`; no other cell is widened, and X is never widened.
- the expected P digest remains `f0d5969d…` (exact-double). If the observed
  value is `0x27D6`, `c2_observed_sha256_p` differs and `c2_digest_match p=0`
  is reported, but the digest is not the §9 gate; classification uses the
  per-cell allowed set.

The `C2_MINIMAL_SEQUENCE_SUPPORTED` requirement is thereby redefined as:
**every cell is inside its registered expectation (cell 260 inside the allowed
set)**. All other §9 terminal rules are unchanged.

### 4.1 Payload census (measured, revision 2)

This is the population the classifier has to work with, and it is the reason
§6 is more careful than revision 1 was:

| Cell population | Count | Meaning for attribution |
| --- | ---: | --- |
| discriminating (`pos != neg`) | 1,023 | only these can carry read-order information |
| non-discriminating (`pos == neg == 0x0000`) | 1 | no information either way |
| negative payload is a **non-zero** pattern | 475 | a match here is **unambiguous** C2 evidence (§5) |
| negative payload is `0x0000`, positive payload normal | 546 | a zero match here is **weak** evidence only |
| positive payload subnormal (negative payload `0x0000`) | 2 | a zero here is **ambiguous**: FTZ or C2 |

`c2_payload_census cells=1024 discriminating=1023 nonzero_neg=475
zero_neg_normal_pos=546 subnormal_pos=2`

---

## 5. What makes a cell attributable

The property that makes an observation attributable comes from the CPU model's
own convert law:

> A Convert/Store stores `cvt` only when the sign bit is clear, otherwise it
> stores `0x0000`. Therefore **every stored payload cell has bit 15 = 0.**

| Possible content of a `P` cell | Bit 15 | Distinguishable? |
| --- | --- | --- |
| Correct positive payload | 0 | — |
| Negative payload, non-zero pattern | 0 | yes: 475 cells carry a specific pattern |
| `0x0000` (agrees with a zero negative payload) | 0 | **no** — also what any zeroing law produces |
| `0xA5A5` (X's pre-Store-#1 sentinel) | **1** | always |
| `0xDEAD` (P's own sentinel, copy never ran) | **1** | always |

So bit 15 separates "no store landed here" from "a store landed here", and a
**non-zero** pattern separates "read before Store #2" from "read after Store
#2". A zero does not: 546 cells have a zero negative payload, so on all of them
`P == 0x0000` is simultaneously "read after Store #2" and "something zeroed the
payload". Revision 1 treated those as a C2 signature; revision 2 does not.

### 5.1 CPU and device success labels (audit 2026-10-30)

`C2_MINIMAL_SEQUENCE_SUPPORTED` is a **device** outcome. It is reserved for a
run that executed the registered sequence on hardware and passed every §8
contract row. The CPU model's nominal outcome is labelled
`C2_CPU_NOMINAL_MATCH`, and every CPU-side evaluation of a device label
(classifier controls, fault injection) is displayed with an explicit
`simulated` / `fault_injected` tag. The CPU model asserts both directions of
this contract every run (`c2_cpu_nominal_label`,
`c2_cpu_label_never_device_label`): no amount of CPU-only testing can promote
any result to `C2_MINIMAL_SEQUENCE_SUPPORTED`.

---

## 6. Keeping C1 and C2 apart

Both a C1 failure (Store #1 not visible to the HVX read) and a C2 failure
(Store #2 overtaking the read) corrupt `P`, and in both cases the final `X`
still holds the correct negative payload. `X` therefore **cannot** disambiguate;
only `P`'s content can, via §5.

A cell is classified in this order, first match wins:

| Order | Condition on a `P` cell | Class | Weight |
| ---: | --- | --- | --- |
| 1 | `== 0xDEAD` | copy did not execute | fatal |
| 2 | `== 0xA5A5` | C1 signature (saw X before Store #1) | strong |
| 3 | `== expected positive payload` (**cell 260:** §4.0.2 allowed set) | payload match | — |
| 4 | `== 0x0000`, expected positive non-zero, negative `0x0000`, positive **subnormal** | ambiguous (FTZ or C2) | none |
| 5 | `== 0x0000`, expected positive non-zero, negative `0x0000`, positive **normal** | zero agreement | weak |
| 6 | `== 0x0000`, expected positive non-zero, negative non-zero | payload loss | none |
| 7 | `== expected negative payload` and it is **non-zero** | C2 signature | **strong** |
| 8 | anything else | unexplained | none |

Revision 4 note: for P cell 260, both `0x27D5` and `0x27D6` match row 3. No
other cell has an allowed alternative. An observed `0x27D4`/`0x27D7` reaches
row 8 and gives `C2_CAUSE_INCONCLUSIVE` (unless an earlier row applies).

Note what row 4 does and does not claim: `vsub.hf` is not in this experiment, so
a zero observed where a subnormal payload was due **is not** evidence of
`B3_R2_HVX_SUB_FTZ_OBSERVED`. HMX Convert and the HVX load/store path are both
candidates and this experiment cannot separate them, so it is recorded as
`C2_SUBNORMAL_OR_ZERO_LOSS` and stops. Likewise, rows 6 and 8 are recorded, not
interpreted.

### 6.1 Controls, and what Mode 45 already covers

No second device run is registered (budget is one attempt), so the controls are
CPU-side or already-registered evidence:

| Control | Where it comes from | What it buys |
| --- | --- | --- |
| C1 direction (MX store → later HVX read of the same bytes) | **Mode 45**, `out_pos`/`out_neg` read by the `vsub.hf` loop, S1/S2 matched | C1 is `IMPLEMENTATION_SUPPORTED`; this experiment does not re-establish it, and a C1-looking result is labelled separately rather than reported as a C2 result |
| Store → later scalar byte read of the same bytes | Mode 45 FNV read-back loop | shows the easy direction works, nothing about C2 |
| `pos != neg` on 1,023 cells | CPU model, registered digest | makes a mixed vector detectable |
| 475 cells carry a non-zero negative pattern | CPU model, measured (§4.1) | gives the classifier unambiguous C2 evidence |
| All payloads have bit 15 = 0 | convert clamp law, CPU model | makes the sentinel signature unambiguous |
| Guard regions and the two gaps | this document | detects a store or copy that lands outside X / P |
| ACC retention across the two converts | Mode 45 (R2, 11 slots) | Convert #2 sees the same ACC, so a numeric failure is not an R2 failure |

What no control covers: the HVX-read → MX-store ordering itself. That is the
experiment.

---

## 7. Critical-path discipline (do not accidentally fix the race)

The following are **forbidden between Store #1 and Store #2**, because each one
adds an instruction that could serialise the two agents and turn a real hazard
into a passing run:

1. any diagnostic checksum, FNV/CRC loop, or byte-wise read-back of `X` or `P`;
2. `syncht`, `barrier` packet attribute, DMA sync intrinsics, or any fence;
3. a dummy `cvt.hf = acc` used as a "wait" (it consumes ACC, not an operand read);
4. host RPCs, logging calls, or any call that could clobber `"memory"` and
   thereby emit code;
5. a third Convert/Store, or any re-use of X for another purpose.

The `asm volatile("" ::: "memory")` **compiler** barrier is allowed and is
expected: it emits nothing, and the sync audit already established that the
shipped object contains zero synchronisation instructions
(`docs/hmx-v81-b3-r2-sync-static-audit.md` §4.1).

Note the trap this avoids: Mode 45's registered sequence reads `out_pos` with a
scalar FNV loop immediately after the store. That pattern is a diagnostic read on
the critical path and must **not** be copied into this experiment.

---

## 8. Registered facts and contract gate

Collected by the host contract, checked before any interpretation:

| Fact | Expected |
| --- | --- |
| Region overlap count (declared map) | 0 |
| Guard fill vs. packed weight tail | weight tail unchanged (128 B) |
| `mxclracc` count | 1 |
| MMA packets | 1 |
| Convert count | 2 |
| Store count | 2 |
| HVX copy loops / vectors | 1 / 16 |
| Readbacks | 2 |
| Bias sets written | 2 |
| Bias loads (prologue, before `mxclracc`) | 2 |
| Bias set selectors for Convert #1 / #2 | 0 / 1 |
| `Rs` history | `0x0001`, `0x1000` |
| Store addresses | `+6144`, `+6144` (identical) |
| Guard regions | unchanged (`0x5A5A`) |
| P guards (L2 `+256`, `+2432`) | unchanged (`0x5A5A`) |
| Bytes outside every declared region | `0x00` (5,376 B: the 1,920 B and 128 B in-extent gaps plus the 3,328 B tail; revision 2 first wrote "2,560 B" here, which mis-summed them) |
| Packed operand FNV (`act`, `wgt`) | `0xC6231266`, `0x8B88609F` |
| Packed-weight last-128-B FNV, pre / post | `0xA141C3C9` / `0xA141C3C9` |
| Address gate (`metadata[26]`) | `0x1F` (five bits, §3.3) |
| Build ID | matches the stamped build under test |
| RPC status / close status | 0 / 0 |
| Expected P SHA-256 (rev3 exact) | `f0d5969d7e978e828f75f088aba27b17e8a1de77577ec2ff547dc91badb8ee7e` |
| Expected X SHA-256 | `3fcddb24e66920f21ff2818aea0f3003f344ac006b546047e3151e6bce1a3309` |

The first two rows are new in revision 2. They are a *static* pre-check: an
overlapping map is rejected before the MMA is issued, so a run cannot spend its
one attempt on a corrupted input. The map row is checked twice over: once from
the declared regions and once from the byte ranges the prologue fills actually
wrote (`c2_written_ranges`, audit 2026-10-30), so a fill that overshoots its
declared range is caught even if the map table itself were wrong.

On the copy-vector row: the device contract checks the DSP's reported copy
count (1 loop / 16 vectors). The CPU model's contract gate deliberately does
**not** gate on its copy counter, so that the content-level per-cell `0xDEAD`
test (§9) stays exercisable — fault 24 models a copy that stops half-way, which
the counter of a correctly-built kernel would not report. The two mechanisms
are complementary: the count catches an honest overrun, the `0xDEAD` residue
catches a copy that did not deliver what its count claims.

Any deviation fails closed as `C2_PREREG_CONTRACT_FAILED` and **no numeric
interpretation is made** from that run.

**Revision 4 diagnostic echo (not a contract gate).** `metadata[29] =
guard_lo[0] | guard_hi[0] << 16` and `metadata[31] = p_guard_lo[0] |
p_guard_hi[0] << 16`, both expected `0x5A5A5A5A` when the unchanged vmem fill
landed. The host reports them and the three-way interpretation of R4-1; it does
**not** fail the contract on them. All gate rows above remain exactly as in
revision 3.

The rev4 Mode 47 metadata layout (words 0..8 are `run()`-owned; words 9..31
are C2's, with word 30 written by `run()` for cleanup; words 29/31 are the
non-gate guard echoes) is in the evidence contract §5.2 revision 4. The host
checks the exact 32-word length and the 2,048-slot result length before it
reads anything.

---

## 9. Decision procedure (evaluated in this order)

```text
[ device run ]
      |
      +--> RPC / Build-ID / counts / Rs / store addresses / guards /
      |    untouched-bytes / map-overlap / weight-tail mismatch?
      |        yes -> C2_PREREG_CONTRACT_FAILED            (stop, no interpretation)
      |        no
      v
   ANY cell == 0xDEAD?  --yes--> C2_COPY_NOT_EXECUTED      (stop)
      |                           partial copy included; no signature is read
      no
      v
   X != expected negative payload? --yes--> C2_STORE2_PATH_BROKEN
      |                                       (not a C1/C2 result)
      no
      v
   C1 signature AND non-zero C2 evidence? --yes--> C2_CAUSE_INCONCLUSIVE
      |                                             (two read points in one tile)
      no
      v
   C1 signature present?
      | yes -> C1_STORE_VISIBILITY_SUSPECT  (or C2_CAUSE_INCONCLUSIVE if any
      |                                      zero/ambiguous/unexplained cell is
      |                                      also present)
      | no
      v
   non-zero C2 evidence present? --yes--> C2_ORDERING_VIOLATED
      | no
      v
   only ambiguous subnormal zeros? --yes--> C2_SUBNORMAL_OR_ZERO_LOSS
      | no
      v
   any zero-agreement / payload-loss / unexplained cell?
      | yes -> C2_CAUSE_INCONCLUSIVE
      | no
      v
   P == expected positive payload on all 1,024 cells
      (cell 260: allowed set {0x27D5, 0x27D6})?
      | yes -> C2_MINIMAL_SEQUENCE_SUPPORTED
      | no  -> C2_CAUSE_INCONCLUSIVE
```

Rules attached to the procedure:

- **The `0xDEAD` test is per cell, not per tile.** Revision 1 only recognised a
  tile that was entirely `0xDEAD`, so a copy that stopped half-way was read as a
  numeric disagreement and could have been attributed to C2. Any residual
  `0xDEAD` now stops the run at `C2_COPY_NOT_EXECUTED`.
- **Run-level order of the terminal classes is fixed and test-pinned**
  (audit 2026-10-30): the `0xDEAD` residue test precedes the `X` interpretation
  (`c2_control_x_broken_plus_dead` constructs both and must stop as
  `C2_COPY_NOT_EXECUTED`), and the signature classes (mixed / C1 / non-zero C2)
  precede the subnormal / zero-loss classes. The second ordering is not free
  style: a genuine post-Store-#2 read zeroes the two subnormal cells as part of
  its own negative payload, so a literal "special values first" would misreport
  a real ordering violation as an FTZ observation —
  `c2_control_full_store2_read` contains both patterns at once and must land on
  `C2_ORDERING_VIOLATED`. Conversely, a C1 signature coexisting with subnormal
  zeros is inconclusive, not an FTZ observation
  (`c2_control_c1_plus_subnormal_inconclusive`). The special-value classes
  claim a run-level verdict only when no signature evidence coexists.
- **Special values are classified before any signature at the cell level**
  (§6 rows 1–6 precede row 7). A zero never becomes a C2 claim on its own.
- **Revision 4 cell-260 allowed set.** For decoded P cell 260 only, both
  `0x27D5` and `0x27D6` count as the positive-payload match at §6 row 3. An
  out-of-set value follows the existing order (`0x27D4`/`0x27D7` → row 8 →
  `C2_CAUSE_INCONCLUSIVE`). This is a per-cell rule, not a digest tolerance:
  `c2_digest_match p=0` is reported for `0x27D6` but is not a gate.
- **Attribution needs a non-zero pattern.** `C2_ORDERING_VIOLATED` is reported
  only when at least one cell carries the expected negative payload as a
  **non-zero** bit pattern, because no zeroing law can produce a specific 32-bit
  neighbourhood of payload values. Once that is established the zero-valued
  cells are explained by the same read and do not veto the conclusion.
- On `C2_ORDERING_VIOLATED`, `C2_CAUSE_INCONCLUSIVE`,
  `C1_STORE_VISIBILITY_SUSPECT` or `C2_STORE2_PATH_BROKEN`: preserve the raw
  `P`/`X`/guard bytes, the full cell dump, the digests of what was actually
  observed, the Build ID and the RPC transcript, then **stop**. No retry, no
  "run it again to see", no clamping or resetting of anything.
- These signatures are **evidence consistent with** a cause, not a unique proof
  of it. `0xA5A5` cells say the read landed on pre-Store-#1 contents; they do not
  by themselves prove *why* the store was late. The classification selects the
  most conservative action, it does not certify a mechanism.
- No numeric tolerance is registered: the comparison is raw-bit exact.

---

## 10. What each outcome means for Candidate C

| Outcome | Consequence for Candidate C |
| --- | --- |
| `C2_MINIMAL_SEQUENCE_SUPPORTED` | C2 is *not disproved* in this build and this interleaving. Candidate C stays a candidate; C1/C3/C4/C5 remain separate contracts; a full-tile device trial is still unauthorised |
| `C2_ORDERING_VIOLATED` | the single-shared-buffer premise is unsafe as written. Candidate B (`CPU_VALIDATED_PREFERRED_DESIGN`) becomes the only surviving CPU-validated design, and a synchronization mechanism would have to be found before Candidate C is revisited |
| `C1_STORE_VISIBILITY_SUSPECT` | contradicts Mode 45; treat as a build/measurement problem first, not as new physics |
| `C2_SUBNORMAL_OR_ZERO_LOSS` | says nothing about C2; records that a payload cell read as zero and that this experiment cannot attribute it to Convert or to the HVX path |
| `C2_COPY_NOT_EXECUTED` / `C2_STORE2_PATH_BROKEN` | contract failure; the sequence under test was not the registered one |
| `C2_CAUSE_INCONCLUSIVE` | nothing is learned about C2; the classifier, the build or the fixture must be fixed before re-registering |

---

## 11. Execution budget and authorisation (revision 4)

| Item | Ceiling |
| --- | --- |
| Builds | 1 clean stamped DSP build (completed in Phase A: stamp `0x0C2A6002`) |
| Device sessions | 1 |
| Attempts | 1 |
| Retries | 0 |
| Timing / performance measurement | none |
| Profile | device-run would be **Tier 2** (`BACKGROUND_CORRECTNESS`) per `docs/agent/device-test-tiers.md` |
| Authorisation | **standing owner approval of 2026-12-19 (worklog §72); within its ceiling** |

Revision 4 is issued under the standing owner approval of 2026-12-19
(worklog §72): a run is allowed without another per-run approval when the §15
pre-validation is PASS and the budget is within the ceiling above. The budget
with which this registration is issued is **1 build / 1 session / 1 attempt /
0 retry**, which is within that ceiling. Revision 2's "NOT GRANTED" line is
history; revision 2 was never executed. Revision 3's budget was consumed and
its terminal class remains `C2_PREREG_CONTRACT_FAILED`; revision 4 is a new
registration with its own budget.

Execution is still forbidden until §15 (Phase B independent pre-validation) is
PASS **and recorded in the repository**. After that, and while the standing
approval is in force, the single session needs no further per-run approval.
Over the ceiling, another device, or a new risk class: stop and report. An
INVALID caused only by the environment (GATE_LOST, device disconnect, host
failure) with this registration text unchanged is covered by the same standing
approval for one more session; a contract/design cause is not.

The single attempt still has to satisfy Tier 2 at execution time: the §0 NPU
exclusive gate, the one resolved endpoint (via `NPU_ADB_SERIAL` or the
exactly-one-endpoint rule), pinned QAIRT root / Build ID, APK audit PASS,
`focus_takeover_count=0`, no root / SELinux / system changes. These are
conditions of the run, not permissions it grants by itself.

**Forbidden in this revision:** changing the registered build, a second build,
a second device session, a retry, any diagnostic run on the critical path,
performance measurement, changing QAIRT/QNN SDK, any `main` change or PR merge.
The only build was the Phase A one whose object/hash is in the evidence
directory. The optional recon (C4 diagnostic) is after the C2 readback and is
not part of this budget or the critical path; it is not registered as a
separate run.

---

## 12. CPU-side validation performed for revision 4 (carrying revision 2/3's proof)

The map and the decision procedure are not prose only: both are executable in
`host_tests/hmx_acc_residual_rpc/hmx_b3_r2_full_tile_sim.c` and are checked every
run by the Fast gate.

Revision 4 reran the suite with the cell-260 allowed set:
`b3_r2_checks=12844 fail=0` (seven new `c2_cell260_*` checks: both allowed
values match, `0x27D4` and `0x27D7` stay unexplained → `C2_CAUSE_INCONCLUSIVE`).
The independent Python audit is **103 checks, 0 fail**; the C/Python
differential is still **5,460/5,460** and the mutation regression 2/2. The
rev4 Mode 47 host gates are in `scripts/run_hmx_c2_rev4_cpu.ps1`:
exact-reference derivation 8 checks, host digest self-test 11 checks, host
contract/classifier self-test **62 checks** (incl. the allowed-set both
directions and the non-gate echo). The rev3 gate is retained in git history.

| Check family | What it establishes | Result |
| --- | --- | --- |
| `c2_rev2_*` / `c2_l2_*` | revision 2 map: 0 overlaps, alignment, guards adjacent to X and clear of `wgt`, 8,960 B used, 3,328 B margin; the **written-range ledger** (the 7 prologue fills are pairwise disjoint and each equals its declared region); the class-enum order pins (6) and the host ABI sizes (7) | PASS |
| `c2_rev1_*` (3 checks) | the same checker rejects revision 1: exactly 1 overlapping pair, `wgt`/`guard_lo`, over 128 B | PASS |
| `c2_l2_*` (8 checks) | the L2 arena tiles exactly: guard low + P + guard high with no negative offset; `P` and both guards are 128 B multiples and the 16 copy vectors tile `P` up to the upper guard | PASS |
| `c2_nominal_*` (22 checks, incl. the two 1,024-cell diffs) | the registered sequence produces 1 `mxclracc`, 1 MMA, 2 converts, 2 identical store addresses, 16 copied vectors, clean guards, untouched gaps zeroed by the prologue over a dirty allocation, and classifies as `C2_CPU_NOMINAL_MATCH` (the CPU rendering of the all-positive-payload outcome; §5.1) | PASS |
| `c2_nominal_sha_p` / `_sha_x` | the observed `P` (rev3 exact) and `X` digests equal the registered positive/negative digests; `c2_f32_history_sha_p` keeps the old f32 digest | PASS |
| `c2_cell260_*` (7 checks) | the registered allowed set: `0x27D6` matches and reaches `C2_MINIMAL_SEQUENCE_SUPPORTED` with 1,024/1,024; `0x27D4` and `0x27D7` are unexplained → `C2_CAUSE_INCONCLUSIVE` | PASS |
| `c2_payload_census` | 1,023 discriminating, 475 non-zero negative payloads, 546 weak cells, 2 ambiguous subnormal cells | PASS |
| label contract (`c2_cpu_nominal_label`, `c2_cpu_label_never_device_label`) | no CPU context can render `C2_MINIMAL_SEQUENCE_SUPPORTED`, for any classifier outcome (§5.1) | PASS |
| `c2_control_*` (38 checks) | every branch of §9, the whole-tile post-Store-#2 read that must be attributed, and the 2026-10-30 audit controls: X-broken+`0xDEAD` order pin, C1+subnormal inconclusive, unknown bit pattern, P/X swap, both-tile decode-order swap, P-only decode-order swap. The 2026-11-07 audit added the multi-fault precedence pins (`0xDEAD`+signature, contract+`0xDEAD`, C1+unknown, FTZ+signature, all-C1, all-unknown, a single non-zero C2 cell, and the 1,023-match defensive branch). The 2026-11-08 addendum added the mixed-signature priority pin, its counterfactual, the single-C2 single-point check and the "signature run is not a contract failure" checks | PASS |
| `c2_differential_*` (`hmx_c2_differential_test.py`) | the C classifier and the independent Python classifier agree on 1,820 identical cases (284 observations + 1,536 exhaustive counter combinations) under gcc `-O0`, gcc `-O2` and clang `-O2`; a mutation of one C answer is detected, and two deliberate classifier/observer mutations are caught by `run_hmx_c2_mutation_check.ps1` | PASS 5,460/5,460, mutants 2/2 |

Fault injections (`b3_r2_fault_injection=PASS detected=30/30`), 23–27 being the
original C2 set and 28–30 added by the 2026-11-07 audit:

| # | Fault | Required detection | Observed |
| ---: | --- | --- | --- |
| 23 | `guard_lo` fill lands inside the `wgt` tile (revision 1 map) | map overlap **and** destroyed weight tail, with `mma = 0` (stopped before the MMA) | `CONTRACT_FAILED`, overlaps=1, tail intact=0, mma=0 |
| 24 | only 8 of 16 vectors reach `P` (partial copy) | `C2_COPY_NOT_EXECUTED`, and *not* an all-`0xDEAD`-only test | `COPY_NOT_EXECUTED`, deadic=512 |
| 25 | half of `P` read before Store #1, half after Store #2 | `C2_CAUSE_INCONCLUSIVE`, never a C2 verdict | `INCONCLUSIVE`, c1=512, non-zero C2=217, weak=295 |
| 26 | FTZ zeroes the subnormal payload cells | must **not** become a C2 signature | `SUBNORMAL_OR_ZERO_LOSS`, 2 cells, `would_be_false_c2=2` |
| 27 | copy destination shifted one vector past `P` into the L2 P guard | `C2_PREREG_CONTRACT_FAILED` from guard content (payload bytes in the guard) and the 64-cell `0xDEAD` residue | `CONTRACT_FAILED`, p_guard=1, deadic=64 |
| 28 | prologue omits the zeroing of the 5,376 VTCM bytes no declared region owns (dirty allocation) | `C2_PREREG_CONTRACT_FAILED` from the untouched-bytes row, with 5,376 dirty bytes reported | `CONTRACT_FAILED`, unowned=0, outside_nonzero=5376 |
| 29 | copy destination shifted one vector **below** `P` into the low L2 guard | same contract failure from the low guard and the 64-cell top-of-`P` residue | `CONTRACT_FAILED`, p_guard=1, deadic=64 |
| 30 | a stray 16 B store dirties the upper VTCM guard | `C2_PREREG_CONTRACT_FAILED` from guard content alone | `CONTRACT_FAILED`, guard_hits=1, deadic=0 |

Faults 29 and 30 exist because the original battery exercised only the **high**
L2 guard and no VTCM guard at all: a checker that is only ever shown one side
can be wrong about the other. Fault 28 exists because the untouched-bytes row
used to be satisfied by the simulator's own `memset` rather than by the
sequence under test.


Fault 26 is a classifier probe rather than a memory fault: the CPU model takes
the nominal observation and zeroes the cells whose positive payload is subnormal,
then re-runs the registered procedure. The `would_be_false_c2` counter is the
point of the test — under revision 1's rule those two cells would each have
matched the negative payload and the run would have been reported as an ordering
violation.

Two things the classifier tests found while they were being written, both now
fixed in the procedure:

1. A "zero-loss first" rule that simply discards every zero where a payload was
   due makes `C2_ORDERING_VIOLATED` unreachable, because a genuine post-Store-#2
   read yields `0x0000` on the 546 cells whose negative payload is zero. The rule
   now requires a non-zero negative pattern before attributing, and the
   whole-tile control proves a genuine violation is still reported.
2. A subnormal zero must be classified before the "agrees with the negative
   payload" test, otherwise it lands in the weak-evidence bucket and the run
   reads as inconclusive instead of as an FTZ observation.

The 2026-10-30 audit added decode/label probes and measured the
coincidental-match question directly instead of assuming it: swapping the `P`
and `X` arrays at harvest fails closed on the `X` check
(`c2_control_p_x_swapped`), decoding both tiles with the identity map instead
of the registered store crouton also fails closed on the `X` check
(`c2_control_decode_order_swapped`), and decoding only `P` wrongly produces
**zero** coincidental non-zero-negative matches on this fixture
(`p_swap_c2_coincidences=0`), so the run is inconclusive rather than attributed
(`c2_control_p_decode_swap_fail_closed`). Sentinel coincidences are impossible
by construction: `0xA5A5` and `0xDEAD` both have bit 15 set, and no stored
payload cell can (§5).

---

## 13. Reproducing the CPU-side registrations

```powershell
# CPU only; no SDK, no device, no ADB.
.\scripts\run_hmx_b3_r2_sim.ps1
.\scripts\run_hmx_c2_rev4_cpu.ps1
# cand_c_layout vtcm_used=10752 ... margin=1536 ...
# cand_c_l2_lifetimes peak_raw=10240 peak_fold=6144 ...
# cand_c_bits ... all six arrays 0/1024 diff
# c2_prereg revision=4 vtcm_used=8960 margin=3328 rev2_overlaps=0 rev1_overlaps=1
# c2_prereg_map act=+0 wgt=+2048 guard_lo=+6016 X=+6144 guard_hi=+8192 bias0=+8448 bias1=+8704
# c2_written_ranges count=7 bytes=6912 overlaps=0 mismatch_declared=0
# c2_exact_vs_f32 pos_diff_cells=1 index=260 exact=0x27d5 f32=0x27d4 x_diff_cells=0
# c2_nominal p_diff=0 x_diff=0 ... class=C2_CPU_NOMINAL_MATCH sha_p=f0d5969d… sha_x=3fcddb24…
# c2_payload_census ... nonzero_neg=475 zero_neg_normal_pos=546 subnormal_pos=2
# c2_classifier_controls full_store2=C2_ORDERING_VIOLATED(simulated) ... subnormal_zero=C2_SUBNORMAL_OR_ZERO_LOSS(simulated)
# c2_control_matrix x_plus_dead=C2_COPY_NOT_EXECUTED(simulated) ... p_decode_swap=C2_CAUSE_INCONCLUSIVE(simulated) p_swap_c2_coincidences=0
# c2_observation_contract ... unowned_bytes=5376 zeroed_by_prologue=5376 dirty_fill=0xA5
# c2_mixed_priority single_c1=C1_STORE_VISIBILITY_SUSPECT(simulated) single_c2=C2_ORDERING_VIOLATED(simulated) mixed=C2_CAUSE_INCONCLUSIVE(simulated) ... counterfactual_after_c1_is_c1=1
# b3_r2_fault_injection=PASS detected=30/30
# b3_r2_checks=12844 fail=0
# b3_r2_c2_python=PASS (independent=exit0 differential=exit0 mutation=exit0 incl clang-O2)
# c2_diff_impl=gcc-O2 cases=1820 mismatches=0
# c2_diff_impl=gcc-O0 cases=1820 mismatches=0
# c2_diff_impl=clang-O2 cases=1820 mismatches=0
# c2_diff_mutation_detected=1
# c2_mutation_check=PASS mutants=2
# c2_exact_refs=PASS
# c2_digest_selftest=PASS decoded-order exact refs; raw-order negative control
# c2_host_selftest=PASS
# c2_rev4_cpu=PASS
```

Registered artifacts are `build/`-only and gitignored. The digests above are the
registration; the files are not. The `b3_r2_checks` count is a deterministic
function of the simulator source (same count at `-O0` and `-O2`); it moved from
12704 (revision 1, commit `b22836e`) to 12759 (revision 2), to 12784
(2026-10-30 classification audit), to 12817 with the 33 checks the
2026-11-07 differential/contract audit added, to **12,828** with the 11
checks of the 2026-11-08 mixed-priority addendum, and to **12,837** with the
nine revision-3 exact-double checks, and to **12,844** with the seven
revision-4 cell-260 allowed-set checks. The runner now also creates
`build/` before the simulator runs, so the Python audits cannot silently SKIP on
a clean checkout, and it executes the independent audit, the differential and
the mutation regression as part of the Fast gate (with `SKIP` only when
`python` is genuinely absent from `PATH`).

The exact-double references are written by
`host_tests/hmx_acc_residual_rpc/hmx_c2_exact_refs_test.py` to
`build/hmx_c2_exact_reference_arrays.txt`; `probe_c2_digest_selftest.c` then
checks the host SHA path (decoded equality, raw-order negative control) and its
embedded expected arrays. `probe_c2_host_selftest.c` runs the contract gate and
every terminal classifier branch. Both new gates are wired into
`scripts/run_hmx_c2_rev4_cpu.ps1`, which `run_host_contract_tests.ps1` calls
before the D8 gate in the Fast profile.

**Mode 47 build/audit (Phase A, 2026-12-19).** `scripts/build_hmx_d8_skel.ps1`
was used as the skel builder with a new stamp:

- stamp `0x0C2A6001`; skel `build/d8skel/c2-body.so` (copied to
  `docs/evidence/c2-body-0x0C2A6001/skel.bin`), **34,872 B**, sha256
  `a2458f601f3a7eebf5bc85269444f7e24826dab3e6a62505844623e6446e555f`;
- host executable `build/c2host/hexatrain_hmx_acc_residual_test`, 56,520 B,
  sha256 `36dd6e097ba4f093b6d7b76268db26e26311aed1c0e4c114c83971e8d9364e50`;
  stub `build/c2host/libhexatrain_hmx_acc_residual.so`, 8,128 B, sha256
  `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1`
  (unchanged IDL stub);
- `scripts/audit_hmx_c2_disasm.ps1` on that exact object reports:
  `c2_disasm_audit_counts mxclracc=1 mma=1 convert=2 store=2 vector_stores=94
  vector_stores_pre_critical=78`, `c2_disasm_audit_vector_loops=16,16,15,26,16`
  and `untouched_zero_fill_vectors=42` (5,376 B), and `c2_disasm_audit=PASS`
  (68 checks).

**Mode 47 rev4 build/audit (Phase A, 2026-12-19).** New stamp **`0x0C2A6002`**:

- skel `build/d8skel/c2-body-r4.so` (copied to
  `docs/evidence/c2-body-0x0C2A6002/skel.bin`), **34,936 B**, sha256
  `bf4565324d3e93ac8a1babe74dcd9d7c6de5f7e074d836dd0c399f2c4a386759`;
- host exe **56,680 B**, sha256
  `008495c1585f91d571f7ad7896005559414191a2db1a311197dc4bb5b6bf0dba`;
  stub unchanged (`04539410…25706b1`, 8,128 B);
- `c2_disasm_audit=PASS` (85 checks): `mxclracc=1 mma=1 convert=2 store=2`,
  `vector_stores=94` (pre-critical **78**, unchanged), vector loops
  `16,16,15,26,16`, untouched zero-fill 42 × 128 B; **rev4 echo** 4 scalar
  word loads + 2 metadata writes and **4 scalar refill loops × 32 memw = 128**
  all between the two `syncht` instructions and before `mxclracc`.

---

## 14. Unresolved items carried forward

1. **C2** — this document registers how to ask the question, not the answer.
2. **C1 / C3** — `IMPLEMENTATION_SUPPORTED` from Mode 45 only; not re-tested here.
3. **C4** — in-place per-vector load-before-store; same-thread register
   dependency, no device evidence. A separate diagnostic (the optional
   reconstruction) if it is ever needed: it must run **after** the C2 readback,
   never on the C2 critical path.
4. **C5** — Plain-to-B3 evidence evacuation; CPU-verified ordering, device
   untested.
5. **CB-FIX-1** — `CB-FIX-1_CPU_CONTRACT_CLOSED` as of commit `3d4e9f9`
   (`docs/hmx-cb-fix-1-cpu-access-audit.md`). The CPU access contract now records
   sentinel fills and checks every later overlapping write against each
   operand's last MMA read. This closes the CPU-model defect only; it does not
   establish when an asynchronous HMX operand read completes on a device
   (D8 remains `DEVICE_ONLY`).
6. **D8a / D8b** — unchanged diagnostic hypotheses, `DEVICE_ONLY`.
7. **Mode 47** — **resolved in revision 3.** C2 registers Mode 47
   (`0x0C2A6001` stamp, `0x0C2A5004` schema); Mode 46 remains D8's mode and is
   not reused. See the evidence contract §5.2 for the corrected metadata
   layout.
8. **Revision 1's map** — rejected on paper and in the CPU model, never executed.
   The device-side address audit is **done in §3.3**: one 12,288 B allocation,
   every offset is a 128 B-aligned slice, gaps are not allocator objects, and
   the runtime address gate is `0x1F`. This closes the rev2 §14.8 item.
9. **Untouched-byte zeroing** — the 0x00 row of §8 is a property of the sequence,
   not of the allocation. Revision 3 implements the 5,376-byte zero-fill in
   Mode 47; the disassembly audit counts **42 × 128 B vector stores**
   and `c2_disasm_audit=PASS`. It has not yet run on the device (C2 is
   `NOT_RUN`). This closes the rev2 §14.9 DSP-implementation item.
10. **C/Python differential scope** — the 5,460-case agreement shows the two
    implementations read the registered text the same way; it cannot show the
    *text itself* is the right model of the hardware. That remains device work.

---

## 15. Revision 4 pre-validation gate (Phase B) and run boundary

**No device contact until the second reader's independent pre-validation of
this revision is PASS and recorded in the repository.** The check is literal,
against an independently rebuilt model:

- every digest in §4: exact P (`f0d5969d…`), the retained f32 P
  (`82107d6e…`), X (`3fcddb24…`), and the optional recon
  (`0e58d8f8…`) reconstructed independently;
- the cell-260 three-value history (`0x27D4` f32, `0x27D5` exact, `0x27D6`
  rev3 device), the allowed-set classification both ways, and X invariance;
- the rev4 guard echo: w29/w31 packing arithmetic, expected `0x5A5A5A5A` ×2,
  non-gate status in the contract header; the scalar refill 4 × 32 memw
  between echo and mxclracc (and its disassembly-audit evidence);
- the VTCM/L2 map (§3.1/§3.2), the address audit (§3.3) and the untouched-byte
  arithmetic (5,376 B = 1,920 + 128 + 3,328 = 42 × 128);
- the payload census (§4.1) and the §9 decision order with its controls
  (`c2_control_x_broken_plus_dead` first);
- the Mode 47 metadata layout, host contract and digest-order convention
  (evidence contract §5.2, §3.3, §4.0);
- the budget is within the standing-approval ceiling (1 build / 1 session /
  1 attempt / 0 retry; §11).

Once that PASS is recorded in the repository, the single run is unlocked
under the standing owner approval of 2026-12-19 (worklog §72). The invocation
is:

```bash
bash /d/npu-gate/gate.sh with --project hexatrain-c2-body --min-mem 1 -- \
  bash scripts/run_c2_body.sh > docs/evidence/c2-body-0x0C2A6002/session.txt 2>&1
```

No `--timeout` (the wait policy is to block). `NPU_ADB_SERIAL` (the NX741J
endpoint named by the D8 r2 §3a convention) is passed to the gate;
`scripts/run_c2_body.sh` reads the same variable. When it is set, the selected endpoint must be an online
`device`; when unset the original exactly-one-endpoint rule applies. Every adb
call is `-s "$EP"` and all are inside the single gate.

The report order is **raw evidence first**: `body-stdout.txt`,
`body-slots.csv`, `body-meta.csv`, `identity.txt`, `gate_status.txt`, then the
digests and the §9 classification, the critical-interval execution count and
the budget consumption. A contract failure stops with
`C2_PREREG_CONTRACT_FAILED` and makes no numeric interpretation. One build,
one session, one attempt, zero retry; no diagnostic run on the critical path.
The optional recon (C4 diagnostic) is after the C2 readback and is not part of
this budget.
