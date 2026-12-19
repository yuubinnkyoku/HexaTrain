# Candidate C — C2 Device Experiment: Evidence Contract and Audit Record

Status: **AUDIT RECORD, CPU-ONLY — revision 4**, 2026-12-19 (first issued
2026-10-30, extended 2026-11-07). Companion to
`docs/hmx-v81-cand-c-c2-device-prereg.md` (revision 4). This record does not
authorise a run by itself: prereg §15 (Phase B) must be PASS and recorded, and
the standing owner approval (worklog §72) must cover the budget. **No device
has been touched for this revision.** Revision 2's design and audit text is
retained below as history; the revision-3 changes are retained and the
revision-4 changes below override them where they differ.

### Revision 3 change record (2026-12-19)

1. **Mode 47**, q = 6, schema `0x0C2A5004`; Mode 46 is D8's. The old
   "Mode 46 metadata reservation" is superseded.
2. **Metadata ownership**: the shared `run()` owns words 0..8; C2 owns words
   9..31 (word 30 is written by `run()` for cleanup). The revision-3 layout
   is the table in §5.2; it uses packed counts, the expected FNVs/guards and
   an address gate, all defined in `hmx_c2_contract.h`.
3. **Readback order** is fixed in prereg §4.0: results 0..1023 = P, 1024..2047
   = X, both already in **decoded** cell order `s*32+o`; the host hashes the
   returned u16 values directly and never reorders them. This supersedes the
   revision-2 "raw pair-interleaved on the wire, host decodes once" proposal.
   The raw-order digests are kept as negative controls for the host digest
   self-test.
4. **Exact-double P** is the device expectation (`f0d5969d…`); the f32
   `82107d6e…` is retained as CPU-model history (one changed cell, 260). X is
   unchanged. The full table is in prereg §4/§4.0.1.
5. The DSP sequence, disassembly audit plan and host contract are implemented
   for Mode 47 and reduced to code; §4/§5/§6 retain the requirement text and
   point to the rev3 object/evidence in `docs/evidence/c2-body-0x0C2A6001/`.

### Revision 4 change record (2026-12-19)

1. **Guard landing echo + scalar refill.** After the unchanged rev3 vmem fill
   group and its `syncht`, Mode 47 reads the four guard word0 values and stores
   `w29 = guard_lo[0] | guard_hi[0]<<16` and `w31 = p_guard_lo[0] |
   p_guard_hi[0]<<16`. Expected `0x5A5A5A5A` both. **These are diagnostic
   echoes and NOT contract gates.** Then 4 scalar loops × 32 `memw` re-fill
   the four guard regions with `0x5A5A5A5A`, followed by `syncht` and the
   unchanged critical interval. The rev3 vmem fill group is unchanged.
2. **Cell-260 allowed set.** The §9 classifier's positive-payload comparison
   accepts, at decoded P[260] only, `0x27D5` or `0x27D6` (prereg §4.0.2).
   Expected P digest remains `f0d5969d…` and `c2_digest_match p` remains a
   reported digest comparison, not a gate. Every other cell is unchanged.
3. **Identity.** Mode 47/q=6 unchanged; schema `0x0C2A5005`; stamp
   `0x0C2A6002`; rev4 evidence is in `docs/evidence/c2-body-0x0C2A6002/`.

Sections:

1. [Digest inventory (9 claimed, 8 named, 7 distinct values)](#1)
2. [Payload census, independently recounted](#2)
3. [Independent classifier verification](#3) — incl. the machine C/Python
   differential (3.1)
4. [DSP-side evidence contract (revision 4 — implemented)](#4)
5. [Host-side evidence contract and the `sequence<long>` ABI](#5)
6. [Disassembly audit (implemented for Mode 47)](#6)
7. [Final three-design comparison (research)](#7)
8. [What remains unproven](#8)

---

## 1. Digest inventory

The C2 pre-registration (§4) mentions nine digests: three in its own table
plus "the six frozen streaming digests". Counted properly there are **8 named
digests, 7 distinct SHA-256 values**, because the pre-registration's third row
(the optional diagnostic recon) **is** one of the six streaming digests, and
because two streaming digests share one value by design. The pre-registration
has been corrected to say so.

Revision 3 adds one named digest: the exact-double P (`c2_exact_plain_pos_bits`,
`f0d5969d…`), making the current inventory **9 named / 8 distinct** values.
The old f32 P digest remains row 7 as CPU-model history, not as a device
expectation. Revision 4 keeps the exact digest unchanged and registers the
per-cell P[260] allowed set `{0x27D5, 0x27D6}` (prereg §4.0.2); a `0x27D6`
observation has a different digest and is classified by per-cell comparison,
not by digest equality.

| # | Report key | Target array | Bytes | Serialisation | SHA-256 | First registered | Changed 2026-10-30 | Independent verification |
| --: | --- | --- | ---: | --- | --- | --- | --- | --- |
| 1 | `b3_r2_sha256_input_truth` | G8 fixture input truth, X then W | 16,384 | f64 LE, X then W | `49b0c69c…f236d0` | `969e26e` | no | dump re-hash (`hmx_c2_independent_classifier_test.py`) |
| 2 | `b3_r2_sha256_oracle_double` | FP64 oracle output | 8,192 | f64 LE | `5f61ff94…ada02c0` | `969e26e` | no | C-run assert only (not in the dump) |
| 3 | `b3_r2_sha256_operands_deploy` | deployed operand condition (ahi, alo, whi, wlo, a_plain, w_plain) | 12,288 | u16 LE | `e5193d99…1f0d47a3` | `969e26e` | no | dump re-hash |
| 4 | `b3_r2_sha256_plain_expected_bits` | Plain subcase recon (= prereg §4 row 3, the optional diagnostic recon) | 2,048 | u16 LE, decoded cell order `s*32+o` | `0e58d8f8…8e9336bb` | `969e26e` | no | dump re-hash |
| 5 | `b3_r2_sha256_b3_expected_bits` | B3 subcase recon | 2,048 | u16 LE, decoded cell order | `687509a2…84e030939` | `969e26e` | no | dump re-hash |
| 6 | `b3_r2_sha256_operands_fp32` | FP32-derived operand condition | 12,288 | u16 LE | `e5193d99…1f0d47a3` (**equals #3 by design**: `RN16(FP32)` reproduces the deployed operands bit-for-bit on this fixture — the measured "FP32 rounding is a no-op" result) | `969e26e` | no | C-run assert of the equality |
| 7 | `cand_c_sha_plain_pos_bits` | Plain subcase positive raw bits — rev2 f32 CPU-model history (no longer the device expectation) | 2,048 | u16 LE, decoded cell order | `82107d6e…0f76ffb8` | `4648a0d` | no | dump re-hash **and** full independent re-derivation from the pinned operands (float32 accumulation + RN16 convert law re-implemented in Python) |
| 8 | `cand_c_sha_plain_neg_bits` | Plain subcase negative raw bits (= prereg §4 row 2, the C2 expected `X` final) | 2,048 | u16 LE, decoded cell order | `3fcddb24…6bce1a3309` | `4648a0d` | no | idem |
| 9 | `c2_exact_plain_pos_bits` | Plain subcase positive raw bits — **rev3 device expectation (exact-double)** | 2,048 | u16 LE, decoded cell order | `f0d5969d…b8ee7e` | rev 3, 2026-12-19 | new | independent exact-double re-derivation; differs from row 7 at cell 260 only (0x27D4 → 0x27D5) |

Not counted as separate digests: `c2_nominal_sha_p` / `c2_nominal_sha_x` are
recomputations of rows 7/8 by the C2 model, and the `# sha256_*` header lines
inside the dump file are echoes of rows 1–5. Re-registering the same bytes
under a new name is not independent evidence.

All eight were re-verified on 2026-10-30 after the audit changes and are
unchanged. No registered digest was edited.

## 2. Payload census, independently recounted

Recounted from the arrays the independent test re-derived itself (not from the
simulator's own census print):

| Set | Count | Notes |
| --- | ---: | --- |
| positive-side non-zero | 548 | = weak (546) + ambiguous subnormal (2) |
| negative-side non-zero | 475 | **strong C2 evidence carriers** — matches the registered census |
| both sides zero | 1 | the single non-discriminating cell |
| discriminating (`pos != neg`) | 1,023 | = 475 + 546 + 2 |
| subnormal positive payload | 2 | negative side has none (`subnormal_neg=0`) |
| mutual exclusivity (`both_nonzero`) | 0 | sign separation holds |
| exclusive partition (strong + weak + ambiguous + both-zero) | 1,024 | 475 + 546 + 2 + 1 |

The exclusive partition sums to exactly 1,024 cells; every set above is
disjoint as labelled. All non-zero payloads have bit 15 clear.

## 3. Independent classifier verification

`host_tests/hmx_acc_residual_rpc/hmx_c2_independent_classifier_test.py`
re-implements, in Python and from the pre-registration text only:

- the convert law (`RN16(64·acc)`, negative clamp) and the float32
  accumulation of the 32-product dot product, re-deriving both registered
  arrays from the digest-pinned operands — both re-derived digests match
  `82107d6e…` / `3fcddb24…`;
- the §9 decision procedure (as amended 2026-10-30: `0xDEAD` before `X`,
  signatures before special values), applied to fixed raw bit arrays and
  synthetic observations.

Results (103 checks, 0 failures; 22 fixed cases after the 2026-11-08
mixed-priority regression and the 2026-12-19 cell-260 allowed-set additions):

- **Fixed battery (22 cases)** covers every terminal label of §9/§10:
  nominal (`C2_CPU_NOMINAL_MATCH`), whole-tile post-Store-#2
  (`C2_ORDERING_VIOLATED`), all-`0xDEAD` and half-copy
  (`C2_COPY_NOT_EXECUTED`), single C1 cell (`C1_STORE_VISIBILITY_SUSPECT`),
  X broken (`C2_STORE2_PATH_BROKEN`), X-broken+`0xDEAD` order pin,
  C1+subnormal inconclusive pin, zero-only, FTZ on one and on both subnormal
  cells, unknown FP16 bit pattern, P/X swap, both-tile decode-order swap,
  P-only decode-order swap, contract failure, and (revision 4) cell-260
  allowed alternative plus the out-of-set `0x27D4`/`0x27D7` and non-260
  cell-specific controls.
- **Coincidental-match question, measured:** a P-only decode-order swap
  produces **zero** coincidental non-zero-negative matches on this fixture
  (`coincidental_c2_nonzero=0`), so it lands on `C2_CAUSE_INCONCLUSIVE`, not
  on a C2 verdict. Sentinel coincidences are impossible by construction
  (`0xA5A5`/`0xDEAD` have bit 15 set; no payload can).
- **Deterministic-seed mixtures (128 seeds, 5 profiles)** — every
  classification satisfies the fail-closed invariants (a `0xDEAD` residue
  always stops first; an X mismatch never survives to a signature verdict;
  `SUPPORTED` requires the full 1,024-cell payload match; a C2 verdict
  requires non-zero negative evidence and excludes C1/`0xDEAD`). Observed
  class spread: `C2_COPY_NOT_EXECUTED` 26, `C2_STORE2_PATH_BROKEN` 37,
  `C2_CAUSE_INCONCLUSIVE` 33, `C1_STORE_VISIBILITY_SUSPECT` 16,
  `C2_ORDERING_VIOLATED` 16. No mismatch was found, so no minimal repro had
  to be saved.
- **Label contract:** no CPU context renders
  `C2_MINIMAL_SEQUENCE_SUPPORTED`; the CPU nominal outcome is
  `C2_CPU_NOMINAL_MATCH`.

### 3.1 Machine differential against the C classifier (audit 2026-11-07, extended 2026-11-08)

The Python test above never fed its observations to the C classifier, and the C
model's controls were a separate hand-written battery. Two batteries can agree
with the text and still disagree with each other on an input neither lists, so
`host_tests/hmx_acc_residual_rpc/hmx_c2_differential_test.py` now closes that
gap mechanically:

- it derives the registered payloads independently (same digest-pinned
  arithmetic), then computes the Python answer for **every** case *before* any C
  code runs;
- it writes 1,820 cases to `build/c2_differential_cases.txt`: 284 byte-level
  observations (the fixed battery, every classification boundary, multi-fault
  combinations, 256 deterministic-seed mixtures, and two synthetic-expected
  cases) plus 1,536 exhaustive counter combinations (all 2^9 binary
  combinations at `match=0`, all 2^8 combinations at `match=1,023` and at
  `match=1,024`, and the same sweep with `contract_ok=0`);
- it replays them through the shipped `c2_observe()`/`c2_classify()` via the
  simulator's `--c2-replay` mode under **gcc `-O0`, gcc `-O2` and clang `-O2`**;
- it compares the class streams mechanically and saves a JSON repro on any
  mismatch;
- it corrupts one C answer in memory and **requires** the comparator to notice;
- it pins the pre-registered label and the intended observation census for the
  adopted cases (`mixed_signature`, `synthetic_c1_plus_zero_loss`), so a shared
  drift of both implementations fails the pin instead of passing.

Result: `c2_diff_impl=… cases=1820 mismatches=0` for all three builds,
`c2_diff_checks=5460 fail=0`, `c2_diff_mutation_detected=1`. Every terminal
class of §9 appears in the expectation histogram.

### 3.2 Mutation regression (2026-11-08)

Agreement alone does not show that a case *discriminates*. Two deliberate
mutations are applied to a scratch copy of the simulator (never to tracked
source) and must be caught:

| Mutation | Caught by |
| --- | --- |
| the payload-loss counter in `c2_observe` is not incremented | `synthetic_c1_plus_zero_loss` (only this case: a plain zero-loss state falls through to the same `INCONCLUSIVE` class) |
| the mixed-signature test is removed from `c2_classify` | `mixed_signature` and the exhaustive counter sweep |

`scripts/run_hmx_c2_mutation_check.ps1` runs both and prints
`c2_mutation_check=PASS mutants=2`; the HMX gate executes it after the
differential. If the mutation patterns ever stop matching the source, the
mutants equal the original, the differential passes, and the mutation script
fails closed.

Known limitation, stated rather than hidden: the C model and the Python test
are two implementations of the same registered text. If the text itself were
ambiguous in a way both implementations read the same wrong way, this
cross-check would not see it. Fixed label pins and the mutation regression are
the mitigation; they still cannot certify the text as a model of the hardware.

## 4. DSP-side evidence contract (revision 4 — implemented)

Mode 47 in `probe_dsp.c` / `hmx_mode47_c2.h` implements the single DSP build
whose disassembly is in `docs/evidence/c2-body-0x0C2A6002/`. The checklist
below is the contract that implementation and its audit are held to; it is
still not device evidence until the registered attempt produces raw output.

1. Exactly **1 MMA packet** (after 1 `mxclracc`).
2. Exactly **2 Convert** packets (`Rs = 0x0001` then `Rs = 0x1000`).
3. Exactly **2 HMX Store** packets, both targeting VTCM `+6144` (identical
   physical address; the identity is the experiment).
4. Exactly **1 HVX copy loop of 16 vectors of 128 B**, VTCM `+6144` → L2
   `+384`, between Store #1 and Store #2, with no other instruction class in
   between (§7 of the pre-registration).
5. **Exact `Rs` history** `0x0001`, `0x1000` echoed in metadata.
6. **Bias set selection** echoed per convert (set 0 then set 1).
7. **Store #1/#2 address match** echoed (both `+6144`).
8. **Full 2,048 B of P** (L2) and **full 2,048 B of X** (VTCM) returned to the
   host as zero-extended u16 in **decoded cell order `s*32+o`**; the host
   compares/hashes the returned values directly and never reorders them
   (prereg §4.0, §5.2).
9. **VTCM guards** (`+6016`, `+8192`) and **L2 guards** (L2 `+256`, `+2432`)
   checked on the DSP against `0x5A5A` after Store #2 and before the host
   interprets anything; status + first mismatch reported (the handler copies
   the two result halves into the shared array immediately after Store #2,
   then checks the guards; the contract gate precedes classification).
10. **Untouched bytes** (the two gaps and the tail, 5,376 B) still `0x00` after
    the registered prologue zero-fill (§2 of the pre-registration). The fill is
    a required step, not an assumption about the allocator: a VTCM allocation is
    not guaranteed zero, and the CPU model now fails closed if the step is
    omitted (fault 28).
11. **Weight-tail evidence**: FNV-1a 32 of the last 128 B of the packed W
    tile, computed twice on the DSP — once in the prologue right after
    packing (before any guard fill) and once after Store #2 — both values
    echoed; the host asserts equality (the guard fill must not have eaten a
    live operand, the revision-1 failure).
12. **Build ID** of the stamped build echoed (twice, Mode 45 convention).
13. **DSP architecture** echo from the identity block.
14. **Cleanup status**: VTCM/L2/rpcmem release bookkeeping, 0 = clean.
15. The **readback order is fixed** (P from L2 first, then X from VTCM, then
    guards/bias) so a truncated run stays interpretable (prereg §2).
16. **Revision 4 guard echo**: four scalar word0 loads after the rev3 vmem
    fill + `syncht`; `metadata[29] = guard_lo[0] | guard_hi[0]<<16`,
    `metadata[31] = p_guard_lo[0] | p_guard_hi[0]<<16`. Expected
    `0x5A5A5A5A` both. **Diagnostic only, not a contract gate.**
17. **Revision 4 scalar re-fill**: 4 × 32 `memw` stores of `0x5A5A5A5A`,
    one 128 B guard region per loop, after the echo and before `mxclracc`,
    then `syncht`. The vmem fill group remains the unchanged rev3 sequence.
18. **Revision 4 cell-260 allowed set**: P[260] ∈ {`0x27D5`, `0x27D6`} while
    X[260] stays 0. In-set is a positive-payload match; out-of-set is
    unexplained (`C2_CAUSE_INCONCLUSIVE`). See prereg §4.0.2.

## 5. Host-side evidence contract and the `sequence<long>` ABI

### 5.1 The current contract, investigated

- Interface: `hexatrain_hmx_acc_residual.idl` —
  `long run(rout sequence<long> results, rout sequence<long> metadata, in long q, in long mode)`.
- The generated stub signature is
  `run(handle, results, resultsLen, metadata, metadataLen, q, mode)`: the
  **host** allocates both buffers with
  `rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, words * sizeof(int))`
  (`probe_host.c`), passes the word lengths, and copies the contents out
  **before** `rpcmem_free` (Mode 45 does exactly this at `probe_host.c`
  lines 1202–1213).
- Current users: the identity block (4 result slots + 9 metadata words) and
  Mode 45 (11 slots + 32 words — `HMX_MODE45_RESULT_SLOTS`,
  `HMX_MODE45_METADATA_LEN` in `hmx_mode45.h`).
- Payload cells travel as **zero-extended u16 in int32 slots**: the DSP does
  `(int)cell` on a `uint16_t`, which yields 0..65,535 and never sign-extends.
  The host must mask `0xFFFF` before comparing against u16 constants.
- Since revision 3, cells are returned directly in **decoded cell order
  `s*32+o`**; the host does not decode or reorder again (see §4.0 and §5.2).

### 5.2 Mode 47 host contract and metadata layout (revision 4, implemented)

`sequence<long>` needs no signature change. Mode 47 uses the same IDL and the
same 32-word metadata allocation size as Mode 45. The runtime contract is
implemented in `hmx_c2_contract.h`, named by `hmx_mode47.h`, and reported by
`hmx_mode47_host.h`; the handler is `hmx_mode47_c2.h`. Words 0..8 are owned by
the shared `run()` wrapper; C2 owns 9..31. Word 30 (cleanup) is written by
`run()` after the handler, exactly like Mode 46.

- **`results`: 2,048 slots = 8,192 B.** Slots 0..1023 = `P` (the positive
  tile harvested from L2), slots 1024..2047 = `X` final (the negative tile
  harvested from VTCM). Each slot is one zero-extended u16 in **decoded cell
  order `s*32+o`**. The DSP returns that order directly; the host does not
  reorder or decode before comparing or hashing (prereg §4.0). A raw-crouton
  order serialisation is the negative-control digest, never accepted.
- **`metadata`: 32 words.** The machine-readable contract is
  `hmx_c2_contract.h`; the expected values for this build are:

| Word | Content | Expected |
| ---: | --- | --- |
| 0 | magic (shared) | `0x484D5831` |
| 1 | DSP architecture (shared) | 81 |
| 2 | VTCM bytes (shared) | 12288 |
| 3 | elapsed (shared) | recorded; not required |
| 4 | power status (shared) | 0 |
| 5 | mode-A lock (shared) | 0 |
| 6 | mode-B lock (shared) | 0 |
| 7 | hmx_executed (shared) | 1 |
| 8 | trials (shared) | 1 |
| 9 | Build ID echo | `0x0C2A6002` |
| 10 | selector `mode | q << 8` | `0x062F` (47, 6) |
| 11 | counts A | `0x02020101` (mxclracc 1, MMA 1, convert 2, store 2) |
| 12 | counts B | `0x02021001` (copy loops 1, vectors 16, bias sets 2, readbacks 2) |
| 13 | Rs #1 / #2 | `0x10000001` (`0x0001`, `0x1000`) |
| 14 | bias set used by Convert #1 / #2 | `0x00000100` (0, 1) |
| 15 | Store #1 / #2 target offset | `0x18001800` (6144, 6144) |
| 16 | VTCM guard status | `0x3` (bit0 `guard_lo`, bit1 `guard_hi`) |
| 17 | L2 guard status | `0x3` (bit0 low, bit1 high) |
| 18 | untouched-region status | 1 (all 5,376 B still `0x00`) |
| 19 | W-tail FNV prologue | `0xA141C3C9` |
| 20 | W-tail FNV post-Store-#2 | `0xA141C3C9` |
| 21 | first-failure reason code | 0 (NONE) |
| 22 | first mismatching guard word + region | 0 (low16 word, bits16..23 region) |
| 23 | schema | `0x0C2A5005` |
| 24 | Build ID second echo | `0x0C2A6002` |
| 25 | bias loads | 2 |
| 26 | address gate | `0x1F` (five bits, prereg §3.3) |
| 27 | packed act FNV | `0xC6231266` |
| 28 | packed wgt FNV | `0x8B88609F` |
| 29 | guard landing echo (VTCM, **non-gate**) | expected `0x5A5A5A5A` (guard_lo[0] \| guard_hi[0]<<16) |
| 30 | cleanup status (written by `run()`) | 0 |
| 31 | guard landing echo (L2, **non-gate**) | expected `0x5A5A5A5A` (p_guard_lo[0] \| p_guard_hi[0]<<16) |

   The packed fields are:
   `counts A = mxclracc | mma<<8 | convert<<16 | store<<24`;
   `counts B = loops | vectors<<8 | bias_sets<<16 | readbacks<<24`;
   `Rs pair = rs1 | rs2<<16`; `bias pair = set1 | set2<<8`;
   `store pair = offset1 | offset2<<16`; first-bad region codes are
   1=VTCM low, 2=VTCM high, 3=L2 low, 4=L2 high, 5=untouched.
   Address-gate bits: 0 base 128 B aligned, 1 offsets aligned, 2 extents in
   block, 3 L2 arena aligned, 4 L2 arena tiling.
- **Length is part of the contract.** The host asserts `resultsLen == 2048` and
  `metadataLen == 32` before reading any slot. A short or long return is
  `C2_PREREG_CONTRACT_FAILED`; it is never "fewer cells to interpret". The
  constants are `HMX_B3_R2_C2_RESULT_SLOTS` / `HMX_B3_R2_C2_METADATA_WORDS` and
  the Mode 47 contract header.
- **The implementation replaced the rev2 "not implemented" sketch.** The
  Mode 46 reservation is gone: Mode 47 is registered here. The host-side
  contract gate (counts, Rs, bias, store address, guards, untouched bytes,
  FNVs, schema, build ID twice, address gate, cleanup) runs before any numeric
  interpretation. **Words 29 and 31 are excluded from the gate**: they are
  revision-4 guard landing echoes (expected `0x5A5A5A5A` both, but counted
  only in READINGS). Revision 4 has no reserved metadata words.

- **Host-side evidence, per run** (what the report of the real attempt must
  contain): P/X as 1,024 zero-extended u16 each; the decoded cell order
  mapping; the measured raw bits and their SHA-256; the two pre-registered
  SHA-256 values; per-region mismatch counts (P, X, VTCM guards, L2 guards,
  untouched bytes, W tail); C1/C2/special-value classification counts; the
  first contract-failure reason verbatim; RPC and close status. All of it
  printed, all of it preserved before `rpcmem_free`, and the raw bytes of
  both tiles preserved on any failure per §9 of the pre-registration.
- **Sizing sanity**: the buffers total 8,192 B + 128 B = 8,320 B. Mode 47
  validates the exact shape before the handler executes (the shared run()
  and host both check it).
- **Cell-260 allowed set (revision 4).** The host's per-cell observation
  accepts P[260] ∈ {`0x27D5`, `0x27D6`} (expected + one registered device
  observation) and counts either as a positive-payload match. Only that cell
  is widened, and only while its expected exact value is `0x27D5`. A digest
  mismatch is still reported as `c2_digest_match p=0` but is not a gate.

## 6. Disassembly audit (implemented for Mode 47)

The rev3 object (`docs/evidence/c2-body-0x0C2A6001/skel.bin`, stamp
`0x0C2A6001`) was audited before its run (68 checks). The rev4 object
(`docs/evidence/c2-body-0x0C2A6002/skel.bin`, stamp `0x0C2A6002`) was audited
before its not-yet-run attempt with `scripts/audit_hmx_c2_disasm.ps1`; the
result is `c2_disasm_audit=PASS` (85 checks): counts
`mxclracc=1 mma=1 convert=2 store=2 vector_stores=94` (78 pre-critical + the
16-vector copy), vector-store loops `16,16,15,26,16`; the untouched zero-fill
is 42 × 128 B = 5,376 B. Revision 4 also has `echo_reads=4`,
`echo_meta_writes=2`, `scalar_refill_loops=4` `scalar_refill_memw=128`.
The checklist the object was audited against is:

1. exactly one MMA construct and no unexpected MMA packet anywhere in the
   mode's path;
2. exactly two Convert constructs and two HMX Store constructs;
3. Store #1 and Store #2 referencing the **same** X base address (register
   and offset evidence, not two symbols that happen to alias);
4. the HVX copy loop body: plain 128 B vector load + 128 B vector store, 16
   iterations, no widened/predicated/unaligned forms;
5. **no** FNV/CRC/checksum/scalar byte-wise read of X or P between Store #1
   and Store #2;
6. **no** `syncht`, barrier packet attribute, DMA-sync intrinsic, or any
   other fence in the critical path — the `asm volatile("" ::: "memory")`
   compiler barrier is allowed and must emit nothing;
7. **no** helper call in the critical path (a call can implicitly contain a
   barrier; audit the callee bodies or forbid the call);
8. **no** host-side reconstruction, reordering or data correction — the host
   compares bytes, it does not fix them;
9. the HVX copy loop sits **between** the two HMX Store constructs in the
   object's instruction order (a hoisted, duplicated or branch-skipped copy
   would delete the hazard the experiment exists to test), and store #1 is not
   sunk below the copy;
10. the prologue zero-fill of the 5,376 bytes owned by no declared region is
    present **before** the MMA, and no other construct writes into those bytes
    (prereg §8; CPU fault 28 models its absence).
11. (rev 4) after the pre-echo `syncht`, four scalar guard word0 reads and
    the two metadata writes to w29/w31 exist; four 32-iteration `memw` loops
    (one 128 B guard region each) sit after the echo and before the final
    `syncht`/`mxclracc`; pre-critical vmem stores stay at 78.

Two honesty rules bound the audit itself:

- **Source is not machine code.** The number of HMX instructions written in
  the C source is not evidence about the object; the audit reads the actual
  disassembly of the stamped build.
- **Static structure is not execution order.** A clean disassembly shows the
  binary *contains* the registered sequence and *no forbidden construct*; it
  cannot prove how the hardware completed the operations. The ordering
  evidence remains the runtime observation (`P`'s content) under the §9
  procedure. `B3_R2_SYNC_UNPROVEN` is only ever changed by device evidence,
  never by a static audit.

## 7. Final three-design comparison (research)

Counts only — no cycles/ns/percentage estimate is registered anywhere in this
document (prereg §11; the full-tile pre-registration §4.4).

| Item | Streaming (registered, `B3_R2_FULL_TILE_CPU_READY`) | Candidate B (phase-reuse, preferred) | Candidate C (single shared OUT) |
| --- | --- | --- | --- |
| VTCM used | 10,752 B of 12,288 B (fresh act/wgt/pos/neg/recon + 2 bias) | MMA phase 8,704 B; peak 10,752 B (outputs reuse dead operand regions) | 10,752 B (4 resident operands + 1 shared OUT + 2 bias) |
| L2 mid-kernel operand staging | 6,144 B (Alo, Wlo, Whi restore) — a prerequisite to run at all | 0 B | 0 B |
| L2 output-evidence retention | 0 B in the CPU model (outputs stay in VTCM and are harvested over RPC) | 2,048 B (Plain recon; the load-bearing between-subcase save) | 10,240 B raw / 6,144 B folded (5 / 3 tiles, 80 / 48 vectors) |

The two L2 rows were one row until 2026-11-07, which invited reading 6,144 B,
2,048 B and 10,240 B as the same quantity. They are not: streaming spends its
L2 on **operand staging** (without it the run cannot fit VTCM at all), while B
and C spend theirs on **evidence retention** (nothing to do with fitting). The
three numbers must not be added, ordered or turned into a speed claim. The CPU
model now prints the roles separately (`design_compare … l2_midkernel_staging=…
l2_output_evidence=…`).
| HMX MMA count (Plain+B3 run) | 4 | 4 | 4 |
| Convert / Store count | 4 / 4 | 4 / 4 | 4 / 4 |
| HVX copies | recon 16 vectors per subcase + operand restores (48 mid-kernel vectors) | recon 16 vectors per subcase + Plain 1-tile save; **0 mid-kernel operand transfers** | 5 tiles = 80 vectors (pos/neg/recon saves) + in-place recon |
| HMX operand reuse | none — every region fresh | out_neg→Wlo, out_recon→Ahi after their last MMA | none for operands (they are never rewritten); outputs share one buffer in place |
| Cross-unit ordering dependencies | MX store → later HVX read (Mode 45-supported direction) | same, **plus** operand-region reuse after MMA #3 — `reuse_after_mma3_unproven`; CB-FIX-1 is `CPU_CONTRACT_CLOSED` (CPU model only), D8 still `DEVICE_ONLY` | C1 (store→read, supported), **C2 (read→store over same buffer, the open hardware question)**, C3 (supported direction, new context), C4/C5 (program order) |
| CPU numerical result | registered arrays (rows 1–5 of §1) | six arrays bit-identical to streaming, verified 2026-11-07 (0/1024 diff on pos/neg/recon × Plain/B3; before that only recon was asserted while the table claimed all six) | identical bits (Plain pos/neg/recon digests equal streaming's) |
| Device evidence | components: Mode 45 self-test (`R2_ACC_REUSE_SUPPORTED`, Mode 45 only) | none beyond Mode 45's direction; no full-tile run | none for C2 (`C2 NOT_RUN`); Mode 45 covers C1's direction |
| Fail-closed diagnostics | contract gate + fault battery (14 faults) | + lifetime/alias checks + trace validator (3 faults, CB-FIX-1 controls) | + C2 classifier with sentinel-based attribution, written-range ledger, independent Python audit, C/Python differential (faults 18–30 of the shared battery) |
| Implementation complexity | lowest (fresh buffers) | medium (aliasing bookkeeping) | highest (one buffer, L2 lifetime discipline, evidence evacuation) |
| Unresolved synchronization | `B3_R2_SYNC_UNPROVEN` (full tile) | reuse-after-MMA-#3 undocumented (D8); CB-FIX-1 CPU model closed | C2 unproven (`NOT_RUN`); C4/C5 device-untested |

Read of the table: the three designs compute the same registered bits and
differ in memory schedule and in *which* unproven cross-unit property they
carry. Candidate B stays `CPU_VALIDATED_PREFERRED_DESIGN` after the 2026-11-07
audit: its only remaining design-specific hazard is D8, its six CPU arrays are
now actually asserted identical (not merely claimed), and its L2 cost is the
smallest of the three. The ranking is **B > streaming > C** for a first device
trial, and it is a ranking of *CPU-readiness and carried risk*, not of
performance: no cycle, byte-per-second or speed-up figure is measured or
implied. **Even if the C2 minimal experiment one day returns
`C2_MINIMAL_SEQUENCE_SUPPORTED`, that does not establish Candidate C**: C3 (the
supported direction re-exercised in the shared-buffer context), C4 (in-place
per-vector recon ordering), C5 (Plain evidence evacuation before the B3
re-pack), and a full-tile accuracy run would all still be open. A single clean
C2 result can only fail to disprove C2 (prereg §1).

## 8. What remains unproven

1. **C2** — revision 3 ran once and ended `C2_PREREG_CONTRACT_FAILED` at the
   guard gate; the ordering question is still unasked. Revision 4 is the new
   registration and has not run.
2. **C1 / C3** — Mode 45 direction evidence only; not re-established here.
3. **C4 / C5** — program-order properties, device-untested.
4. **CB-FIX-1** — `CB-FIX-1_CPU_CONTRACT_CLOSED` (commit `3d4e9f9`,
   `docs/hmx-cb-fix-1-cpu-access-audit.md`): the Candidate B CPU model now
   records the sentinel fills as access events and validates every later
   overlapping write against each operand's last MMA read. This is a CPU
   program-order statement only; it says nothing about device read completion.
5. **Device-side address acceptance** — **closed in revision 3** (prereg §3.3):
   one 12,288 B VTCM request, every region a 128 B-aligned slice, gaps are not
   allocator objects, L2 arena is a 128 B-aligned DSP static, and the runtime
   address gate must be `0x1F`.
6. **Mode 47** — registered in revision 3 and implemented; revision 4 uses
   `0x0C2A6002` / `0x0C2A5005` and has not run yet. Mode 46 belongs to D8.
7. **`B3_R2_SYNC_UNPROVEN`** — unchanged by everything in this audit, by
   construction.
8. **Untouched-byte zeroing on device** — the Mode 47 DSP implementation
   zeroes the 5,376 unowned bytes over a dirty allocation; its disassembly
   (42 × 128 B vector stores before the MMA) was audited and is PASS. It has
   not yet run on the device.
9. **Differential scope** — 5,460 agreeing classifications establish that the C
   and Python implementations read the registered text identically. They cannot
   establish that the text models the hardware correctly.

## 9. Reproduction record, host CPU only (2026-10-30; extended 2026-11-07)

This section binds the numbers quoted above to the code that produced them, so
a reviewer can re-run instead of trusting. **None of it is device evidence**:
revision 3 built and audited the Mode 47 object, executed one run and ended
`C2_PREREG_CONTRACT_FAILED`; the C2 ordering question was not asked. Revision 4
is the new registration and has not run. Revision 4's CPU results are
`b3_r2_checks=12844 fail=0`, Python independent audit `checks=103 fail=0`,
differential 5,460/5,460 and `c2_exact_refs=PASS`,
`c2_digest_selftest=PASS`, `c2_host_selftest=PASS`, `c2_rev4_cpu=PASS`.

| Evidence | Producer | Result | Bound to |
| --- | --- | --- | --- |
| C model + fault battery | gcc 15.2.0 `-O0`/`-O2` and clang 22.1.8 `-O2`, `-std=gnu11 -Wall -Wextra -Werror -ffp-contract=off` on `hmx_b3_r2_full_tile_sim.c` | `b3_r2_checks=12844 fail=0`, `b3_r2_fault_injection=PASS detected=30/30` | `c56d4bf` + rev3/rev4 |
| Map + written-range ledger | same run | `c2_prereg … vtcm_used=8960 margin=3328 rev2_overlaps=0 rev1_overlaps=1`, `c2_written_ranges count=7 bytes=6912 overlaps=0 mismatch_declared=0` | map in `b22836e`, ledger in `bae32cf` |
| Untouched-byte zeroing | same run | `c2_observation_contract … unowned_bytes=5376 zeroed_by_prologue=5376 dirty_fill=0xA5`; fault 28 fails the contract when the zeroing is omitted | `f95d287` |
| Nominal bits | same run | `c2_nominal p_diff=0 x_diff=0 class=C2_CPU_NOMINAL_MATCH`, `sha_p=f0d5969d…` (rev3 exact), `sha_x=3fcddb24…`; `c2_exact_vs_f32 … index=260 exact=0x27d5 f32=0x27d4 x_diff_cells=0` | §1 digest inventory, prereg §4.0.1 |
| Six-array Candidate B parity | same run | `cb_fix_1_six_array_parity … plain_pos=IDENTICAL plain_neg=IDENTICAL plain_recon=IDENTICAL b3_pos=IDENTICAL b3_neg=IDENTICAL b3_recon=IDENTICAL plain_diff_cells=0 b3_diff_cells=0` | `f95d287` |
| Independent classifier | `python …/hmx_c2_independent_classifier_test.py` | `checks=103 fail=0`, `verdict=C2_INDEPENDENT_AUDIT_PASS` | `dfaed70` + rev3/rev4 |
| C/Python differential | `python …/hmx_c2_differential_test.py --clang-exe=…` (run by the HMX gate) | `c2_diff_impl=gcc-O2/-O0/clang-O2 cases=1820 mismatches=0`, `c2_diff_checks=5460 fail=0`, `c2_diff_mutation_detected=1`, `c2_mutation_check=PASS mutants=2` | `c56d4bf` |
| Class enum order | runtime pins `c2_class_enum_*` | numeric order equals the §9 order: contract → `0xDEAD` → X → mixed → C1 → C2 → special → inconclusive → supported | `f95d287` |

Toolchain used: gcc 15.2.0 (`x86_64-w64-mingw32`) for the gate-owning leg,
clang 22.1.8 (LLVM), target `x86_64-pc-windows-msvc`, with the MSVC 2022
BuildTools environment supplying the UCRT headers for the cross-check leg.

Five things a re-runner must know:

1. **The gate needs gcc/g++ on `PATH`.** On the development machine they live in
   the MSYS2 UCRT64 tree (`C:\msys64\ucrt64\bin`; gcc/g++ 15.2.0,
   `x86_64-w64-mingw32`) but are not on the default `PATH`. Prepending that
   directory for the session is sufficient: no install and no script change.
   With it set, `scripts/run_hmx_b3_r2_sim.ps1` returns `b3_r2_sim=PASS`
   (`b3_r2_sim_gcc_exit=0`, `b3_r2_c2_python=PASS`) and
   `scripts/verify.ps1 -Profile Fast` returns `verify-local-fast PASS`.
   Without it both report an environment failure, which must never be read as a
   code defect.
2. On the MSVC target `-lm` resolves to `m.lib`, which does not exist; the
   successful clang build omits `-lm`.
3. `build/hmx_b3_r2_registered_arrays.txt` is regenerated by every run and is
   gitignored. The runner now creates `build/` before starting, because the
   simulator's `fopen` used to fail silently on a clean checkout and turned the
   Python audit into an exit-2 SKIP. The simulator also prints
   `b3_r2_dump=written …` or `b3_r2_dump=not_written …` so this cannot regress
   silently again.
4. Cross-compiler agreement was checked directly: the gcc 15.2.0 build and the
   clang 22.1.8 build of the same source produce identical stdout for the
   registered lines (all six SHA-256 values and `b3_r2_checks=12844 fail=0`),
   so the registered digests are not an artefact of one compiler's code
   generation. The same 1,820 differential cases agree under both compilers at
   `-O0` and `-O2`.
5. The Python differential test deliberately ignores `$CC`: on these machines
   `CC` is often pinned to `cl.exe`, whose flags are incompatible with this
   gcc-style source. Pass `--cc=<compiler>` to override explicitly.
