# rev9 (diag4) pre-registration — stamp `0x0D1A6005`, layout 5

Issued 2026-11-29, revised after adversarial review (see §10). This file is the
binding pre-declaration for the rev9 diagnostic run. **No reading may be changed
after this file is pushed.**

## 0. This is not a D8 observation

This is a diagnostic build. Its stamp is `0x0D1A6005`, its payload is layout 5,
and the critical interval is **not compiled into it at all**. The disassembly
audit confirms `mxclracc = 0` in the object, so the registered D8 experiment is
not put to the hardware by this run. The labels are unchanged:
`B3_R2_SYNC_UNPROVEN`, `C2 NOT_RUN`, `D8_CONTRACT_FAILED`. The critical
interval has never been executed.

Budget: one build, one session, one run, zero retries.

## 1. Invariants (unchanged from rev8)

Registered operand FNVs: ahi `0xc6231266`, alo `0x3b2d22d2`, whi `0x8b88609f`,
wlo `0xa66af695`. Issued order, fill mask, critical interval and the gate itself
are untouched. The registered build's audit rules are unchanged.

## 2. Question

**Q1** — where do the pack's `vmem` stores land?
**Q2** — what do `vmem`, `vmemu` and scalar reads see at the same nominal
address?
**Q3** — is `attr+0x8` an uninitialised stack read?

## 3. Slot table (layout 5)

All 1,024 words are assigned exactly once, and this is checked mechanically by
`scripts/check_hmx_d8_slot_table.ps1`: it verifies the ranges below tile
0..1,023 with no gap and no overlap, and that every literal base in a
`results[...]` write in the handler or in `run()` falls inside a declared range.
It is a static check over the source, not a runtime one; see that script's
header for the limit.

| Words | Writer | Contents |
| --- | --- | --- |
| 0..15 | run() | `attr` 16 words **after** `acquire` |
| 16..19 | handler | operand FNVs ahi, alo, whi, wlo |
| 20 | run() | `acquire()` return value (context id) |
| 21 | handler | `base & 127` |
| 22 | handler | coherence, scalar → vmemu direction (0 = pass) |
| 23 | handler | coherence, vmemu → scalar direction (0 = pass) |
| 24 | handler | inside-image verdict (0 = outside) |
| 25 | handler | `&hmx_vtcm_inside_image` at run time |
| 26 | handler | `&hmx_d8_diag_attr` at run time |
| 27 | handler | `base` |
| 28 | handler | gate verdict (1 = pass, 0 = fail) |
| 29 | **run()** | `&attr` — the stack-side address D4 needs |
| 30 | handler | poison head (`.bss` copy) |
| 31 | handler | poison tail (`.bss` copy) |
| 32 | handler | `guard_pre` |
| 33 | handler | `guard_post` (= `guard_pre`; the guard is not re-read here) |
| 34 | handler | `first_bad` (sentinel: none) |
| 35 | handler | **poison frame address** — lets the host test stack proximity |
| 36..51 | run() | `attr` 16 words **before** `acquire`. Not all zero: words 0, 1 and 5 are already set by `attr_init` and the two `set_*_param` calls. The point is that the fields `acquire` fills — words 2 and 8 — are still zero here. |
| 52 | run() | poison liveness, head |
| 53 | run() | poison liveness, tail |
| 54 | handler | poison classification: 0 none, 1 exact, 2 partial |
| 55..58 | handler | D1 scalar FNV: ahi, alo, whi, wlo |
| 59..62 | handler | D1 `vmem`-form read FNV |
| 63..66 | handler | D1 `vmemu`-form read FNV |
| 67..70 | handler | D1 `vmem`-form validity (C2 verdict replicated) |
| 71..74 | handler | D1 `vmemu`-form validity |
| 75..90 | handler | D1 Ahi first 16 u16, scalar path |
| 91..106 | handler | D1 Ahi first 16 u16, `vmem` path (via write-back) |
| 107..122 | handler | D1 Ahi first 16 u16, `vmemu` path (via write-back) |
| 123..126 | handler | C2: scalar marker, expected vmemu pattern, scalar read-back, verdict |
| 127..153 | handler | D2 27 verdicts, index `(phase*3 + window)*3 + read` |
| 154..369 | handler | D2 27 cells × 8 words (first 32 B each) |
| 370 | run() | attr change mask (bit *k* = word *k* moved) |
| 371..386 | run() | `attr` 16 words after the handler returned |
| 387..1023 | handler | explicitly zero |

**Order:** D1 then D2 (C7). The coherence test runs **last**, because it writes
`base+0..0xFF` and would otherwise destroy the Ahi window D1 has to read.

## 4. Declared instruction counts (diagnostic build)

Measured on the built object and enforced per symbol, so a total that matches
cannot hide a substitution between mechanisms. `vmem` and `vmemu` **store
addresses** are both audited: an earlier revision matched only `vmem(` and left
the `vmemu`-only D1 write-back target unchecked.

| Symbol | mxclracc | vmem | vmemu |
| --- | ---: | ---: | ---: |
| `run_mode46_d8_one_trial` | 0 | 16 | 39 |
| `build_d8_operands` | 0 | 6 | 0 |
| `d8_pack_tile` | 0 | 2 | 0 |

Global expectations: `packs = 64`, `guard = 12`, `fills = 0`, `bias = 2`,
`mxclracc = 0`, `mma = 0`, `convert = 0`, `store = 0`.

Pack decomposition: `build_d8_operands` holds three 16-iteration loops, one
vector store each, whose destinations must be `0`, `2048`, `4096` **in program
order** — a set check would pass a permutation, so the order is asserted. The
fourth pack is tail-jumped to `d8_pack_tile`, one 16-iteration loop called once,
reached with destination `6144`. 48 + 16 = 64. The audit prints
`d8_disasm_audit_diag_pack_dest` and `..._pack_deriv` lines as the derivation.

Scratch windows `8192`, `8320`, `8448`, `8704` must each appear; the per-address
counts are printed as `d8_disasm_audit_diag_scratch_by_addr`.

## 5. D2 reading table — 27 rows, no other reading is permitted

Write channel phase: `P0 = vmem`, `P1 = vmemu`, `P2 = scalar`.
Read path: `R0 = scalar`, `R1 = vmem` (via `vmemu` write-back), `R2 = vmemu`
(via `vmemu` write-back). Window: `W0 = out+0`, `W1 = out+128`,
`W2 = out+256`. Marker: `M(p,w) = 0x0D1A5D00 + (p<<4) + w + 1`.

Before each phase all three windows are zeroed through the scalar channel. The
inference that follows is deliberately weaker than "only this phase's channel":
if `vmem`/`vmemu` and scalar address different memory, the scalar zeroing does
not clear what a *vector* write left behind, so a marker from an earlier phase
can survive into a later one. That bleed is a permitted and expected outcome
under hypothesis (B), not a contradiction.

**Verdict codes** at `results[127..153]`:

| code | meaning |
| ---: | --- |
| `1` | the marker aimed at this window by this phase is present |
| `0` | the cell reads zero — the write did not land |
| `2` | **a different marker is present** — the write landed elsewhere |
| `-1` | vector read invalid (C2 calibration failed) |

A verdict of `0` or `2` must be resolved against the eight words at
`results[154..369]` for that cell: the words name which marker is actually
there. **The verdict alone cannot distinguish "absent" from "redirected"; only
the words can.**

| # | Phase | Window | Read | Permitted readings |
| --- | --- | --- | --- | --- |
| 1 | P0 | W0 | R0 | `M(0,0)`; or 0; or `M(p,w)` from any phase |
| 2 | P0 | W0 | R1 | as row 1 |
| 3 | P0 | W0 | R2 | as row 1 |
| 4 | P0 | W1 | R0 | 0; or `M(0,0)` (vmem write aimed at W0 landed in W1); or other marker |
| 5 | P0 | W1 | R1 | as row 4 |
| 6 | P0 | W1 | R2 | as row 4 |
| 7 | P0 | W2 | R0 | 0; or `M(0,0)` / `M(0,1)`; or other marker |
| 8 | P0 | W2 | R1 | as row 7 |
| 9 | P0 | W2 | R2 | as row 7 |
| 10 | P1 | W0 | R0 | 0; or `M(1,1)` / `M(1,2)`; or `M(0,*)` (bleed from P0); or other |
| 11 | P1 | W0 | R1 | as row 10 |
| 12 | P1 | W0 | R2 | as row 10 |
| 13 | P1 | W1 | R0 | `M(1,1)`; or 0; or `M(0,*)`; or other |
| 14 | P1 | W1 | R1 | as row 13 |
| 15 | P1 | W1 | R2 | as row 13 |
| 16 | P1 | W2 | R0 | 0; or `M(1,1)`; or `M(0,*)`; or other |
| 17 | P1 | W2 | R1 | as row 16 |
| 18 | P1 | W2 | R2 | as row 16 |
| 19 | P2 | W0 | R0 | 0; or `M(2,1)` / `M(2,2)`; or `M(0,*)` / `M(1,*)`; or other |
| 20 | P2 | W0 | R1 | as row 19 |
| 21 | P2 | W0 | R2 | as row 19 |
| 22 | P2 | W1 | R0 | 0; or `M(0,*)` / `M(1,*)`; or other |
| 23 | P2 | W1 | R1 | as row 22 |
| 24 | P2 | W1 | R2 | as row 22 |
| 25 | P2 | W2 | R0 | `M(2,2)`; or 0; or `M(0,*)` / `M(1,*)`; or other |
| 26 | P2 | W2 | R1 | as row 25 |
| 27 | P2 | W2 | R2 | as row 25 |

**Declaration:** if a read returns a marker other than the one aimed at that
window, the marker names the channel **and** the window it was aimed at. That is
a redirect and the displacement is read off the marker.

## 6. D1 reading table

For each of the four operand windows `base+0`, `base+0x800`, `base+0x1000`,
`base+0x1800`:

- `results[55+w]` (scalar FNV) equals the registered operand FNV **iff** the
  pack landed and is scalar-visible.
- `results[59+w]` (`vmem`-form read FNV) equals `results[55+w]` **iff** `vmem`
  and scalar see the same bytes at that window.
- `results[63+w]` (`vmemu`-form read FNV) equals `results[55+w]` **iff**
  `vmemu` and scalar agree.

The three FNVs are comparable: same basis `2166136261u`, same step, 16 chunks of
128 B in ascending order with no gap and no overlap, totalling 2048 B.

**Declaration:** if `results[63+w]` equals `results[55+w]` while
`results[59+w]` does not, then the `vmem` effective address differs from the
scalar address for the same nominal address, and the `vmem` form carries an
address transformation the `vmemu` form does not.

## 7. D3 reading table

`results[54]` is a classification only; no value is predicted.

- `1` (exact) — `attr+0x8` holds the poison word `0xB1AB1A5A`. The stack
  mechanism is confirmed on hardware.
- `2` (partial) — shares at least two bytes with the poison word.
- `0` (none) — neither. The supplier is not this stack region.

The change mask at `results[370]` is the mechanical check behind this: it is the
XOR of the before and after snapshots, so for this run it must equal the set of
words `acquire` wrote.

If `results[52]` or `results[53]` is not the poison word, the poison did not
survive and `results[54]` carries no information on Q3.

The overlap between the poison helper's frame and `acquire`'s frame is an
**assumption about code generation**, not something this run measures. The
liveness echo proves only that the helper's own frame held the poison. If
`acquire`'s frame does not land there, `results[54]` will read `0` and the run is
inconclusive on Q3 rather than negative.

## 8. Fail-closed rules

A window whose bounds could not be measured is **not** reported as outside. An
`acquire()` failure still leaves the payload and the sentinel. The HVX lock is
released on every return path. The sentinel in `metadata[31]` lets the host
refuse a payload from a normal build.

## 9. Gate verdict

`results[28]` and `metadata[29]` both carry the operand-FNV gate verdict, and
are written on **both** outcomes. In a diagnostic build the gate result decides
only what is recorded, never whether the critical interval runs — it never does.

## 10. Adversarial review record (2026-11-29)

An independent adversarial review of this pre-registration and the
implementation was run before the device session. It raised 13 findings
(3 BLOCKER, 6 MAJOR, 4 MINOR). Every one was addressed before the run:

| # | Sev | Finding | Resolution |
| --- | --- | --- | --- |
| 1 | BLOCKER | §3 claimed a slot-table harness that did not exist | written: `scripts/check_hmx_d8_slot_table.ps1`, now PASS |
| 2 | BLOCKER | `\bvmem\(` does not match `vmemu(`, so the `vmemu`-only D1 write-back address was never audited | store regexes widened; `vector_stores` 4 → 32, all four scratch addresses asserted |
| 3 | BLOCKER | pack check verified only the offset *set*, so a permutation passed | destinations now checked in program order: `dest=[0x0,0x800,0x1000]` |
| 4 | MAJOR | `results[52..53]` had two owners | handler write removed; run() owns them |
| 5 | MAJOR | `results[91..106]`/`[107..122]` were written twice | dead pre-fill removed |
| 6 | MAJOR | D2 verdict collapsed "absent" and "redirected" | fourth code `2` added, and §5 states the verdict alone is insufficient |
| 7 | MAJOR | "only this phase's channel" was unsound under hypothesis (B) | weakened, and phase bleed declared permitted |
| 8 | MAJOR | scratch store count printed but never asserted | per-address map asserted for all four windows |
| 9 | MAJOR | D4 had no stack-side address, so (A) was untestable | `results[29] = &attr` from run(), `results[35]` = poison frame address |
| 10 | MINOR | "isolated" overstated for M4 | recorded as primary `mxclracc_count` with a secondary guard-bucket effect |
| 11 | MINOR | poison overlap asserted, not measured | reworded in §7 |
| 12 | MINOR | skipped registered checks not enumerated | noted here: `store_address` is vacuous because `storeIdx` must be 0; the forbidden-sync rule is vacuously disabled with no interval to bound |
| 13 | MINOR | worklog window numbers were stale | the prereg states no window values; the build records them |

Categories with no findings: **D1 comparability** (same basis, same step, 16×128 B
contiguous), **ordering** (D1 reads only the operand windows; the only writer of
`base+0..0xFF` runs last), **D7** (the diagnostic branch ends in an unconditional
`return 0` inside `#if defined(HMX_D8_DIAG)`; measured `mxclracc = 0` in the
diagnostic object and 1 in the registered one, and at `-O0` the audit would fail
closed rather than let it through).
