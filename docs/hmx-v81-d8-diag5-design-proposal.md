# rev10 (diag5) — design proposal

**SUPERSEDED 2026-11-30 by `docs/hmx-v81-d8-pack-misalignment-cause.md`.** The
open question this design was written to split (offset axis versus phase axis)
does not exist: the prologue pack writes landed, shifted by `src % 128`, because
V81 floors the aligned `vmem` load form and the four source arrays were not
128 B aligned. The M1-M5 measurements below are therefore not needed; the next
device run is a **confirmation** run whose expected values are already fixed in
§6 of that document. Nothing here was built or run, and no session budget was
consumed. Kept as the record of what was planned before the cause was found.

Status: **proposal, not a pre-registration.** A binding pre-registration is
written only after the owner authorises the session budget. Nothing here has
been built or run.

## 1. What is already closed

These are excluded from rev10's readings because the evidence has already
settled them. Listing them here keeps the interpretation space small.

| Reading | Excluded because |
| --- | --- |
| late landing (stores that arrive after the read) | diag2's `fnv_now == fnv_late`; two reads of the same window at different times agree |
| argument mix-up (wrong `base` passed to `build_d8_operands`) | handler passes `r0 = r18 = base`; the call packet sets it correctly |
| read-path disagreement (vmem / vmemu / scalar differ) | D1's three paths agree at all four windows, and C2 calibration passes |
| pack skew (vector 0 misses, later vectors offset) | `d8_pack_tile` is one register advanced by `#0x80`; no per-vector addressing exists |
| the operand windows containing anything but .bss | all four window FNVs reproduced 4/4 from the generator's own arrays |

## 2. What remains

Narrowed to one asymmetry:

- Scalar writes into the same .bss region land and are readable. The tile fill,
  `memset`, and the `local0/local1/local_fnv` stores all appear in the windows.
- The three read paths agree, at `base+0` and at `base+8704`.
- Writes through `vmem` at `base+8192..+8704` land and read back (D2, 27/27).
- Writes through `vmem` in the prologue, at `base+0..+6143`, leave **no trace at
  all** in four windows totalling 8 KiB.

So the invisible case is specific to `vmem` stores × the operand-window offset
range. Two axes could explain it and rev10 must separate them: **offset** and
**phase** (prologue `build_d8_operands` versus the diagnostic block).

## 3. Measurements, in order

The order is not cosmetic: a marker written at `base+0` destroys the .bss
evidence in the windows, so every read that needs that evidence comes first.

**M1 — preserve the evidence first.** D1 as it stands: the four scalar window
FNVs and the first 16 u16 of each window, plus the four `vmem`/`vmemu` window
FNVs. Nothing writes before this. Adds the same 16-word head dump for windows
2..4 so the pristine layout of all four is recorded, not just window 1.

**M2 — window set widened.** D2's window set becomes `{0, 2048, 4096, 6144,
8192}` instead of `{8192, 8320, 8448}`. Same 3×3 channel matrix per window. This
answers, in one run, whether writability changes with offset, and where the
boundary sits between `+6143` (invisible) and `+8192` (visible).

**M3 — direct .bss read, bypassing `base`.** After M2's writes, dump
`&build_d8_operands.ahi_local` first 16 u16 through the symbol, with no use of
`base`. Three outcomes, each a distinct reading:

- marker visible **only** at `base+0` → write path and read path address
  different memory, demonstrated directly;
- visible **both** at `base+0` and through the symbol → the two addresses alias;
- visible **neither** → the write went outside the allocation.

**M4 — reverse pack test.** Call `d8_pack_tile(base + 8192, ahi_local)` once from
the diagnostic block, then FNV `base+8192..10239` and dump its first 16 u16. If
the pack lands there, `0xC6231266` appears and the registered tile is directly
readable. A/B against M2's single marker separates "offset-dependent" from
"pack-code-path-dependent" from "phase-dependent": M2 uses one `vmem` store, M4
uses the pack loop, both at `base+8192`.

**M4 overwrites the whole declared scratch**, because a 2 KiB pack at `+8192`
covers `8192..10239` and that is where `+8192`, `+8320`, `+8448` and `+8704`
live. It therefore runs after M2 and M3 have recorded their reads; nothing that
depends on the scratch may follow it.

**M5 — sweep (optional, only if results space allows).** Sliding 2 KiB windows
at 128 B steps across `0..12288` (81 windows, 81 result words) to confirm the
registered tile FNV appears nowhere in the allocation. This would close Q1-A1 —
"the pack is nowhere inside the grant" — directly rather than by exclusion.
Sub-128 B displacements are covered by M2/M4, not by the sweep.

## 4. Reading table constraints to declare up front

- M2's verdict codes keep the four values already in use: `1` aimed marker
  present, `0` zero, `2` a different marker present, `-1` path invalid.
- A `0` or `2` must be resolved against the cell words; the verdict alone does
  not distinguish absent from redirected.
- M3's three outcomes are exhaustive and are declared as such above.
- If C2 calibration fails, every vector reading is `-1` and no vector claim may
  be made for that run.

## 5. Budget and gating

One build, one session, one run, zero retries, one NPU gate acquisition, Tier 2
identity, evidence committed and pushed on the contact day. **Requires the
owner's session budget authorisation.** The critical interval remains outside
this design: a diagnostic build has no `mxclracc` in it, which the audit checks
mechanically.

rev10's build will include the `results[29]` fix that diag4's run did not have.

Labels unchanged: `B3_R2_SYNC_UNPROVEN`, `C2 NOT_RUN`, `D8_CONTRACT_FAILED`.
The critical interval has still never been executed.
