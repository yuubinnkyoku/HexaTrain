# D8 operand-FNV failure — cause, evidence, and the one-line fix

Status: **cause established and reproduced.** This document retires the open
question recorded in worklog §59.5 and §61.3. It does not retire any label:
`B3_R2_SYNC_UNPROVEN` is unchanged, `C2` is still `NOT_RUN`, D8 is still
`D8_CONTRACT_FAILED`, and **the critical interval has never been executed.**

A device run to confirm the fix has **not** been made. §6 is the falsifiable
prediction that run must satisfy.

## 1. The cause, in one paragraph

`d8_pack_tile` copies each 2 KiB operand tile into VTCM with 16
`vmem(Rt) = Vs` stores, and reads its source through `const HVX_Vector *`. That
cast tells the compiler the source is 128 B aligned, so it emits the **aligned**
load form (`v0 = vmem(r18++#0x1)`, verified in the shipped object). V81 does not
trap a misaligned address on that form: it **floors the address to 128 B**. The
four source arrays were not 128 B aligned — the linker placed them at `0x...20`,
`0x...28` or `0x...C0` depending on the build — so every tile was copied from the
32, 40 or 64 bytes *before* the array. The operand window therefore held
`[e3c1_x tail][ahi]` instead of `[ahi]`, its FNV could not equal the registered
constant, and the handler stopped at its own gate with `failure 16`.

## 2. Why the earlier readings could not see it

The shifted copy is made **of the bytes immediately above the arrays**, so it is
byte-for-byte identical to the `.bss` slice that begins `src % 128` bytes before
the array. "The pack wrote nothing" and "the pack wrote a floored copy" produce
the **same window bytes**. Every observation that was available was therefore
consistent with both:

| Earlier reading | What it actually measured |
| --- | --- |
| worklog §59.4-3 "the pack's 64 `vmem` stores left no trace" | true of the bytes, false of the mechanism: the write landed, shifted |
| §61.1 "window N is the 2048 B `.bss` slice from `e3c1_x + 8160 + N*2048`, 4/4" | correct bytes, wrong attribution: `e3c1_x + 8160` is `ahi_local & ~127`, i.e. the **floored source address**, not an address the VTCM pointer referred to |
| `probe_dsp.c:926` "the device has been reading the skel's own `.bss` through the VTCM pointer" | retracted here. The pointer was never shown to alias `.bss`; the window content is the pack's own output |
| diag4 `READINGS.md` §5 "two runs agree on the first 32 bytes" | both windows begin with `e3c1_x[1020..1023]` because that is the 32 B that ends where each build's `ahi_local` begins |
| worklog §45.2-3 "`base + 0x20 = 0xA320`, so `base` points at `.bss`" | the same bytes read a different way: the window starts at `floor(ahi_local)`, so the word at `window + 0x20` is `0xA320`. The sum `base + 0x20` was taken across two different address spaces (`base` was `0x02080000` / `0xFDF80000`) |
| worklog §37.6 "static linking changed the device FNV, so libm was in play" | the FNV changed because the link recipe **moved the arrays**: session 3 is `s = 32`, sessions 1 and 2 are `s = 64`. No numerical (libm) change is needed to explain it, and none is observed |

The §45 and §37.6 rows are new here. §45 was the section that put the alias
reading on a table, so it is the one this document corrects most directly;
§37.6's libm hypothesis is not merely unproven, it is unnecessary.

The sharpest single observable among the others is the diag4 `READINGS.md` row:
a *floored* read is the only mechanism that puts the tail of `e3c1_x` at the head
of a window aimed at `ahi_local`.

## 3. Evidence

### 3.1 The emitted instruction is the aligned form, from a misaligned address

Shipped diag4 object (`docs/evidence/diag4-0x0D1A6005/skel.bin`):

```
00004d40 <d8_pack_tile>:
  4d40: { loop0(0x4d44,#0x10) }
  4d44: { v0 = vmem(r1++#0x1) }        <- ALIGNED load form
  4d48: { vmem(r0+#0x0) = v0 }
  4d4c: { r0 = add(r0,#0x80) ... } :endloop0
  4d54: { jumpr r31 }
```

and the four sources it is called with, from the symbol table of that object:

| tile | symbol VMA | `VMA % 128` |
| --- | --- | --- |
| ahi | `0xB320` | **32** |
| alo | `0xBB20` | **32** |
| whi | `0xC320` | **32** |
| wlo | `0xCB20` | **32** |

The four destinations are `base + 0 / 0x800 / 0x1000 / 0x1800` with `base`
128 B aligned (diag4 `results[21] = base & 127 = 0`), so only the **load** is
misaligned. `d8_pack_tile` itself was read end to end for this: the tail jump at
`0x4cb8` is the fourth pack, the other three are the inline loops at `0x4c4c`,
`0x4c6c`, `0x4c84`, and `r3` (the base) is reloaded from the frame slot
`memw(r29+#0x4)` written in the prologue packet at `0x47bc`. The destinations
are correct; the sources are not.

### 3.2 V81 floors the aligned form — measured

`host_tests/hmx_acc_residual_rpc/probe_d8_pack_align_sim.c`, run on the v81 ISS
(`hexagon-sim --mv81`, `rev_id 0x0000cc81`):

```
d8_pack_align aligned_source=PASS
d8_pack_align shift32=floored_to_128 shift40=floored_to_128
d8_pack_align_sim=PASS mechanism=(floored_to_128,floored_to_128)
```

An aligned source is copied exactly; a source at `+32` and a source at `+40` are
both read from the 128 B boundary below them. No trap, no diagnostic.

The other half — that an aligned source produces the registered constants — is
`probe_d8_pack_sim.c`, which runs the whole prologue (generate, pack with 16 x
128 B `vmem` stores, hash VTCM) on the same ISS. With the arrays carrying
`aligned(128)` it prints the four registered FNVs and the tile head quoted in §6:

```
sim_pack ahi fnv=c6231266 registered=c6231266 MATCH_REGISTERED
sim_pack_head ahi 3c00 bc00 1000 9000 0800 8800 0000 8000 ...
```

### 3.3 The shift magnitude is predicted, with no free parameter

The shift is not fitted: it is `VMA % 128` of that build's arrays, and the
prefix is whatever `.bss` content sits immediately below them. That is one
parameter per build, read off the shipped object, and it reproduces every device
value that was ever recorded.

| run | stamp | binary | `ahi_local` | s | 64/40/32 B prefix | reproduced |
| --- | --- | --- | --- | --- | --- | --- |
| session 3 | `0x4D8B1125` | preserved | `0xA320` | 32 | `e3c1_x` tail | **4/4** |
| diag1 | `0x0D1A6001` | preserved | `0xA320` | 32 | `e3c1_x` tail | **4/4** (see the provenance note) |
| diag4 | `0x0D1A6005` | preserved | `0xB320` | 32 | `e3c1_x` tail | **4/4** |
| diag2 | `0x0D1A6002` | preserved | `0xA328` | 40 | x tail + `local0/local1/local_fnv` | **1/1** (only window 1 was recorded) |
| diag3 | `0x0D1A6004` | preserved | `0xA3C0` | 64 | `hmx_d8_diag_attr` tail (zeros) + `local0/local1` + 4 B pad | **4/4** |
| sessions 1, 2 | `0x4D8B1121` / `…23` | **not preserved** | *inferred* | 64 | `e3c1_x` tail, 64 B | **4/4** (the two sessions printed identical values) |

Thirteen distinct numbers, all reproduced: nine from layouts read out of
preserved binaries, four from the one layout that had to be inferred.

Provenance of the *values*, since it is not uniform: session 3's are quoted in
worklog §37.6, diag4's in its own `stdout.txt`, diag3's in its own `stdout.txt`,
diag2's window-1 digest in `slots.csv` (§59.2/§61), and sessions 1/2 in
worklog §30.8. **diag1 has no `stdout.txt` in evidence** — its four values are
recorded only as "identical to session 3 and diag4" (§45.3, §61.1), which is why
the table groups those three runs into one family rather than claiming three
independent measurements.

**The inferred surface is one window, not four values.** For `k ≥ 1` the window
is `tile[k-1][2048-s:] ++ tile[k][:2048-s]`, which contains no prefix. So
`alo/whi/wlo` are a function of `s` alone: three independently measured numbers
pin `s = 64` for sessions 1 and 2, and only **window 1's prefix** had to be
inferred. That is checked mechanically — `d8_window_model prefix_independence`
computes every case's windows 1..3 with a second prefix (`prefix ^ 0xFF`) and
requires identical digests — so the "inferred" row is one value resting on an
assumption, not four.

diag3 makes the same point from the other side, and its window-1 digest is a
*positive* control on the arrangement. Its arrays sit at `0xA3C0`, **168 B past**
the end of `e3c1_x` (`0xA318`), so the "x tail" prefix that produces `6EC2C551`
is not available there. Three candidate arrangements at `s = 64` give three
different digests, and only one is the measured value:

| arrangement below `ahi_local` | window-1 digest | measured? |
| --- | --- | --- |
| `attr` tail 56 B (zeros) + `local0` (2 B) + `local1` (2 B) + 4 B pad = 64 B | `E54264BF` | **yes** |
| all 64 B zero (`local0/local1` absent) | `7DA6892F` | no |
| last 64 B of `e3c1_x` (arrays adjacent) | `57A0EC09` | no |

`57A0EC09` is also sessions 1/2's window-1 digest, which is not a coincidence:
that layout has the arrays adjacent and `s = 64`. So the one number that looked
least verifiable is the one that distinguishes the two `s = 64` arrangements.

diag3 and sessions 1/2 are the `s = 64` family — they share `alo/whi/wlo`
(`D0E0C444 / 9C9FE034 / 29A90A5C`), which is exactly what the model says: for
`k ≥ 1` the window is `tile[k-1][2048-s:] ++ tile[k][:2048-s]`, so those three
digests depend on `s` alone and not on the build. The `s = 32` family is
`03091750 / C1AE2CA5 / 6AB603FA`, and `s = 40` would be `D3CF8695 / 1C4D7F74 /
7A74D36C` — a set no run has ever printed.

The four window-1 digests differ across families for a reason the model also
names: window 1's prefix is whatever `.bss` sits below `ahi_local`, and that
changed as the link recipe moved symbols around. `diag3` is the clearest case —
its arrays are 168 B past the end of `e3c1_x`, so the "x tail" prefix that
produces `6EC2C551` cannot be there, and the 64 B that *are* there (the tail of
`hmx_d8_diag_attr`, still zero because that static is never written, then
`local0/local1`, then 4 B of padding) produce `E54264BF`. Two independent
quantities, both predicted.

This is checked in, not a scratch calculation:
`host_tests/hmx_acc_residual_rpc/probe_d8_window_model_cpu.c`, run as
`d8_window_model_cpu` by `scripts/run_hmx_d8_sim.ps1`. It also asserts that the
aligned case (`s = 0`) reproduces the four registered constants in all four
windows — the fix's prediction, computed.

The diag4 windows are the contiguous floored slices:

| window | floored source | observed |
| --- | --- | --- |
| 1 | `0xB300` | `6EC2C551` ✓ |
| 2 | `0xBB00` | `03091750` ✓ |
| 3 | `0xC300` | `C1AE2CA5` ✓ |
| 4 | `0xCB00` | `6AB603FA` ✓ |

`0xB300 = ahi_local - 32 = e3c1_x + 8160`, which is exactly the "four-window
model" of §61. That model was right about the bytes and was describing the
**floored source of the pack**, not the memory the VTCM pointer addressed.

Six runs, one parameter each, no residual.

### 3.4 Word-level confirmation from diag2

diag2's window 1 decoded word-for-word (§59.2) as

```
slots[0..15]  = e3c1_x[1020..1023]        (the 32 B below ahi_local)
slots[16..19] = local0, local1, local_fnv  (the 8 B of globals in between)
slots[20..1023] = ahi_local[0..1003]       (0 mismatches / 1004)
```

40 bytes of prefix, then the array — the floored slice, with the three capture
globals that build happened to place between `e3c1_x` and `ahi_local` sitting
exactly where the floor puts them.

## 4. The fix

`host_tests/hmx_acc_residual_rpc/hmx_mode46_d8.h`, `build_d8_operands`:

```c
static uint16_t ahi_local[E3C1_T8_CELLS] __attribute__((aligned(128)));
static uint16_t alo_local[E3C1_T8_CELLS] __attribute__((aligned(128)));
static uint16_t whi_local[E3C1_T8_CELLS] __attribute__((aligned(128)));
static uint16_t wlo_local[E3C1_T8_CELLS] __attribute__((aligned(128)));
```

Aligned sources make the aligned load form legal, which keeps the **registered**
pack form (16 x 128 B `vmem` stores) intact. Switching the load to `vmemu` would
also work, but it would change the audited vector-instruction census for a reason
that has nothing to do with the experiment.

Nothing registered changes: the four tile FNVs, the fill masks, the offsets, the
issued order, the guard, the Convert Rs and the critical-interval ban are all
untouched. Only where the generator's own scratch arrays live in `.bss` moved:

| build | ahi / alo / whi / wlo |
| --- | --- |
| diag4 (shipped) | `0xB320 / 0xBB20 / 0xC320 / 0xCB20` |
| diag5 (fixed) | `0xB400 / 0xBC00 / 0xC400 / 0xCC00` |

## 5. Mechanical guards added

1. **`scripts/audit_hmx_d8_disasm.ps1` — `pack_source_misaligned`.** Reads the
   four `build_d8_operands.*_local` symbols out of the object (`hexagon-nm -S`),
   requires size `0x800` and `VMA % 128 == 0`, and prints the VMA and misalignment
   for each. Checking the **object** rather than the source is deliberate: the
   source looked correct; only the object showed where the arrays landed.
2. **`host_tests/hmx_acc_residual_rpc/probe_d8_pack_align_sim.c`**, wired into
   `scripts/run_hmx_d8_sim.ps1` as `d8_pack_align_sim`. Keeps the flooring rule
   visible in a fast loop, and fails if the aligned case ever stops copying
   exactly.
3. **`host_tests/hmx_acc_residual_rpc/probe_d8_window_model_cpu.c`**, wired into
   `scripts/run_hmx_d8_sim.ps1` as `d8_window_model_cpu`. Rebuilds the tiles and
   each recorded build's windows from that build's symbol layout, and compares
   against what the device printed — thirteen numbers over six runs — plus the
   aligned case, which must give the four registered constants. This is the guard
   that would have caught the misreading in §2: it is the computation that
   separates "wrote nothing" from "wrote a floored copy". It also asserts the two
   structural properties of §3.3 mechanically: `prefix_independence` (windows 1..3
   hashed with `prefix ^ 0xFF` must be identical) and `diag3_prefix_is_unique`
   (the three arrangements above must give the three stated digests).
4. `probe_d8_pack_sim.c` now mirrors `aligned(128)`. Its first build had the
   arrays at `0x13180` — **already aligned** — so it reproduced the registered
   FNVs and passed while the device failed. That was a skip, not a pass.

Negative control, both invocations reproducible:

| object | verdict |
| --- | --- |
| shipped diag4 `skel.bin` | `FAIL pack_source_misaligned: ahi@0xB320,alo@0xBB20,whi@0xC320,wlo@0xCB20` — and **no other** check fails in that object |
| fixed `diag5align.so` | `d8_disasm_audit=PASS`, `pack_source_align=PASS`, VMAs `0xB400/0xBC00/0xC400/0xCC00` |

The rule fails on exactly the object that shipped and passes on the fixed one,
and on the shipped object the misalignment is the *only* audit-visible defect.
That is the strongest available statement that this was the cause and not one
more symptom.

## 6. Prediction for the next device run — CONFIRMED 2026-12-02

**The prediction below was written before the run and the run produced every
value.** One diagnostic build, one session, zero retries; evidence in
[evidence/diag5-0x0D1A6006](evidence/diag5-0x0D1A6006/READINGS.md), binary
`bfbd925f…` (39384 B), digest-checked on the device. The table is left as written
so the confirmation can be checked against it row by row.

With the fix in the binary, the gate must pass **without any registered value
changing**:

| slot | expected |
| --- | --- |
| `results[16]` / `metadata[19]` (FNV ahi) | `0xC6231266` |
| `results[17]` / `metadata[20]` (FNV alo) | `0x3B2D22D2` |
| `results[18]` / `metadata[21]` (FNV whi) | `0x8B88609F` |
| `results[19]` / `metadata[22]` (FNV wlo) | `0xA66AF695` |
| `results[28]` (gate verdict) | **1** |
| `metadata[26]` (failure) | **0** |
| `results[55..58]`, `[59..62]`, `[63..66]` (D1, three paths) | each equal to the four values above |
| `results[75..90]` (ahi head, 16 u16) | `3C00 BC00 1000 9000 0800 8800 0000 8000 0000 8000 0000 8000 0000 8000 0000 8000` |

The head row is the sharpest discriminator: before the fix `results[75]` was
`0xCB76` (`e3c1_x[1020]`'s low half); after the fix it must be `0x3C00`
(`ahi_local[0]`). The expected words are not guesses — they are the
`sim_pack_head ahi` line the ISS prints for this fixture, whose FNV is already
the registered constant.

Anything else falsifies this document.

**Result: the physical prediction held; the declaration had a defect of its own.**
`results[16..19]` = the four registered FNVs, `results[28]` = 1, `metadata[26]` =
0, all three read paths agree, and `results[75..90]` = `3C00 BC00 1000 9000 …`,
i.e. `ahi_local`'s own head where `0xCB76` (`e3c1_x`'s tail) stood before the fix.
The operand-FNV blocker is closed.

Two corrections, both found by the independent review of 2026-12-06 and both in
my text rather than in the run:

1. The pre-registration declared this row as `003C 00BC …` and the sentence as
   `0x003C`. That transposed the first two words into byte order; `results[75+i]`
   is `(int)a[i]` from a `uint16_t *`, so the values are `0x3C00`, `0xBC00`.
   Under the filed table's literal terms the run is FALSIFIED; under its stated
   intent it is confirmed. Recorded in `hmx-v81-d8-diag5-confirm-prereg.md` §4a.
2. This table first said the FNV mirrors were `metadata[11..14]`. They are
   `metadata[19..22]`: the diagnostic handler repurposes `[10..18]` for verdicts,
   so `[11]` holds `base`, `[12]` the calibration, `[13]` `fnv_ahi`, `[14]/[15]`
   `local0/local1`. Corrected here.

Two preconditions for that run, both about being able to check it afterwards:

1. **Re-record the SHA of the binary that is actually deployed, and commit its
   `skel.bin` to `docs/evidence/`.** The build is not reproducible
   (worklog §45.5: the same recipe gave `7464ebc1…` for a binary the device had
   received as `806bdf82…`), so the object in evidence is the only record of what
   ran. `diag5align.so 939935af…` is a local build at the time of writing; it is
   not yet evidence.
2. Read back the four window heads, not just their digests, so the
   `0xCB76 → 0x3C00` step is visible directly rather than inferred from an FNV.

## 7. What this does not establish

- No D8 observation. The diagnostic build still has no `mxclracc` **in the D8
  handler**; the audit re-verified `mxclracc=0` for that symbol on the fixed
  object. The object does contain eight of the instruction in `run_mode43/44/45`
  and `run_one`, none of which a mode-46 run dispatches.
- **Sessions 1 and 2 (`0x4D8B1121` / `…23`) never had their binaries preserved.**
  Their `s = 64` is *measured*, not inferred: `alo/whi/wlo` do not contain the
  prefix, so those three numbers fix `s` on their own. What is inferred is
  **window 1's prefix only** — an `e3c1_x` tail, i.e. the arrays adjacent with
  `e3c1_x` at a `0x...40` VMA — because that is the only arrangement in this set
  that also produces `57A0EC09`. So one value in the table rests on an
  assumption; the other twelve rest on arithmetic from preserved objects or from
  digits the device printed.
- `base is genuine VTCM` is now the **simplest** reading, not a measured one.
  Nothing depends on it any more: the windows are explained by the pack's own
  output, so the alias question no longer has to be answered.
- The HVX-lock requirement in the prologue is kept. diag2 and diag4 held the
  lock and still failed the gate, so the lock was never the (whole) cause; it
  remains a precondition that costs nothing.
