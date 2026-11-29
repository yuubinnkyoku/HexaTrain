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
four source arrays were not 128 B aligned — the linker placed them at `0x...20`
in diag4 and `0x...28` in diag2 — so every tile was copied from the 32 (or 40)
bytes *before* the array. The operand window therefore held
`[e3c1_x tail][ahi]` instead of `[ahi]`, its FNV could not equal the registered
constant, and the handler stopped at its own gate with `failure 16`.

## 2. Why three earlier readings could not see it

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

The last row is the sharpest single observable: a *floored* read is the only
mechanism that puts the tail of `e3c1_x` at the head of a window aimed at
`ahi_local`.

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

### 3.3 The shift magnitude is predicted, twice, with no free parameter

The shift is not fitted: it is `VMA % 128` of that build's arrays.

| build | `ahi_local` VMA | shift | window-1 digest | predicted from `.bss` |
| --- | --- | --- | --- | --- |
| diag4 | `0xB320` | 32 | `0x6EC2C551` | `0x6EC2C551` ✓ |
| diag2 | `0xA328` | 40 | `0xE7534CF6` | `0xE7534CF6` ✓ |

And the diag4 windows are contiguous floored slices:

| window | floored source | observed |
| --- | --- | --- |
| 1 | `0xB300` | `6EC2C551` ✓ |
| 2 | `0xBB00` | `03091750` ✓ |
| 3 | `0xC300` | `C1AE2CA5` ✓ |
| 4 | `0xCB00` | `6AB603FA` ✓ |

`0xB300 = ahi_local - 32 = e3c1_x + 8160`, which is exactly the "four-window
model" of §61. That model was right about the bytes and was describing the
**floored source of the pack**, not the memory the VTCM pointer addressed.

Two builds, two different shifts (32 and 40), each equal to that build's array
misalignment. A model that does not contain the shift has to explain the two
values some other way; the alias reading has no account of them at all.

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
3. `probe_d8_pack_sim.c` now mirrors `aligned(128)`. Its first build had the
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

## 6. Prediction for the next device run (binding if a session is authorised)

One diagnostic build, one run, same discipline as rev9. With the fix in the
binary, the gate must pass **without any registered value changing**:

| slot | expected |
| --- | --- |
| `results[16]` / `metadata[11]` (FNV ahi) | `0xC6231266` |
| `results[17]` / `metadata[12]` (FNV alo) | `0x3B2D22D2` |
| `results[18]` / `metadata[13]` (FNV whi) | `0x8B88609F` |
| `results[19]` / `metadata[14]` (FNV wlo) | `0xA66AF695` |
| `results[28]` (gate verdict) | **1** |
| `metadata[26]` (failure) | **0** |
| `results[55..58]`, `[59..62]`, `[63..66]` (D1, three paths) | each equal to the four values above |
| `results[75..90]` (ahi head, 16 u16) | `003C 00BC 1000 9000 0800 8800 0000 8000 0000 8000 0000 8000 0000 8000 0000 8000` |

The head row is the sharpest discriminator: before the fix `results[75]` was
`0xCB76` (`e3c1_x[1020]`'s low half); after the fix it must be `0x003C`
(`ahi_local[0]`). The expected words are not guesses — they are the
`sim_pack_head ahi` line the ISS prints for this fixture, whose FNV is already
the registered constant.

Anything else falsifies this document.

## 7. What this does not establish

- No D8 observation. The diagnostic build still has no `mxclracc` in it; the
  audit re-verified `mxclracc=0` on the fixed object.
- `base is genuine VTCM` is now the **simplest** reading, not a measured one.
  Nothing depends on it any more: the windows are explained by the pack's own
  output, so the alias question no longer has to be answered.
- The HVX-lock requirement in the prologue is kept. diag2 and diag4 held the
  lock and still failed the gate, so the lock was never the (whole) cause; it
  remains a precondition that costs nothing.
