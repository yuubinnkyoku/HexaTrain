# diag4 (`0x0D1A6005`, layout 5) — run record and readings

Run: one session, one run, no retry. `run_utc.txt` in this directory.
Stamp `0x0D1A6005`, layout 5, sentinel present in `metadata[31]`.

**This is not a D8 observation.** The diagnostic build has no `mxclracc` in it:
the disassembly audit verified `mxclracc = 0` in the object that was deployed,
and the SHA-256 was checked on the device before the run. The critical interval
is absent, not merely unreached.

## 1. Run state

| Field | Value |
| --- | --- |
| rpc status | 0 |
| capture | 1 |
| host class | `D8_CONTRACT_FAILED` |
| failure | 16 (`FNV`) |
| gate verdict (`results[28]`, `metadata[29]`) | **0 — the operand-FNV gate failed** |
| build id | `0x0d1a6005`, `build_id_status=MATCH` |
| identity | `IDENTITY_OK=PASS` |

The gate failing means the packed tiles are not the registered fixture at the
operand windows. Everything below is the diagnostic payload, not a D8 result.

## 1a. Gate record

`gate_status.txt` was captured **after** the run released the lock, so it shows
the next holder (`c69`), not this session. The lock was acquired and released by
this run: the runner was invoked as a single
`gate.sh with --project hexatrain-d8-diag4 -- bash scripts/run_d8_diag4.sh`
with no timeout, and it blocked until acquired. The status file is a
point-in-time snapshot of a shared advisory lock, not a per-run ledger; recording
the limitation rather than presenting it as this run's lock record.

## 2. Identity and addresses

| Slot | Value |
| --- | --- |
| `base` | `0xFDF80000` |
| `base & 127` | 0 |
| `&hmx_vtcm_inside_image` | `0x02017D58` |
| `&hmx_d8_diag_attr` | `0x02020328` |
| `&attr` (`results[29]`) | **`0x02020328` — see §7, this is a defect** |
| poison frame address (`results[35]`) | `0x0035DAB0` |
| inside-image verdict | 0 (outside) |
| coherence, both directions | 0, 0 (both pass) |

`base` is neither near the image (`0x0202xxxx`) nor near the stack
(`0x0035DAB0`). Hypothesis (A) as "a stale stack word" is not supported by
geometry in this run.

## 3. Q3 — is `attr+0x8` an uninitialised stack read?

| Slot | Value |
| --- | --- |
| poison liveness head / tail (`results[52]`, `[53]`) | `0xB1AB1A5A` / `0xB1AB1A5A` |
| poison classification (`results[54]`) | **0 — none** |

The poison survived inside the helper, so the liveness echo is valid. `attr+0x8`
does **not** hold the poison word, in whole or in part. Per pre-registration §7
the class is `0`: the supplier of `base` is not the poisoned stack region.

## 4. Q2 — do `vmem`, `vmemu` and scalar see the same memory?

C2 calibration passed: scalar marker `0x0D1A5CA1` was overwritten through
`vmemu` with `0x0D1A5CB2` and read back as `0x0D1A5CB2`, verdict `1`. So the
write-back channel is trustworthy and the vector readings below are valid.

D1, over the four operand windows (`ahi`, `alo`, `whi`, `wlo`):

| Path | ahi | alo | whi | wlo |
| --- | --- | --- | --- | --- |
| scalar | `6EC2C551` | `03091750` | `C1AE2CA5` | `6AB603FA` |
| `vmem` form | `6EC2C551` | `03091750` | `C1AE2CA5` | `6AB603FA` |
| `vmemu` form | `6EC2C551` | `03091750` | `C1AE2CA5` | `6AB603FA` |
| registered | `C6231266` | `3B2D22D2` | `8B88609F` | `A66AF695` |

**All three paths agree exactly at every window.** The pre-registration's
declared reading for a `vmem`-only divergence does **not** fire, and no address
transformation is claimed.

The observed values do not match the registered operand FNVs at any window.

D2, the 3×3 matrix on the declared scratch, returned **all 27 verdicts = 1**, and
every cell's first word is the marker aimed at that cell:

| phase | W0 | W1 | W2 |
| --- | --- | --- | --- |
| `vmem` | `0D1A5D01` | `0D1A5D02` | `0D1A5D03` |
| `vmemu` | `0D1A5D11` | `0D1A5D12` | `0D1A5D13` |
| `scalar` | `0D1A5D21` | `0D1A5D22` | `0D1A5D23` |

So at `base+8192..`, all three write channels land in their own window and all
three read paths see them. No redirect, no bleed, no invalidity.

## 5. Q1 — where do the pack's `vmem` stores land?

Not at the operand windows: the scalar FNV of each window is not the registered
value, and the other two paths agree with the scalar one, so this is not a
visibility artefact of one channel.

What is at `base+0` **starts with the same 32 bytes** that diag2 read at its
`base+0` (`CB76 8315 B54B BFFD 3620 4712 DA14 BFD0 …`), even though diag2's
`base` was `0x02080000` and this run's is `0xFDF80000`. That sequence is not
present in the deployed `skel.bin` in either byte order, so it is not image
content.

**The match is the first 32 bytes only, not the window.** Both runs hash the
same 2,048-byte window at `base+0` with the same function (`d8_tile_fnv` over
`TILE_BYTES`), and the digests differ: diag2 `0xE7534CF6`, this run `0x6EC2C551`.
So the two windows are not identical overall. An earlier revision of this record
said "the same byte sequence"; that over-claimed and is corrected here. The
correction came from the second-reader review, and the two digests above are the
mechanical basis for it.

That is a reproducible observation, not an interpretation: two runs with
numerically different `base` values agree on the first 32 bytes at `base+0`,
those bytes are not the packed tile, and they are not the image. A1 and A2 below
are candidate readings; this record does not choose between them.

- **A1** — the pack's stores did not reach the memory that any of the three read
  paths address, while the scratch at `base+8192` is genuine writable memory.
- **A2** — the reads at `base+0` are not returning the memory at `base+0` at all,
  and what is returned is invariant with respect to `base`.

The D2 result constrains A2: at least the range `base+8192..base+8704` behaves
like ordinary coherent memory under all three channels.

## 6. Readings this run does not support

- No claim that `vmem` and `vmemu` differ. They do not differ here.
- No claim that `base` is or is not VTCM. Both remain open.
- No D8 result of any kind: the gate failed and the critical interval is absent
  from the binary.

## 7. Defects found in this run

1. **`results[29]` was overwritten.** `run()` writes `&attr` there before
   `acquire`, and the handler then writes `&hmx_d8_diag_attr` over it, so the
   slot reads `0x02020328` — the anchor, not `attr`. Pre-registration MAJOR-9
   was only half applied: the run() side was added and the handler side was not
   removed. The run is not invalidated because `results[35]` carries the poison
   frame address `0x0035DAB0`, which serves the same stack-proximity purpose,
   but the slot table's ownership claim is violated for this run.
2. The slot-table harness checked the source, and the source contained the
   duplicate write, so the harness passed while the payload disagrees. The
   harness could not see a write that is legal in each file separately but wrong
   when both run.

Both are fixed after this run, in commit 7067e6d: the handler's write to
`results[29]` is gone, and the harness now tallies owners per word and fails on
a word with two of them, so this class cannot pass silently again. **Those fixes
are not in the binary that produced this evidence.** This run is
`sha256 1d45168f78c75` (39352 B); HEAD builds `4cef502cf549a` (39352 B). The
observations above belong to the former and remain valid for it.

## 8. Labels (unchanged)

| Label | Value |
| --- | --- |
| `B3_R2_SYNC_UNPROVEN` | unchanged |
| `C2` | `NOT_RUN` |
| D8 | `D8_CONTRACT_FAILED` |

**The critical interval has still never been executed.**
