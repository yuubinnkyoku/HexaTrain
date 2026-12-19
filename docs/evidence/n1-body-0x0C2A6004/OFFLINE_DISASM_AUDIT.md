# N1 rev 2 — post-run offline disassembly audit

Date: 2026-12-20. **Device contact: 0; gate acquisitions: 0; builds: 0; runs:
0.** This is a static audit of the already-recorded `0x0C2A6004` object and
the C2 rev4 `0x0C2A6002` object/disassembly. It does not change the
registered terminal class.

## Finding: implementation bug confirmed in the bias-set pointer

**N1 rev2 omitted the low-bit bias-set index when forming `bias1_reg`.**
C2 rev4 sets it; N1 rev2 does not.

| source | bias set 0 | bias set 1 |
| --- | --- | --- |
| C2 rev4 `hmx_mode47_c2.h` | `bias0_reg = (uintptr_t)bias0;` | `bias1_reg = ((uintptr_t)bias1) \| 1u;` (line 198) |
| N1 rev2 `hmx_mode48_n1.h` | `bias0_reg = ...bias0;` (line 128) | `bias1_reg = (uint32_t)(uintptr_t)bias1;` (**line 129, no `\| 1u`**) |

The actual rev2 disassembly shows the same omission:

```text
N1 rev2 disasm-handler.txt
2fd0: r19 = add(r16,#0x2100)       # bias0 base + 0x2100
300c: r20 = add(r2,#0x2200)        # bias1 base + 0x2200
3034: bias = mxmem2(r19)           # set index = low 2 bits = 0
3038: bias = mxmem2(r20)           # also low 2 bits = 0 (no setbit)

C2 rev4 disasm-handler.txt
2954: r20 = add(r17,#0x2100)       # bias0
2958: r19 = add(r17,#0x2200)       # bias1
2968: r27 = setbit(r19,#0x0)       # set bias index 1
2a94: bias = mxmem2(r20)           # set 0
2a98: bias = mxmem2(r27)           # set 1 (correct)
```

## Semantic link to the observed duplicated negative half

The PRM-derived semantics recorded in
[docs/hmx-v81-r2-acc-reuse-feasibility.md §2.4](../../hmx-v81-r2-acc-reuse-feasibility.md)
say that **the low two address bits select which of the four bias sets the
bias-load instruction fills**, and `Rs[13:12]` selects the bias set for a
convert. Therefore:

1. In N1 rev2 both `bias = mxmem2(...)` instructions target **set 0**.
   The first loads the `shape 0` payload; the second overwrites the same set
   with the `shape 4` payload. **Bias set 1 is never loaded by this handler.**
2. `cvt.hf = acc(0x0001)` (first convert; `Rs[13:12]=0`) therefore uses
   set 0, which by then holds the shape-4 payload → it yields the
   negative-branch array, not the positive payload.
3. `cvt.hf = acc(0x1000)` (second convert; `Rs[13:12]=1`) selects set 1,
   which this handler never loads. The observed second half also equals the
   negative-branch array; that is consistent with the residual/virgin set-1
   state, whose value this handler does not define. The first defect alone
   already explains why the positive half is not positive.

This accounts exactly for the measurement: for all seven conditions both
halves equal each other and the M0 exact-double negative branch array
(14,336/14,336 slots), with no new rounding anomaly required.

## The positive-half store/readback path itself is not the defect

The static path is correct:

- `cvt.hf = acc(0x0001)` at 3370 → `mxmem(x_reg,WR_RT)=cvt` at 3374 →
  `syncht` at 3378 → 1,024-entry readback loop into `r18` (results base).
  This is before the second convert.
- `cvt.hf = acc(0x1000)` at 33dc → second store to the same `x` at 33e4 →
  `syncht` at 33e8 → 1,024-entry readback loop into `r13`.
- The result base comes directly from argument `r1` (`r18 = r1` at 2f3c);
  `r13 = r18 + 0x1000` at 3140. The two destinations are disjoint 1,024-int
  halves and both cursors advance by `0x2000` per condition (`3484–3498`).
- The decoded-cell index mapping in both read loops is the same as the
  previously validated C2 rev4 mapping. The readback instructions are
  `memuh(r21 + index<<1)` where `r21 = base + 0x1800` (`x`, exactly the
  store address). No wrong source pointer or destination overlap was found.

Thus the duplicated negative-half observation is **not** caused by a
positive-half store/readback-address or ordering defect. The concrete
implementation fault is the missing `| 1u` bias-set index.

## Why the pre-run automated audit did not catch it

The existing `audit_hmx_n1_disasm.py` only checked that exactly two
`bias = mxmem2(...)` instructions exist and both precede the condition loop
(lines 151–155). It did not check the low-bit set index on the bias1 pointer.
The next registration's audit should add that check (e.g. require the C2
pattern `setbit(r19,#0x0)` before the second bias load, or equivalent source
assertion `bias1_reg = ... | 1u`).

## State

`N1_ACC_UNMODELED` remains the correct, registered rev2 classification. This
post-run audit identifies an implementation cause and therefore explains why
that terminal class is not evidence about HMX accumulator arithmetic. N1
rev2 remains closed; no rerun. A corrected sequence belongs in a new
registration (rev3 / full-tile Phase A), not in this registry.
