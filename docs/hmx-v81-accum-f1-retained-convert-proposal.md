# Phase F proposal — accum-1 root cause is the second convert's clear bit

Status: **proposal only; not a Phase A registration and no code/device
change.** Date 2026-12-22. Branch context
`codex/hmx-accum-1-20261222`, head `5183725`.

## Finding (document-backed, to be confirmed by one run)

`hmx_rs_convert_and_read()` — reused without change from realshape-2 for
every accum-1 prefix — does:

```text
cvt.hf = acc(0x0001)   // bias set 0, Rs[0]=1: retain ACC, no feedback
store out_pos
cvt.hf = acc(0x1000)   // bias set 1, Rs[0]=0: CLEAR ACC + swap bank
store out_neg
... vector subtract / readback ...
```

The constants are in `hmx_b3_r2.h:68-69`; the source comment itself says
the second one is "bias set 1, clear+swap, no feedback". The local PRM
audit `docs/hmx-v81-r2-acc-reuse-feasibility.md` §2.1/2.3 records the
PRM Table 6 rule: **`Rs[0]=0` clears accumulator values and swaps the
primary accumulator; `Rs[0]=1` retains the values.**

That exactly explains accum-1: prefix n has both cvt reads correct, then
the second cvt clears and swaps. The next step accumulates into an empty
bank; all pos/neg/recon readouts therefore contain only that step.

- `mxclracc` once per chain is real and `mx=1` is contract-correct.
- This is **not** an unexplained HMMA clear: three B3 MMAs inside one
  step accumulate correctly. Within-tile `k` accumulation also works in
  realshape-2. Loads/staging/VTCM writes do not clear ACC.
- The helper was a final-readout helper in realshape-2, where clearing
  after the last convert was harmless. Reusing it inside a chain made
  its second convert the reset point.

## Proposed confirmation trial (`accum-f1` / Phase F)

Use the same fixtures, layout and gates as accum-1; change exactly one
thing: **the second convert datum becomes `0x1001` = 0x1000 bias set1
| Rs[0]=1 retain**. First convert stays `0x0001`.

- Proposed branch `codex/hmx-accum-f1-20261222` from `5183725`,
  Mode50/q6, **schema `0x0C2A500F`, stamp `0x0C2A600C`**.
- Same S0-shaped 32×32 / 1024 cells, same 8 seeds, K16, same registered
  operands, oracle, baseline, allowed sets, boundary masks. **Reuse the
  accum-1 policy files byte-identically; do not regenerate.** No change
  to thresholds or terminal labels.
- Implementation: add an accum-specific retained readout helper rather
  than editing the shared historical `hmx_rs_convert_and_read`
  (realshape-2 artifacts stay as they are). Its convert #1 remains
  `0x0001`; convert #2 becomes `0x1001`. The per-prefix store/readback
  sequence, counts, FNV, guards and sync stay exactly as accum-1
  (plain 48 / B3 130; total1426; mx=1 per variant).
- A build/disasm audit must require the retained value (0x1001) at the
  second-convert sites and must not find the old clear 0x1000 immediate
  in the accum-1 handler path. The old object remains the negative
  control that produces `B3_R2_ACC_CELL_OUT_OF_SET`.
- `NPU_ADB_SERIAL` live endpoint only; gate project
  `hexatrain-accum-f1`, `--min-mem 1`, no timeout; budget
  1 build /1 gate /1 session /1 identity /1 body /0 retry.

### Discriminator

If the hypothesis is right, prefix n≥2 becomes cumulative (not the
single-step value), G2 out-of-set is 0, and the accum-1 G3a/G3b/G3c
bands determine the final class (likely `B3_R2_ACC_ROUNDING_DOMINATED`
if within band). If it is still the old pattern, the clear-bit
hypothesis is refuted and the next probes should isolate `cvt` side
effects separately (e.g. dummy cvt with/without retain before a second
MMA).

Pre-run label `B3_R2_ACC_UNPROVEN`; history labels and `PROVEN` rule are
unchanged. No device contact has been made for this proposal.
