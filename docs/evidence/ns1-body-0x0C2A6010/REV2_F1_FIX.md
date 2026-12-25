# ns-1 rev 2 — Phase B blocking finding F1 and minimal fix

Date: 2026-12-26 JST. This is Phase A rev2; **no device contact**.

## Finding

Vibe's independent Phase B check of rev1 (`3bbc985`) confirmed the
fixture, oracle, predictions, low census, negative control, counts,
contract, labels, f32 note, preflight, audits, worklog and lineage but
blocked the run on F1: the rev1 handler passed `hmx_ns1_ident` as the
low weight operand to three `hmx_ns1_b3_add` calls for constant
diagonal matrices bI, cI, aI. The registered three-term set is
`ahi*whi + ahi*wlo + alo*whi`, so a nonzero wlo added the spurious
terms `G_h`, `G2_h`, and `X_h`:

```
rev1 as-written: Bm = bG + cG² + G_h + G2_h
                 X' = aX + X_h + X Bm
rev2 intended:   Bm = bG + cG²
                 X' = aX + X Bm
```

The rev1 fixture and CPU model encoded the intended formula, so the
wrong wlo was not caught by pattern/count audits.

## Fix (minimal, source only)

- Add a zero-initialized `hmx_ns1_zero[1024]`.
- Use `hmx_ns1_zero` as wlo at exactly the three diagonal calls:
  `hmx_ns1_db`, `hmx_ns1_dc`, `hmx_ns1_da`.
- Do **not** alter arm P or the read_pair `−h·I` subtraction. That
  subtraction is a single-term `hmx_ns1_plain_add(..., hmx_ns1_neg,
  hmx_ns1_ident, ...)`, so ident is correct there.
- All six b3_add call sites, MMA counts, convert/store/sync counts and
  the result/metadata layout are unchanged. The zero-operand MMA is
  still executed (mma_b3=90 total).

## Regression evidence

New `scripts/audit_hmx_ns1_source_semantics.py` audits all six b3_add
operand lists (not just counts):

- exactly three diagonal-constant calls;
- each uses zero wlo;
- no b3_add call uses ident;
- zero is used only for those diagonal calls;
- there are exactly six expected call operand lists;
- the separate read_pair subtraction still uses ident.

The CPU test now also replays the deterministic rev1 as-written
trajectory. Relative L2 to oracle_b at k1..5:
`0.328258318642, 2.13968471387, 7000.14813923, nan, nan`.
k1 is already ~4.5e5× the accepted k1 band upper, matching Vibe's
independent F1 report; rev2 intended predictions stay unchanged.

## Re-stamp and budget

Rev1 schema `0x0C2A5012` / stamp `0x0C2A600F` was never run: Vibe
blocked before execution and no device session/budget was consumed.
Rev2 uses **schema `0x0C2A5013` / stamp `0x0C2A6010`**, gate project
**`hexatrain-ns1-rev2`**, and evidence directory
`docs/evidence/ns1-body-0x0C2A6010/`. Budget for rev2 is fresh:
1 build / 1 gate / 1 session / 1 identity / 1 body / 0 retry.
The fixture, oracle, frozen predicted trajectories and final band are
unchanged; Vibe's Phase B independent recomputation confirmed them.

## Rev2 hashes

- skel `build/d8skel/ns1-body-r2.so`: 1,146,872 B,
  `b07c68162feeec97f057b678038ce3b8c61f67d145ec880ddd6e4c07ce04ac1e`
- host `build/n1host/hexatrain_hmx_acc_residual_test`: 3,206,400 B,
  `8d43153130ad5e3127fe24b97ea008a6db99d1d425cb54cd7d0fee31a1f70913`
- stub unchanged: `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1`

Rev2 validation: CPU test 12 PASS, source-semantics audit 8 PASS,
host selftest 16 PASS, counter audit PASS, disasm audit PASS,
preflight PASS (6 51; old 50/49/48 exit90), `verify.ps1 -Profile Fast`
PASS. Logs and disassembly are in this directory.
