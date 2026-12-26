# ns1-body-0x0C2A6010 — Newton–Schulz NS5 precision probe (Phase A rev2)

Status (2026-12-26 JST): **ns-1 rev2 CLOSED — Phase E PASS.**
Supersedes rev1 `docs/evidence/ns1-body-0x0C2A600F/` after Vibe's Phase B
blocking finding F1. Binding prereg:
[docs/hmx-v81-ns1-device-prereg-rev2.md](../../hmx-v81-ns1-device-prereg-rev2.md);
contract:
[docs/hmx-v81-ns1-device-evidence-contract-rev2.md](../../hmx-v81-ns1-device-evidence-contract-rev2.md).

**Phase B rev2: PASS** (Vibe independent verification, 2026-12-26,
Knowledge §119; see [PREVALIDATION.md](PREVALIDATION.md)). Device run
authorized.

**Phase D rev2: complete, one body run, no retry.** Host terminal label
**`B3_R2_NS_PRECISION_WITHIN_PREREG_BAND`**; observed B branch=1.
See [PHASE_D_RESULT.md](PHASE_D_RESULT.md) and `session.txt`.
**Phase E rev2: PASS** (Vibe independent post-validation, Knowledge
§120; see [POSTVALIDATION.md](POSTVALIDATION.md)). ns-1 is closed.

Mode **51**, q6, **schema `0x0C2A5013` / stamp `0x0C2A6010`**, branch
`codex/hmx-ns1-20261224` from `71755e3`; rev1 `3bbc985`. Gate project
`hexatrain-ns1-rev2`. Pre-run `B3_R2_NS_PRECISION_UNPROVEN`.

## Fixture (unchanged from rev1)

- seed `0xE3C0117E5EEDF00D`; PCG64 QR U,V with positive diagonal R;
  sigma_i=0.1+0.9(i+0.5)/32; X0=U diag(sigma) V^T normalized to Frob1.
- RN16 coefficients: a=0x42e4 (3.4453125), b=0xc4c6 (−4.7734375),
  c=0x4010 (2.03125).
- P start `RN16(X0)`; B pair `h0=RN16(X0), l0=RN16(X0−h0)`.
- x0_p sha256 `83ddb202c678ab97a4366cda89b4715ec8196aa070e146caabab39ad4592e592`;
  x0_b_lo sha256 `85079eb83b621e4e567cd5ab29210fac3d93e3510d19041fa9a3cf9121f30165`;
  full list in [fixture-digests.csv](fixture-digests.csv).

## F1 fix

Rev1 passed `hmx_ns1_ident` as the low weight operand (`wlo`) to the
three `hmx_ns1_b3_add` calls for the constant diagonal matrices bI,cI,aI.
The rev2 handler adds a zero-initialized `hmx_ns1_zero[1024]` and uses it
for those three `wlo` arguments. The read_pair `−h·I` subtraction
(a one-term `plain_add` using ident) and arm P are unchanged. Counts
are unchanged because the zero-operand MMA is still executed.

As-written rev1 CPU regression reproduces Vibe's F1 values:
`0.328258318642, 2.13968471387, 7000.14813923, nan, nan`
(k1 already ~4.5e5× the k1 band upper). The new source-semantics audit
checks all six b3_add operand lists and the separated `−h·I` use.

## Arms and readout

- **P**: f16 storage and one-term matmul (`ahi·whi`), every intermediate
  G,G2,B,X rounded to f16.
- **B**: hi/lo pair storage and three-term matmul
  (`ahi·whi+ahi·wlo+alo·whi`); constant coefficients use zero wlo;
  pair split uses the retained sign-split convert, `h·I` subtraction in
  the same ACC, then residual convert.
- Convert output RN16(64·ACC); exact power-of-two rescale
  `double_to_fp16(fp16_to_double(raw)/64)` to each 1024-value readout.
- Readout: P[0..5119], B hi[5120..10239], B lo[10240..15359];
  metadata 128 words, result ints 15,360.

## CPU predictions / final band

`pred_p` = 2.063580e-4, 3.580471e-4, 1.177125e-3, 1.780467e-3,
2.415960e-3. `pred_b` = 2.450020e-7, 3.141350e-7, 6.468195e-7,
8.529942e-7, 1.157231e-6.
`pred_b_ftz` = 2.842494e-4, 3.380751e-4, 5.613977e-4, 6.970301e-4,
8.763939e-4. Low census is in [low-stats.csv](low-stats.csv) and
[low-subnormal-cells.csv](low-subnormal-cells.csv).

Final band (Phase B independently reproduced and confirmed):
P all k in pred_p/3..3pred_p and relP5<0.026; B all k in one complete
normal branch or one complete FTZ branch. Labels contract fail
`B3_R2_NS_CONTRACT_FAILED`, success `B3_R2_NS_PRECISION_WITHIN_PREREG_BAND`,
fail `B3_R2_NS_PRECISION_OUT_OF_BAND`.

## Rev2 validation

- `hmx_ns1_cpu_test.py`: **12 PASS** (oracle, predictions, FTZ,
  b-sign-flip, low census, F1 as-written overflow regression).
- source-semantics audit: **PASS** (6 call operands, 3 diagonal wlo=zero,
  no b3_add uses ident, read_pair still ident).
- host selftest **16 PASS**; counter audit PASS; disasm audit PASS.
- preflight PASS (6 51; old 50/49/48 exit90).
- `verify.ps1 -Profile Fast` PASS.

skel: 1,146,872 B, sha256
`b07c68162feeec97f057b678038ce3b8c61f67d145ec880ddd6e4c07ce04ac1e`;
host: 3,206,400 B, sha256
`8d43153130ad5e3127fe24b97ea008a6db99d1d425cb54cd7d0fee31a1f70913`.
Stub unchanged `04539410…`.

Run output exists: `session.txt`, `body-stdout.txt`, `body-slots.csv`,
`body-meta.csv`, `identity.txt`, `gate_status.txt`, `device_dir.txt`,
`run_utc.txt`. f32 direct store static note:
[hmx-v81-ns1-f32-store-static-audit.md](../../hmx-v81-ns1-f32-store-static-audit.md).
