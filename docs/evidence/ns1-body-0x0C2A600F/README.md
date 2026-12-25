# ns1-body-0x0C2A600F — Newton–Schulz NS5 precision probe (Phase A)

> **Superseded by [rev 2](../ns1-body-0x0C2A6010/README.md).** Rev 1
> `3bbc985` was blocked by Vibe Phase B finding F1 before device run.

Status (2026-12-24 JST): **Phase A registration; no device contact.**
Binding prereg:
[docs/hmx-v81-ns1-device-prereg.md](../../hmx-v81-ns1-device-prereg.md);
contract:
[docs/hmx-v81-ns1-device-evidence-contract.md](../../hmx-v81-ns1-device-evidence-contract.md).

Mode **51**, q6, **schema `0x0C2A5012` / stamp `0x0C2A600F`**, branch
`codex/hmx-ns1-20261224` from `71755e3`. One 32×32 X0, five NS5
iterations, two arms in one body. Pre-run
`B3_R2_NS_PRECISION_UNPROVEN`.

## Fixture

- seed `0xE3C0117E5EEDF00D`; PCG64 QR U,V with positive diagonal R;
  sigma_i=0.1+0.9(i+0.5)/32; X0=U diag(sigma) V^T normalized to Frob1.
- RN16 coefficients: a=0x42e4 (3.4453125), b=0xc4c6 (−4.7734375),
  c=0x4010 (2.03125).
- P start `RN16(X0)`; B pair `h0=RN16(X0), l0=RN16(X0−h0)`.
- x0_p sha256 `83ddb202c678ab97a4366cda89b4715ec8196aa070e146caabab39ad4592e592`;
  x0_b_lo sha256 `85079eb83b621e4e567cd5ab29210fac3d93e3510d19041fa9a3cf9121f30165`;
  full list in [fixture-digests.csv](fixture-digests.csv).

## Arms

- **P**: f16 storage and one-term matmul (`ahi·whi`); every intermediate
  G,G2,B,X rounded to f16.
- **B**: hi/lo pair storage and three-term matmul
  (`ahi·whi+ahi·wlo+alo·whi`); pair split uses the retained sign-split
  convert, `h·I` subtraction in the same ACC, then residual convert.

Convert output is RN16(64·ACC); the handler applies the exact
power-of-two rescale `double_to_fp16(fp16_to_double(raw)/64)` to each
1024-value readout. Readout layout: P[0..5119], B hi[5120..10239],
B lo[10240..15359]. Metadata 128 words, result ints 15,360.

## CPU predictions / band

`pred_p` = 2.063580e-4, 3.580471e-4, 1.177125e-3, 1.780467e-3,
2.415960e-3 (k1..5). `pred_b` = 2.450020e-7, 3.141350e-7,
6.468195e-7, 8.529942e-7, 1.157231e-6 (subnormal-preserving).
Because almost every low part is f16-subnormal, the FTZ-candidate
predictions are 2.842494e-4, 3.380751e-4, 5.613977e-4, 6.970301e-4,
8.763939e-4; see [low-stats.csv](low-stats.csv) and
[low-subnormal-cells.csv](low-subnormal-cells.csv). Provisional DSH
band: P all k in pred_p/3..3pred_p and relP5<0.026; B all k in one
complete pair branch (normal or FTZ). Phase B must freeze band.

## Phase A validation

- `hmx_ns1_cpu_test.py`: **9 PASS** (oracle recompute maxabs0,
  predictions, FTZ, negative b-sign-flip, low census).
- host selftest: **16 PASS**; counter audit PASS; disasm audit PASS.
- preflight PASS (6 51; old 50/49/48 exit90).
- `verify.ps1 -Profile Fast` PASS.

skel: 1,146,840 B, sha256
`9cae63d73b2c17de460ee2d516a0c989637e5dce62d288b5c2460d97643ef39f`;
host: 3,206,400 B, sha256
`202ad67b522f118bd13be5f3b7592928f272522fb70c57f4e8b17411283a6dd5`.
Stub unchanged `04539410…`.

No run output exists yet. f32 direct store static note:
[hmx-v81-ns1-f32-store-static-audit.md](../../hmx-v81-ns1-f32-store-static-audit.md).
