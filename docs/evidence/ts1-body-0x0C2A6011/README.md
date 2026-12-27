# ts1-body-0x0C2A6011 — TS-1 24-step closed-loop training-step probe

Status (2026-12-28 JST): **Phase E complete — ts-1 closed.
Official terminal `B3_R2_TRAINSTEP_CONTRACT_FAILED` (sentinel
collision), no retry.**
Branch `codex/hmx-ts1-20261228` from ns-1 closure head
`0af5d58`. Mode **52**, q6, schema **`0x0C2A5014`**, stamp
**`0x0C2A6011`**.

**Phase A: PASS. Phase B: PASS** (Vibe independent verification,
Knowledge §122; see [PREVALIDATION.md](PREVALIDATION.md)). The one
authorized body session ran once; its frozen contract failed on two
legitimate `0xA5A5` f16 result bits (sentinel collision). The official
terminal is **`B3_R2_TRAINSTEP_CONTRACT_FAILED`**; no numeric band
verdict is declared and no retry is allowed. See
[PHASE_D_RESULT.md](PHASE_D_RESULT.md). **Phase E is complete**
(Vibe independent post-validation, Knowledge §123; see
[POSTVALIDATION.md](POSTVALIDATION.md)). The terminal remains
CONTRACT_FAILED; the non-gating diagnostic is not a PASS verdict.

Binding documents:
[prereg](../../hmx-v81-ts1-device-prereg.md) and
[evidence contract](../../hmx-v81-ts1-device-evidence-contract.md).

## Frozen files in this directory

| file | content |
| --- | --- |
| `fixture-digests.csv` | six `<f2` fixture SHA-256 values plus generated header hashes |
| `pred-table.csv` | 24-step predicted relL2 for P, B normal, B FTZ and FP32 (reference only) |
| `low-census.csv` | per-step B low-part zero/subnormal census |
| `PHASE_A_RESULT.md` | DSH Phase A implementation/audit summary |
| `PREVALIDATION.md` | Vibe Phase B independent verification: PASS |
| `PHASE_D_RESULT.md` | Phase D run: official contract FAIL, sentinel detail, non-gating diagnostic |
| `POSTVALIDATION.md` | Vibe Phase E independent verification; terminal remains CONTRACT_FAILED |
| `body-stdout.txt`, `body-slots.csv`, `body-meta.csv` | raw Phase D output and metadata |
| `session.txt`, `identity.txt`, `run_utc.txt`, `gate_status.txt` | run/identity/timing/gate evidence (endpoint redacted) |
| `session-gate-abort1.txt`, `session-gate-abort2.txt` | pre-session GATE_MEM_LOW aborts, no body |
| `body-digests.csv` | SHA-256 anchors for post-redaction run evidence |

The six fixture digests are the ones supplied by Vibe and independently
reproduced by DSH:

- w0_p/w0_h: `cd914728…ac1e`, w0_l: `a1b57e35…7020`
- a2_p/a2_h: `dbf43f6e…97bf`, a2_l: `b4ab2b90…4a0e`
- nca_p/nca_h: `f0b9dffd…f291`, nca_l: `d6a0622d…e191`

`w0_p==w0_h`, `a2_p==a2_h`, `nca_p==nca_h` by construction. Full
values are in `fixture-digests.csv`.

## Phase A key facts

- Fixture seed `0x7311E3C0117E5EED`; six fixture hashes match.
- 24 steps, both arms, `buf_0=0`, W persistent state; arm P then arm B.
- Result: 73,728 ints = 24*(P 1024 + B hi 1024 + B lo 1024); layout
  0 / 24576 / 49152.
- Metadata: 1024 ints. Per-step count blocks: P 96..479, B 480..863;
  P cumulative 64..76, B cumulative 80..92.
- Per-step counts: P 35 MMA, 44 CVT, 44 STORE, 114 SYNC, 22 MX and
  22 recon loops; B 127 MMA, 88 CVT, 88 STORE, 342 SYNC, 22 MX, 44
  recon loops, 175/2800 prologue, 105/1680 midkernel, 22 MMA plain,
  105 MMA B3. Both arms total 3888 MMA, 3168 CVT, 3168 STORE,
  10944+2 SYNC, 1056 MX.
- Frozen prediction endpoints: P t1 2.280308e-4 / t24 1.630806e-3;
  B normal 8.693196e-7 / 9.556245e-6; B FTZ (corrected)
  3.091315e-4 / 1.793771e-3; f32 (report only) 4.993709e-8 /
  4.213033e-7.
- Band: `[pred/3,3*pred]` at all 24 steps both arms. B PASS requires
  all 24 normal or all 24 FTZ (188× separated at t24). P hard
  ceiling: final relL2 <0.05.
- Negative controls: lr sign flip gives t24 3.28852 (rejected); F1
  diagonal-wlo=ident mutation is DETECTED by the source audit.
- Build: skel 1,168,216B SHA256
  `b769c19536fdc96369d8d2ec83cc3be6acfb2b18517eab407e6eccaf2abb3f5b`;
  host 3,606,304B SHA256
  `0c2bb9b8f0d1e9b89fc6cadaea214d2c8448b02d44aa67b68b593c9643d63c95`;
  stub unchanged `04539410…506b1`.
- CPU gate PASS: fixture/oracle/model 73 checks, counter audit 38,
  source semantics 15 + mutation sensitivity, host selftest 20.
  Disasm audit PASS.

No `session.txt`, `body-stdout.txt`, `body-slots.csv`, `body-meta.csv`
or identity file exists yet: they are produced only by the single
authorized run after Phase B PASS.
