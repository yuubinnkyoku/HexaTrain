# TS-1 Phase A result

Date: 2026-12-28 JST. Branch `codex/hmx-ts1-20261228` (from ns-1
closure `0af5d58`). **Phase A complete; zero device contact.**

Mode52, q6, schema `0x0C2A5014`, stamp `0x0C2A6011`. One frozen
fixture (seed `0x7311E3C0117E5EED`), 24 steps, arm P then arm B.

## Implemented

- `scripts/gen_hmx_ts1_fixture.py`: fixture, oracle_p/oracle_b,
  P normal, B normal, corrected B FTZ and fixed-reduction FP32
  predictions.
- `host_tests/hmx_acc_residual_rpc/hmx_ts1_cases.h` and
  `hmx_ts1_expected.h` (generated).
- `hmx_mode52_ts.h`: 24-step closed-loop handler; reuses the ns-1
  rev2 NS5 core, read_actual/read_pair, diagonal constants (all six
  with zero wlo), guard/refill protocol and metadata style. P then B.
- `hmx_ts1_contract.h`, `hmx_ts1_host.h`, `probe_ts1_host_selftest.c`.
- Mode52 wiring in `probe_dsp.c` / `probe_host.c`.
- `scripts/run_ts1_body.sh` (`hexatrain-ts1`, `--min-mem 1`, no
  timeout; stamp/skel/host/stub digest anchors).
- `scripts/audit_hmx_ts1_counters.py`,
  `scripts/audit_hmx_ts1_source_semantics.py`,
  `scripts/audit_hmx_ts1_disasm.py`, `scripts/run_hmx_ts1_cpu.ps1`.
- `hmx-v81-ts1-device-prereg.md` and
  `hmx-v81-ts1-device-evidence-contract.md`.

## Frozen fixture and predictions

Six `<f2` hashes are in `fixture-digests.csv`; all match Vibe's
independent values. Generated header hashes:
cases `cb03bb8d…e3117`, expected `57389571…a4f5d3`.

Frozen endpoints:

| arm | t1 | t24 |
| --- | ---: | ---: |
| P | 2.280308e-4 | 1.630806e-3 |
| B normal | 8.693196e-7 | 9.556245e-6 |
| B FTZ (corrected) | 3.091315e-4 | 1.793771e-3 |
| f32 (report only) | 4.993709e-8 | 4.213033e-7 |

The corrected FTZ model is Vibe-confirmed on 2026-12-28: flush the
subnormal low of all three fixture arrays at load and of every pair
split; preserve high parts. The initial draft FTZ numbers
3.572721e-4 / 2.919664e-3 came from an inconsistent partial fixture
flush and are superseded. The corrected B normal/FTZ separation is
187.7×. P and B normal and all FP32 values matched the instruction's
table.

## Validation actually run

- `python host_tests/hmx_acc_residual_rpc/hmx_ts1_cpu_test.py`:
  **73 checks PASS** (fixture six hashes, oracle recomputation, all
  24-step P/B normal/B FTZ/f32 predictions, symmetric A2, NCA
  transposition need, coefficients, lr-sign negative control,
  interval separation, hard ceiling). Negative lr flip t24
  =3.28852413 (band rejects).
- `python scripts/audit_hmx_ts1_counters.py`: **38 checks PASS**.
  Per-step P: mma35 cvt44 store44 sync114 mx22 recon22/352
  plain35 b30. Per-step B: mma127 cvt88 store88 sync342 mx22
  recon44/704 pro175/2800 mid105/1680 plain22 b3105. Total:
  mma3888 cvt3168 store3168 sync10944 mx1056 recon1584/25344
  pro4200/67200 mid2520/40320 plain1368 b32520. total_sync10946
  (init2).
- `python scripts/audit_hmx_ts1_source_semantics.py`: **15 checks
  PASS**, F1 mutation DETECTED, all six diagonal wlo=zero
  (beta,1.0,-lr,a,b,c), NCA uses its transpose on the weight port
  to realize I·NCA, raw NCA not used directly.
- `probe_ts1_host_selftest`: **20 checks PASS** (contract, count
  blocks, result range, mutation rejection).
- `scripts/audit_hmx_ts1_disasm.py`: **13 checks PASS**.
  run_mode52_ts present; inlined loop gives 12 static mxclracc
  sites, 11 plain_add and 11 b3_add calls, 6 read_actual and 6
  read_pair, 2 init syncht, two bias loads. Shared helpers retain
  their ns-1 properties.
- `TS1_BODY_PREFLIGHT_ONLY=1 bash scripts/run_ts1_body.sh`:
  preflight PASS; one exact `...test 6 52` invocation, old modes
  absent, gate skipped.
- `scripts/verify.ps1 -Profile Fast`: **PASS** (10 PASS / 0 FAIL /
  21 SKIP, 784–787s); the new ts-1 CPU gate is included in
  host-fast-contract. Summary:
  `verify-fast-summary.txt`. Raw CPU/disasm/preflight outputs:
  `cpu-gate.txt`, `disasm-audit.txt`, `runner-preflight.txt`.
- Build via `scripts/build_hmx_d8_skel.ps1 -Stamp 0x0C2A6011 -Out
  ts1-body-r1.so`: PASS. skel 1,168,216B SHA256
  `b769c19536fdc96369d8d2ec83cc3be6acfb2b18517eab407e6eccaf2abb3f5b`;
  host 3,606,304B SHA256
  `0c2bb9b8f0d1e9b89fc6cadaea214d2c8448b02d44aa67b68b593c9643d63c95`;
  stub unchanged `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1`.

## Not done

- No device/gate contact, no body run and no identity call.
- Phase B independent verification by Vibe (fixture/digests,
  lineage, handler semantics, independent loop reimplementation,
  counter enumeration, negative controls, docs) is pending. **Do not
  run until Vibe's Phase B PASS is recorded.**
