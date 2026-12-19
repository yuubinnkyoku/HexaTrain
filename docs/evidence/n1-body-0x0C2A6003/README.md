# n1-body-0x0C2A6003 — N1 HMX accumulator-probe build and pre-run evidence

Status (2026-12-19): pre-run evidence **plus the single run record**. The one
session ended **`N1_CONTRACT_FAILED`** (wrong-mode invocation); no N1
condition ran and no retry is allowed. Binding registration:
[docs/hmx-v81-n1-acc-probe-device-prereg.md](../../hmx-v81-n1-acc-probe-device-prereg.md)
(revision 1), contract:
[docs/hmx-v81-n1-acc-probe-device-evidence-contract.md](../../hmx-v81-n1-acc-probe-device-evidence-contract.md).
The single run was forbidden until §15 Phase B PASS was recorded (it was).

**Phase B pre-validation is PASS — 24/24 checks:** see
[PREVALIDATION.md](PREVALIDATION.md). The §15 gate condition is recorded.

**Run (2026-12-19): `N1_CONTRACT_FAILED`** — the runner invoked Mode 47
instead of Mode 48, so no N1 condition ran; see [READINGS.md](READINGS.md).
Mode 48, q=6, schema `0x0C2A5006`, stamp `0x0C2A6003`. One invocation runs
seven battery conditions (B1..B7), each 1024 cells × two sign halves;
14,336 result slots total.

## Files

| file | what |
| --- | --- |
| `skel.bin` | N1 object of record — **67,736 B**, sha256 `3ad460d7ec82b29ba20a61a26450c6efafc85ffcfbe2d476562ebc12e553e1c8` |
| `skel.sha256` | digest and size |
| `host.sha256` | host exe — **184,304 B**, sha256 `24be3bdba5f1ef4774669cce1eb476d12ac10ca81edcb675fc23c1da55b035e6` |
| `stub.sha256` | unchanged HLOS stub — 8,128 B, sha256 `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1` |
| `audit.txt` | `scripts/audit_hmx_n1_disasm.ps1` output — PASS, 35 checks |
| `disasm-handler.txt` | `run_mode48_n1_batch` `hexagon-llvm-objdump` |
| `nm.txt` | `hexagon-nm -S --numeric-sort` |
| `expected-digests.csv` | all 56 expected array SHA-256 values (4 models × 7 conditions × pos/neg) |
| `battery-design.csv` | condition names, descriptions, boundary-mask counts |

Generated source headers in `host_tests/hmx_acc_residual_rpc/`:
`hmx_n1_cases.h` sha256 `946026db…b2f444`, `hmx_n1_expected.h` sha256
`170cd6f0…5c01`.

## Build and CPU gates

- `scripts/gen_hmx_n1_battery.py` regenerates cases/expected/digest CSVs from
  the frozen C2 fixture for B1 and the deterministic synthetic conditions.
  The generator asserts all synthetic target decompositions and the FNV
  constants; the independent audit re-derives all 56 digests.
- `hmx_n1_independent_test.py`: **164 checks, 0 fail** (all models, 56
  digests, boundary mask, M1=M0, B6 diagonal same multiset, B5 single
  product, FNV, C2 anchors, model mismatch totals 61/56).
- `scripts/run_hmx_n1_cpu.ps1`: `n1_cpu=PASS`; host selftest **35 checks,
  0 fail** (contract and all classification branches).
- `scripts/audit_hmx_n1_disasm.ps1`: **35 checks, 0 fail**. Static template
  × 7-iteration loop: `mxclracc=7 mma=7 convert=14 store=14`; echo reads 4,
  echo metadata writes 2, scalar refill loops 4.
- `scripts/verify.ps1 -Profile Fast`: PASS.

## Stop

§15 Phase B PASS was recorded (24/24 checks). The one N1 session was then
executed and ended `N1_CONTRACT_FAILED` because the runner invoked Mode 47
instead of Mode 48. The budget is consumed; no retry. See
[READINGS.md](READINGS.md).
