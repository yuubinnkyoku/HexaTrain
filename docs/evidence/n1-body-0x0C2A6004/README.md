# n1-body-0x0C2A6004 — N1 revision 2 build and pre-run evidence

Status (2026-12-19): **pre-run evidence plus the single rev2 run record.**
The run ended **`N1_ACC_UNMODELED`** (contract PASS; no retry). Binding registration:
[docs/hmx-v81-n1-acc-probe-device-prereg.md](../../hmx-v81-n1-acc-probe-device-prereg.md)
(revision 2, §16), contract:
[docs/hmx-v81-n1-acc-probe-device-evidence-contract.md](../../hmx-v81-n1-acc-probe-device-evidence-contract.md).
The single run was forbidden until §15 Phase B PASS was recorded (it was).

**Phase B pre-validation is PASS — prereg §16.3 all items:** see
[PREVALIDATION.md](PREVALIDATION.md). The §15/§16 gate condition is recorded.

**Run (2026-12-19): `N1_ACC_UNMODELED`** — contract PASS, all seven
conditions executed, no registered model matches all slots; see
[READINGS.md](READINGS.md) for raw evidence and the per-cell table.

**Phase E post-validation: PASS** — see
[POSTVALIDATION.md](POSTVALIDATION.md). `N1_ACC_UNMODELED` is confirmed.

**Post-run offline disasm audit (device contact 0):** the duplicated
negative half is explained by the omitted `| 1u` bias-set index on
`bias1_reg`; the store/readback path itself is correct. See
[OFFLINE_DISASM_AUDIT.md](OFFLINE_DISASM_AUDIT.md).

This is a **new registration** after rev1's `N1_CONTRACT_FAILED` (wrong-mode
invocation, 0/7 conditions). Same question, same battery, same model and
classification; new branch/schema/stamp/evidence path and a mandatory
pre-gate runner argument self-check.

Mode 48, q=6, **schema `0x0C2A5007`, stamp `0x0C2A6004`**. One invocation
runs seven conditions (B1..B7), 1024 cells × two sign halves each, 14,336
result slots.

## Files

| file | what |
| --- | --- |
| `skel.bin` | N1 rev2 object of record — **67,800 B**, sha256 `6f4fee9d98be3e3110ddbcecac0b8e69c354ff979b614bc6064bd0c26e5c66d3` |
| `skel.sha256` | digest and size |
| `host.sha256` | host exe — **184,304 B**, sha256 `8e10ac16e949a8fa9ce4109d2a734da92935f79a04c9db6d45ec09c8960aba05` |
| `stub.sha256` | unchanged HLOS stub — 8,128 B, sha256 `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1` |
| `audit.txt` | `scripts/audit_hmx_n1_disasm.ps1` output — PASS, 35 checks |
| `disasm-handler.txt` / `nm.txt` | actual V81 object disassembly / symbols |
| `expected-digests.csv` | all 56 pre-registered digests — byte-identical to rev1 |
| `battery-design.csv` | condition list and boundary-mask counts |
| `preflight-pass.txt` | rev2 runner preflight PASS test (gate deliberately skipped for this test via `N1_BODY_PREFLIGHT_ONLY=1`) |
| `preflight-bad.txt` | negative test: temp copy with the old C2 mode argument gives FAIL and exits 90 before gate |

`hmx_n1_cases.h` sha256 `946026db…fdb2f444`, `hmx_n1_expected.h` sha256
`170cd6f0…91da5c01` are byte-identical to rev1. All models, boundaries,
digests, FNV constants and classification are unchanged.

## Rev2 runner preflight

`scripts/run_n1_body.sh` (outer invocation) checks its own `adb ... test 6 48`
line and absence of the old C2 mode argument **before** calling `gate.sh`.
PASS prints the checked line, sets `N1_BODY_INSIDE_GATE=1`, and `exec`s
`gate.sh with --project hexatrain-n1-acc-probe --min-mem 1 -- bash
scripts/run_n1_body.sh`. FAIL exits 90 without any gate acquisition. Do not
wrap the script in another gate call.

## CPU validation and build (Phase A)

- `hmx_n1_independent_test.py`: **164 checks, 0 fail**
- `n1_host_selftest`: **35 checks, 0 fail**; `n1_cpu=PASS`
- `n1_disasm_audit`: **35 checks, 0 fail**; static template ×7 →
  `mxclracc=7 mma=7 convert=14 store=14`; echo reads 4, echo metadata
  writes 2, scalar refill loops 4
- `scripts/verify.ps1 -Profile Fast`: PASS (this rev2 state)

## Stop

The single rev2 session was executed after Phase B PASS. It ended
`N1_ACC_UNMODELED`; rev2 budget is fully consumed, no retry. Rev1 remains
`N1_CONTRACT_FAILED`. See [READINGS.md](READINGS.md); Phase E independent
post-validation PASS (POSTVALIDATION.md).
