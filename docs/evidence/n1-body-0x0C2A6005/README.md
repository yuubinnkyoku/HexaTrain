# n1-body-0x0C2A6005 — N1 revision 3 build and pre-run evidence

Status (2026-12-20): **pre-run evidence plus the single rev3 run record.**
The run ended **`N1_ACC_BOUNDARY_DEVIATION_UNMODELED`** (contract PASS; no
retry). Binding registration:
[docs/hmx-v81-n1-acc-probe-device-prereg.md](../../hmx-v81-n1-acc-probe-device-prereg.md)
(revision 3, §17), contract:
[docs/hmx-v81-n1-acc-probe-device-evidence-contract.md](../../hmx-v81-n1-acc-probe-device-evidence-contract.md)
(§9). The single run was forbidden until Phase B PASS was recorded (it was).

**Phase B pre-validation is PASS — prereg §17.3 all six items:** see
[PREVALIDATION.md](PREVALIDATION.md). The §17.3 gate condition is recorded.

**Run (2026-12-20): `N1_ACC_BOUNDARY_DEVIATION_UNMODELED`** — contract
PASS, all seven conditions executed, 28 boundary-only M0 mismatches, zero
non-boundary mismatches; see [READINGS.md](READINGS.md).

**Phase E post-validation: PASS** — see
[POSTVALIDATION.md](POSTVALIDATION.md).
`N1_ACC_BOUNDARY_DEVIATION_UNMODELED` is confirmed.

Revision 3 is a **new registration** after rev2's `N1_ACC_UNMODELED` and the
offline audit (`b5a890f`) that found the rev2 implementation bug. Same
question, battery, models, digests and classifier; new branch/schema/stamp/
evidence path, the one-line bias-set index fix, and the enhanced bias audit.

Mode 48, q=6, **schema `0x0C2A5008`, stamp `0x0C2A6005`**. One invocation
runs seven conditions (B1..B7), 1024 cells × two sign halves each, 14,336
result slots. The positive half is the primary object; rev2 already showed
the negative half exactly matching M0/M1.

## Files

| file | what |
| --- | --- |
| `skel.bin` | N1 rev3 object of record — **67,800 B**, sha256 `915b2cb00da341adb1cd3dc31b752fc67209b7d744c22053858dc34160063c3b` |
| `skel.sha256` | digest and size |
| `host.sha256` | host exe — **184,304 B**, sha256 `24e7909dee9a86b626cef4cd79b4c0fe49d8af2cb55b99a855faf167c2bf337d` |
| `stub.sha256` | unchanged HLOS stub — 8,128 B, sha256 `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1` |
| `audit.txt` | rev3 extended disasm audit — PASS, 37 checks, includes `bias1_set_index_setbit_0` |
| `audit-rev2-negative.txt` | same audit applied to the rev2 object — FAIL, includes `FAIL bias1_set_index_setbit_0` |
| `disasm-handler.txt` / `nm.txt` | rev3 actual V81 object disassembly / symbols |
| `expected-digests.csv` | 56 pre-registered digests — byte-identical to rev1/rev2 |
| `battery-design.csv` | condition list and boundary-mask counts |
| `preflight-pass.txt` / `preflight-bad.txt` | rev3 runner pre-gate `6 48` positive/negative controls |

`hmx_n1_cases.h` sha256 `946026db…fdb2f444`, `hmx_n1_expected.h` sha256
`170cd6f0…91da5c01` are byte-identical to rev1/rev2.

## The single scientific code difference

```c
// hmx_mode48_n1.h (rev3) — C2 rev4 hmx_mode47_c2.h:198 form
bias1_reg = ((uintptr_t)bias1) | 1u;
```

Rev2 omitted `| 1u` so both bias loads hit set0 and `cvt acc(0x0001)` used
the overwritten shape4. Rev3's actual disassembly has
`r2 = setbit(r20,#0x0)` before the two `bias = mxmem2` loads.

## Phase A validation

- `n1_independent_test.py`: **164 checks, 0 fail**; `n1_host_selftest`:
  **35 checks, 0 fail**; `n1_cpu=PASS`.
- rev3 disasm audit: **37 checks, 0 fail**:
  `mxclracc=7 mma=7 convert=14 store=14`, echo reads 4, meta writes 2,
  scalar refill loops 4; `bias1_set_index_setbit_0` PASS.
- rev2 negative control: **FAIL** with `bias1_set_index_setbit_0` (plus
  the expected old version/address mismatches), exit 1.
- runner preflight: PASS line 183 for `... ./hexatrain_hmx_acc_residual_test
  6 48"`; temp copy with 47 exits 90 before gate.
- `scripts/verify.ps1 -Profile Fast`: PASS on retry (total 436.9s, PASS=10
  FAIL=0 SKIP=21) after the first attempt hit a Gradle daemon connection
  failure (infrastructure; unit-tests FAIL with no source change).

## Stop

The single rev3 session was executed after Phase B PASS. It ended
`N1_ACC_BOUNDARY_DEVIATION_UNMODELED`; rev3 budget is fully consumed, no
retry. Rev2 remains `N1_ACC_UNMODELED`, rev1 remains `N1_CONTRACT_FAILED`.
See [READINGS.md](READINGS.md); Phase E post-validation PASS
(POSTVALIDATION.md).
