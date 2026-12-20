# fulltile-body-0x0C2A6006 — B3+R2 full-tile rev1 build / pre-run evidence

Status (2026-12-20): **Phase A registration + Phase B PASS record + the
single run record. The run ended `B3_R2_OPERAND_SUPPLY_BLOCKED` (contract
failure, no retry).** Binding prereg:
[docs/hmx-v81-fulltile-device-prereg-rev1.md](../../hmx-v81-fulltile-device-prereg-rev1.md);
contract:
[docs/hmx-v81-fulltile-device-evidence-contract.md](../../hmx-v81-fulltile-device-evidence-contract.md).
One Mode 49 invocation runs Subcase P then B; 6144 result slots, 56
metadata words, schema `0x0C2A5009`, stamp `0x0C2A6006`.

This is the device registration built on the frozen CPU prereg
`docs/hmx-v81-b3-r2-full-tile-prereg.md` and N1 rev3's allowed-set lesson.
The old frozen f32-chain expected bits remain provenance and are NOT the
gate; the gate is the per-cell exact-double allowed set in
`hmx_ft_expected.h` and prereg §4.

## Files

| file | what |
| --- | --- |
| `skel.bin` | Mode49 object of record — **84,856 B**, sha256 `7e77438964104534ee13bef5501fb683c73c33643210a7d7caae423d8edbf2c5` |
| `host.sha256` | host exe — **221,992 B**, sha256 `50f6de46623260d2c32acb0e64d7e5441672443fe5e72c919afa23beff502c54` |
| `stub.sha256` | unchanged HLOS stub — 8,128 B, sha256 `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1` |
| `audit.txt` | Mode49 V81 disasm audit — 25 checks PASS |
| `audit-negative-bias.txt` | one-text-mutation negative control: removes the bias-set `setbit`; audit FAIL |
| `disasm-handler.txt` / `nm.txt` | actual V81 object disassembly / symbols |
| `boundary-band.serialized` | 2048 B; P then B 1024 B masks |
| `allowed-sets.serialized` | 24576 B; P then B, 6 u16 LE per cell `(mask,p0,p1,n0,r0,r1)` |
| `boundary-band.csv`, `allowed-sets.csv` | human-readable tables |
| `policy-digests.csv` | six frozen CPU digests + boundary/allowed digests |
| `preflight-pass.txt` | rev1 runner preflight PASS (L186, mode49, old args absent) |
| `preflight-bad48.txt` / `preflight-bad47.txt` | old-argument copy → FAIL exit90, no gate |

## Validation (Phase A, CPU-only)

- generator: `python scripts/gen_hmx_ft_policy.py` — boundary counts
  **[423,523]**, boundary digest `e251d3aa…c55e07`, allowed digest
  `ce89e427…71696e3`, oracle digest `5f61ff94…ada02c0`.
- independent Python audit `hmx_ft_independent_test.py`: **20 checks 0
  fail**, `ft_independent=PASS`; includes mask/candidate reconstruction
  and one-cell negative control (`DETECTED differences=1`).
- host contract/classifier selftest: **35 checks 0 fail**,
  `ft_host_selftest=PASS`.
- disasm audit: **25 checks 0 fail**: mxclracc=2 mma=4 convert=4 store=4
  vsub=2 syncht=14 bias_loads=2; bias1 set-index check PASS. Negative
  control exits 1 with `FAIL bias1_set_index_setbit_0`.
- `scripts/run_hmx_ft_cpu.ps1`: `ft_cpu=PASS`.
- `scripts/verify.ps1 -Profile Fast`: PASS (this rev1 state).
- runner preflight: PASS at L186 with exact `... test 6 49"`; modified
  copies with 6 48 or 6 47 fail before gate (exit 90).
- CPU prereg simulator's frozen digests remain asserted; its fault suite
  remains fail-closed (unchanged existing CPU gate).

## Next

Vibe independent Phase B (branch/lineage, frozen operands/digests, exact
boundary/candidate reconstruction, actual V81 object audit and
positive/negative controls, preflight, hashes). **No device contact until
Phase B PASS is recorded.** Budget: 1 build / 1 session / 1 attempt /
0 retry; §0 gate project `hexatrain-fulltile-rev1`.

**Phase B pre-validation: PASS** — see [PREVALIDATION.md](PREVALIDATION.md).
The host-size typo in this README is corrected to 221,992 B in that record
commit; the sha256 was always correct.

## Stop

The one full-tile rev1 session was executed after Phase B PASS. It ended
**`B3_R2_OPERAND_SUPPLY_BLOCKED`** at the contract `stream_counts` gate
(`midkernel_tiles=4` reported vs registered 3; a DSH counter bookkeeping
bug). **No numeric interpretation, no retry; budget consumed.** See
[READINGS.md](READINGS.md). Phase E independent post-validation PASS
([POSTVALIDATION.md](POSTVALIDATION.md)); the terminal class is confirmed.
