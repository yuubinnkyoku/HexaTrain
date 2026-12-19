# c2-body-0x0C2A6002 — C2 Mode 47 revision 4 build and pre-run evidence

Status (2026-12-19): **Phase A pre-run evidence only — no device has been
contacted for this object.** Binding pre-registration:
[docs/hmx-v81-cand-c-c2-device-prereg.md](../../hmx-v81-cand-c-c2-device-prereg.md)
(revision 4). The run is prohibited until §15 (Phase B) pre-validation PASS is
recorded.

**Phase B pre-validation is PASS — 34 checks, 0 fail:** see
[PREVALIDATION.md](PREVALIDATION.md). The §15 gate condition is recorded.

**Run (2026-12-19): `C2_MINIMAL_SEQUENCE_SUPPORTED`** — see
[READINGS.md](READINGS.md). Contract PASS, guards intact, echo
`0x5A5A5A5A` both, cell 260 = in-set `0x27D6`, match 1,024/1,024.

Revision 4 is a new registration after the rev3 run ended
`C2_PREREG_CONTRACT_FAILED`. It adds only:

- guard fill landing echo (`w29`/`w31`, diagnostic, **not a gate**) plus the
  scalar re-fill (4 × 32 `memw`) after the unchanged rev3 vmem fill group;
- the registered cell-260 allowed positive set `{0x27D5, 0x27D6}`.

Mode 47 and q=6 are unchanged. Schema is `0x0C2A5005`, stamp `0x0C2A6002`.

## What is here

| file | what |
| --- | --- |
| `skel.bin` | object of record — 34,936 B, sha256 `bf4565324d3e93ac8a1babe74dcd9d7c6de5f7e074d836dd0c399f2c4a386759` |
| `skel.sha256` | digest and size |
| `host.sha256` | host exe `build/c2host/hexatrain_hmx_acc_residual_test`, 56,680 B, sha256 `008495c1585f91d571f7ad7896005559414191a2db1a311197dc4bb5b6bf0dba` |
| `stub.sha256` | HLOS stub, 8,128 B, sha256 `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1` (unchanged) |
| `audit.txt` | `scripts/audit_hmx_c2_disasm.ps1` output — PASS, 85 checks |
| `disasm-handler.txt` | `run_mode47_c2_one_trial` from `hexagon-llvm-objdump` |
| `disasm-build-operands.txt` / `disasm-pack-tile.txt` | two pack symbols |
| `nm.txt` | `hexagon-nm -S --numeric-sort` of the skel |

## Build

- `scripts/build_hmx_d8_skel.ps1 -Stamp 0x0C2A6002 -Out c2-body-r4.so` — no
  `-Diag`; rev4 source state. Hexagon SDK 6.6.0.0 / HEXAGON_Tools 19.0.07;
  host via NDK r27c with `-DHMX_PROBE_BUILD_ID=0x0C2A6002`.
- Build is not byte-reproducible; `skel.bin` is the object of record.

## Audit (PASS, 85 checks)

```
c2_disasm_audit_rev4 echo_reads=4 echo_meta_writes=2 scalar_refill_loops=4 scalar_refill_memw=128
c2_disasm_audit_counts mxclracc=1 mma=1 convert=2 store=2 vector_stores=94 vector_stores_pre_critical=78
c2_disasm_audit_vector_loops=16,16,15,26,16 direct_stores=5 untouched_zero_fill_vectors=42
c2_disasm_audit_checks=85 fail=0
c2_disasm_audit=PASS
```

The rev3 audit items are unchanged: one `mxclracc`, one MMA packet, two
Convert (Rs `0x0001` → `0x1000`), two Stores to the same `X = base+0x1800`,
one 16-iteration 128 B load/store copy loop between the stores, no
sync/barrier/call/scalar read in `[mxclracc, Store #2]`, 78 pre-critical
vector stores, and the 42 × 128 B = 5,376 B untouched zero-fill.

Revision 4 additions confirmed on the actual object: after the pre-echo
`syncht` there are exactly **4 scalar word loads** of the guards and **2
metadata writes** to w29/w31; then **4 scalar refill loops of count 32**, one
`memw` store per iteration (128 `memw` total), after the echo and before the
following `syncht` and `mxclracc`.

## CPU gates

- `b3_r2_checks=12844 fail=0` (7 new cell-260 allowed-set checks);
  `c2_exact_refs=PASS` (8), `c2_digest_selftest=PASS` (11),
  `c2_host_selftest=PASS` (62), `c2_rev4_cpu=PASS`.
- class 260 cases: `0x27D6` in-set → match 1,024/1,024 / SUPPORTED;
  `0x27D4` and `0x27D7` out-of-set → unexplained 1 / CAUSE_INCONCLUSIVE.
- `c2_digest_match p` remains 0 for `0x27D6`; digest is reported but not a gate.
- `scripts/verify.ps1 -Profile Fast`: **PASS** (total 1,037.3 s; PASS=10
  FAIL=0 SKIP=21; host-fast-contract 944.8 s).

## Next

§15 independent pre-validation (Phase B) by the second reader. **No device
contact until its PASS is recorded.** After PASS the standing approval of
2026-12-19 (worklog §72) covers the single rev4 session: 1 build / 1 session /
1 attempt / 0 retry.
