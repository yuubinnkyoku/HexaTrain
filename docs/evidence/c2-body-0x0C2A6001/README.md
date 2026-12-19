# c2-body-0x0C2A6001 — C2 Mode 47 build and pre-run evidence (revision 3)

Status (2026-12-19): **Phase A pre-run evidence only — no device has been
contacted for this object.** Binding pre-registration:
[docs/hmx-v81-cand-c-c2-device-prereg.md](../../hmx-v81-cand-c-c2-device-prereg.md)
(revision 3). The run is prohibited until §15 (Phase B) pre-validation PASS is
recorded and the standing owner approval (worklog §72) is in force.

**Phase B pre-validation is PASS — 34 checks, 0 fail:** see
[PREVALIDATION.md](PREVALIDATION.md). The §15 gate condition is recorded.

**Run (2026-12-19): `C2_PREREG_CONTRACT_FAILED`** — see
[READINGS.md](READINGS.md). The contract gate failed at `vtcm_guard`; no
numeric interpretation and no retry.

This is the first C2 DSP implementation. It uses **Mode 47**, q = 6, schema
`0x0C2A5004`, stamp `0x0C2A6001`; Mode 46 belongs to D8 and is not reused.
The expected P is the exact-double array `f0d5969d…` (the f32 array
`82107d6e…` is CPU-model history); X is unchanged.

## What is here

| file | what |
| --- | --- |
| `skel.bin` | the object of record — 34,872 B, sha256 `a2458f601f3a7eebf5bc85269444f7e24826dab3e6a62505844623e6446e555f` |
| `skel.sha256` | that digest and size |
| `host.sha256` | host exe `build/c2host/hexatrain_hmx_acc_residual_test`, 56,520 B, sha256 `36dd6e097ba4f093b6d7b76268db26e26311aed1c0e4c114c83971e8d9364e50` |
| `stub.sha256` | HLOS stub `build/c2host/libhexatrain_hmx_acc_residual.so`, 8,128 B, sha256 `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1` (unchanged) |
| `audit.txt` | output of `scripts/audit_hmx_c2_disasm.ps1` on `skel.bin` — PASS, 68 checks |
| `disasm-handler.txt` | `hexagon-llvm-objdump -d --no-show-raw-insn --disassemble-symbols=run_mode47_c2_one_trial` |
| `disasm-build-operands.txt` | same for `hmx_c2_build_operands` (first pack and two-input builder) |
| `disasm-pack-tile.txt` | same for `hmx_c2_pack_tile` |
| `nm.txt` | `hexagon-nm -S --numeric-sort` of the skel |

## Build

- `scripts/build_hmx_d8_skel.ps1 -Stamp 0x0C2A6001 -Out c2-body.so` — no
  `-Diag`; source state after the rev3 Mode 47 commit. The generated IDL
  sources were the unchanged build/d8gen set.
- toolchain: Hexagon SDK 6.6.0.0, HEXAGON_Tools 19.0.07; NDK r27c
  `aarch64-linux-android21-clang` for the host exe with
  `-DHMX_PROBE_BUILD_ID=0x0C2A6001`.
- The host exe links the unchanged stub `libhexatrain_hmx_acc_residual.so`
  and libcdsprpc. Build is not byte-reproducible; `skel.bin` is the object of
  record.

## Audit (PASS, 68 checks)

```
c2_disasm_audit_counts mxclracc=1 mma=1 convert=2 store=2 vector_stores=94 vector_stores_pre_critical=78
c2_disasm_audit_vector_loops=16,16,15,26,16 direct_stores=5 untouched_zero_fill_vectors=42
c2_disasm_audit_checks=68 fail=0
c2_disasm_audit=PASS
c2_disasm_audit_scope=real_v81_object symbol=run_mode47_c2_one_trial object=build\d8skel\c2-body.so
```

The audit reads the actual V81 object, not the C source: one `mxclracc`, one MMA
packet, two Convert (Rs `0x0001` → `0x1000`), two Stores to the same
`X = base+0x1800`, and exactly one 16-iteration 128 B load/store copy loop
between the stores. No `syncht`/barrier/call/scalar read appears between
Store #1 and Convert #2. The prologue has 78 vector stores including the
**42 × 128 B = 5,376 B** untouched zero-fill (loops 15, 1, 26); the pack paths
are two 16-vector packs. Pack sources, `hmx_c2_act_local`, `hmx_c2_wgt_local`
and the L2 arena are checked against `nm` VMAs for 128 B alignment.

## CPU gates (run_hmx_c2_rev3_cpu.ps1)

- `c2_exact_refs=PASS` (8 checks): exact-double P `f0d5969d…`; f32 history
  `82107d6e…`; X `3fcddb24…`; only cell 260 differs (f32 `0x27D4` → exact
  `0x27D5`); X chain-invariant.
- `c2_digest_selftest=PASS` (11 checks): the host SHA path on decoded P/X
  equals the registered digests; the same exact P in raw store-crouton order
  hashes to `f16b548e…` (X `0e908149…`) and is rejected (negative control);
  the embedded expected arrays equal the Python reference dump.
- `c2_host_selftest=PASS` (53 checks): the Mode 47 contract gate (all
  packed fields and every one-field mutation), the address-gate value 0x1F,
  and every §9 terminal classifier branch.
- `c2_rev3_cpu=PASS` wraps the three gates and is wired into the Fast
  `run_host_contract_tests.ps1` after the B3/R2 simulator.
- `scripts/verify.ps1 -Profile Fast`: **PASS** (total 415.8 s; PASS=10
  FAIL=0 SKIP=21; host-fast-contract 351.9 s).

## Next

§15 independent pre-validation (Phase B) of the revision-3 registration by
the second reader. **No run is permitted until that PASS is recorded.**
After it, the standing approval of 2026-12-19 (worklog §72) covers one
session within its ceiling: 1 build / 1 session / 1 attempt / 0 retry.
