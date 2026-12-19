# d8-body-0x0D1A6008 — build and run evidence (second D8 body attempt)

Status (2026-12-19): **run executed — verdict PASS, `D8_NO_VIOLATION_OBSERVED`.**
Run record: [READINGS.md](READINGS.md). This directory belongs to the binding
pre-registration [docs/hmx-v81-d8-body-prereg-r2.md](../../hmx-v81-d8-body-prereg-r2.md).

The text below was written before the run (pre-run build evidence; no device
contact then). The run files are listed in READINGS.md.

This is the attempt after the FALSIFIED verdict of `c117515` and the re-analysis
registration `d326800`. It changes two things (re-analysis R-1, R-2) and its
new CPU gates:

- the handler returns the 1,024 slots in decoded cell order `s*32+o`
  (`results[s*32+o] = out[store(s,o)]`);
- the four reference digests are the exact-double accumulation model
  (`safe` → `06e042bc…`; `wlo`/`ahi`/`both` unchanged);
- `run_hmx_d8_sim.ps1` gains `d8_exact_refs` and `d8_digest_selftest`.

No device was contacted to produce anything here.

## What is here

| file | what |
| --- | --- |
| `skel.bin` | the object of record — 34712 B, sha256 `3aa73dc0c7357fda82e0794e07ce7f0a7f2135d1cfd428507326526826cb3b08` |
| `skel.sha256` | that digest and size |
| `host.sha256` | host exe: `build/d8host-body-r2/hexatrain_hmx_acc_residual_test`, 43528 B, sha256 `c63702799b7891e37e3a6af70ecf74f9102600d434c4aedfedc4d554e3650987` |
| `stub.sha256` | HLOS stub: `build/d8host/libhexatrain_hmx_acc_residual.so`, 8128 B, sha256 `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1` (unchanged) |
| `audit-A.txt` … `audit-D.txt` | disassembly audit of `run_mode46_d8_one_trial` on this object, one per condition — 4/4 PASS |
| `disasm-handler.txt` | `hexagon-llvm-objdump -d --no-show-raw-insn --disassemble-symbols=run_mode46_d8_one_trial` of `skel.bin` |
| `nm.txt` | `hexagon-nm -S` of the handler, `build_d8_operands`, the four `*_local` arrays and `e3c1_w/x` |
| `exact-refs.txt` | the four exact-double reference arrays (`hmx_d8_exact_refs_test.py` output), 1024 u16 per name |

## Build

- `scripts/build_hmx_d8_skel.ps1 -Stamp 0x0D1A6008 -Out d8-body-r2.so` — no
  `-Diag`; source state after `d326800` plus the fixes below.
- toolchain: Hexagon SDK 6.6.0.0, HEXAGON_Tools 19.0.07; NDK r27c for the host
  exe (`-DHMX_PROBE_BUILD_ID=0x0D1A6008`).
- non-reproducible as before; `skel.bin` is the object of record.

## Audit (4/4 PASS)

```
d8_disasm_audit_counts mxclracc=1 mma=3 bias=2 convert=1 store=1 vector_stores=4
d8_disasm_audit_pack_source ahi vma=0xA400 size=0x800 misalign=0
d8_disasm_audit_pack_source alo vma=0xAC00 size=0x800 misalign=0
d8_disasm_audit_pack_source whi vma=0xB400 size=0x800 misalign=0
d8_disasm_audit_pack_source wlo vma=0xBC00 size=0x800 misalign=0
d8_disasm_audit_pack_source_align=PASS
d8_disasm_audit_window=SKIPPED no_diag_anchor_in_registered_build
d8_disasm_audit_link=math_plt=0 math_und=0 und=17/26
d8_disasm_audit=PASS packs=64 guard=12 fills=48 mma=3 convert=1 store=1
d8_disasm_audit_scope=real_v81_object symbol=run_mode46_d8_one_trial object=build\d8skel\d8-body-r2.so
```

The audit script is unchanged. A first nested-loop form of the decode readback
changed the compiler's fill-loop register allocation and the audit failed
(`loop_body_address_unresolved`, `fill_count 33/48`); the flat-loop form
`results[i] = out[(i & ~63) + ((i & 31) << 1) + ((i >> 5) & 1)]` (the same
mapping) passes the audit for all four conditions.

## New CPU gates (run_hmx_d8_sim.ps1)

- `d8_exact_refs=PASS` (17 checks): exact-double reference derivation from the
  operand fixture; digests safe `06e042bc…`, wlo/ahi/both unchanged; the old
  float32 model is reproduced and differs for safe at index 260 only.
- `d8_digest_selftest=PASS` (17 checks): the host `d8_observed_sha` over the
  four exact references matches `d8_ref_sha` / `d8_match_reference`; the same
  safe array in raw crouton order hashes to `9c3f35bb…` and matches none (the
  c117515 observation); the old `c9abf30e…` is no longer allowed; the
  store mapping is a bijection.

## Next

§8 independent pre-validation (Phase B) of `docs/hmx-v81-d8-body-prereg-r2.md`
by the second reader, against an independent exact-double model. Until PASS the
run is prohibited. After PASS, the standing approval of 2026-12-19 (§9)
covers one session within its ceiling.
