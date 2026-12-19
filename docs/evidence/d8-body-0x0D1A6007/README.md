# d8-body-0x0D1A6007 — build and run evidence

Status (2026-12-19): **the run was executed (one session) — verdict FALSIFIED.**
Run record and verdict: [READINGS.md](READINGS.md). This directory belongs to
the binding pre-registration
[docs/hmx-v81-d8-body-prereg.md](../../hmx-v81-d8-body-prereg.md): the D8 body
run (mode 46, critical interval present), stamp `0x0D1A6007`.

This file was written before the run (pre-run build/audit evidence, no device
contact); the run record is in READINGS.md and the run files are listed there.

## What is here

| file | what |
| --- | --- |
| `skel.bin` | the object of record — 34712 B, sha256 `1820472bc62833e45515b6ffe0ed75fca1197c560f62b0a386657dcadb696fd2` |
| `skel.sha256` | that digest and size |
| `host.sha256` | host exe: `build/d8host-body/hexatrain_hmx_acc_residual_test`, 43528 B, sha256 `95fc9a967a95481f16e4ddc283c96bd448d863004c32f7203e58172ea6705869` |
| `stub.sha256` | HLOS stub: `build/d8host/libhexatrain_hmx_acc_residual.so`, 8128 B, sha256 `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1` |
| `audit-A.txt` … `audit-D.txt` | disassembly audit of `run_mode46_d8_one_trial` on this object, one per condition |
| `disasm-handler.txt` | `hexagon-llvm-objdump -d --no-show-raw-insn --disassemble-symbols=run_mode46_d8_one_trial` of `skel.bin` |
| `nm.txt` | `hexagon-nm -S` of the handler, `build_d8_operands`, the four `*_local` arrays and `e3c1_w/x` |

## Build

- `scripts/build_hmx_d8_skel.ps1 -Stamp 0x0D1A6007 -Out d8-body.so` — **no**
  `-Diag` (this is the registered build; the script's registered path does a
  single link because the diagnostic anchor code is compiled out without
  `HMX_D8_DIAG`).
- source state `3b5e7a6`; the DSP source files and the contract header are
  unchanged since the diag5 source commit `d42667d`.
- toolchain: Hexagon SDK 6.6.0.0, HEXAGON_Tools 19.0.07; `qaic` from the same
  SDK for the IDL files (`build/d8gen`); NDK r27c
  `aarch64-linux-android21-clang` for the host exe.
- the host exe is rebuilt for this stamp: `-DHMX_PROBE_BUILD_ID=0x0D1A6007`
  (it embeds the expected id; the diag5 night showed a diag4 host is refused).
  It is linked against the stub by name (`-L build/d8host -lhexatrain_hmx_acc_residual`)
  so that `DT_NEEDED` is `libhexatrain_hmx_acc_residual.so`, not a path.
- the stub and the host exe were rebuilt because `build/` was gone in this
  checkout. Their SHA-256 values are recorded above; they differ from diag5's
  artifacts (which were never committed). The IDL and the qaic recipe are the
  same.

The skel is **not reproducible** between builds. `skel.bin` here is the object
of record; a rebuild is not a substitute.

## Audit of this exact object — 4/4 PASS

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
d8_disasm_audit_scope=real_v81_object symbol=run_mode46_d8_one_trial object=build\d8skel\d8-body.so
```

The critical interval is present (mxclracc=1, mma=3, convert=1, store=1 in the
handler), guard=12, all three fill blocks present (fills=48; the per-condition
mask is branch-selected and is checked in metadata[16]), and the four pack
sources are 128 B aligned in this object (the `aligned(128)` fix is in).

`d8_disasm_audit_window=SKIPPED` is expected here: the diagnostic image-window
test exists only with `HMX_D8_DIAG`. The scope line says what was actually
audited (a real V81 object, not a text fixture).

The build/audit commands and their outputs are reproducible from the script;
the committed audit files are the output for the four conditions.

## Run outcome (2026-12-19) — see READINGS.md

- Phase B pre-validation PASS: [PREVALIDATION.md](PREVALIDATION.md); §9 budget
  approved by the owner; Phase D executed.
- Gate ACQUIRE 11:32:01 JST → RELEASE 11:32:16 JST. Identity PASS, digests
  matched. Condition A (q=6) ran and returned `d8_contract=PASS` but its digest
  matched none of the four references: `d8_label=D8_CONTROL_ANOMALY`.
  The stop rule ended the session after A; **B/C/D were not run**. Verdict
  **FALSIFIED** per §5. No retry.
- Post-run files: `READINGS.md`, `identity.txt`, `A-stdout.txt`, `A-slots.csv`,
  `A-meta.csv`, `run_utc.txt`, `session.txt`, `gate_status.txt` (post-session
  snapshot), `gate_audit_excerpt.txt`.
- Not produced because the stop-rule exit skipped the script's evidence block:
  `device_dir.txt`, an in-lock gate status, and `end_utc` in `run_utc.txt`.
  No `B-*`/`C-*`/`D-*` files exist (those conditions were not run).
