# diag5 (`0x0D1A6006`, layout 5) — confirmation run and verdict

Run: one session, one run, no retry. `run_utc.txt` = `2026-12-01T17:15:18Z`.
Stamp `0x0D1A6006`, sentinel `0x0D1A6005` in `metadata[31]` (the sentinel is a
layout constant, not the stamp).

**Verdict: PASS.** Every value in the pre-registration was required before the
run and every one was produced. This closes the operand-FNV blocker; it is **not**
a D8 observation and the critical interval was not present in this binary.

## 1. The binary

| field | value |
| --- | --- |
| file | `skel.bin` (this directory), 39384 B |
| sha256 | `bfbd925f52445a3cfbed95787f4d6bff849765f46e28a36a32c3285d9023a713` |
| on-device digest | same, checked before the run (`D8_DIAG5_DIGEST_OK`) |
| audit | `d8_disasm_audit=PASS mode=diagnostic packs=64 guard=12 mxclracc=0 mma=0 convert=0 store=0`; `pack_source_align=PASS`, sources `0xB400/0xBC00/0xC400/0xCC00` |
| host | `hexatrain_hmx_acc_residual_test` sha256 `3fa41a94…`, `build_id_status=MATCH` |

## 2. Identity and gate

`online_endpoints=1`, `endpoint=192.168.55.15:5555`,
`serialno=324753221196 boot_serialno=324753221196 qemu=` —
`D8_DIAG5_DEVICE_OK`, then `build_id=0x0d1a6006 dsp_build_id=0x0d1a6006
build_id_status=MATCH`, `IDENTITY_OK=PASS`, `RESOURCE_CLEANUP_OK=PASS`.

Lock ownership was asserted before deploying (`D8_DIAG5_LOCK_OK`) because the gate
had been seen stealing a live lock earlier the same night; see
[../npu-gate-incident-20261202](../npu-gate-incident-20261202/README.md).

`gate_status.txt` was captured **after** this session released the lock, so it
shows the next holder (`inkling2`), not this run. It is a point-in-time snapshot
of a shared advisory lock, not a per-run ledger — the same limitation recorded for
diag4.

## 3. The pre-registered readings

Required by the pre-registration §4; observed from `slots.csv` and `meta.csv`.

| reading | required | observed | |
| --- | --- | --- | --- |
| `results[16]` | `0xC6231266` | `0xC6231266` | ✓ |
| `results[17]` | `0x3B2D22D2` | `0x3B2D22D2` | ✓ |
| `results[18]` | `0x8B88609F` | `0x8B88609F` | ✓ |
| `results[19]` | `0xA66AF695` | `0xA66AF695` | ✓ |
| `results[28]` (gate verdict) | `1` | `1` | ✓ |
| `metadata[26]` (failure) | `0` | `0` (`name=NONE`) | ✓ |
| `results[55..58]` (D1 scalar) | = `[16..19]` | equal | ✓ |
| `results[59..62]` (D1 `vmem`) | = `[16..19]` | equal | ✓ |
| `results[63..66]` (D1 `vmemu`) | = `[16..19]` | equal | ✓ |
| `results[75..90]` (ahi head) | `003C 00BC 1000 9000 0800 8800 0000 8000 0000 8000 0000 8000 0000 8000 0000 8000` | byte-identical | ✓ |
| `results[21]` (`base & 127`) | `0` (recorded) | `0` | ✓ |

Thirteen values, zero mismatches. The sharpest single discriminator behaved as
predicted: `results[75]` is `0x003C` (`ahi_local[0]`), where diag4 reported
`0xCB76` (`e3c1_x[1020]`'s low half).

## 4. Supporting readings

| reading | value | meaning |
| --- | --- | --- |
| `metadata[11]` | `0xFDF80000` | `base`, still outside the skel image |
| `metadata[12]` | `1` | C2 write-back calibration passed, so the vector readings are valid |
| `metadata[16]` | `0` | `inside_image` = outside |
| `metadata[17]`, `[18]` | `0`, `0` | both coherence directions passed |
| `metadata[13]`, `[19..22]` | the four FNVs | same values as the slots |
| `metadata[23]`, `[24]` | `0xF5EBD5C5`, `0xF5EBD5C5` | zero-guard pre/post, registered |
| `metadata[29]` | `1` | the handler's gate flag |
| `results[26]` | `0x02020408` | `&hmx_d8_diag_attr` |
| `results[29]` | `0x0035EB58` | `&attr` in `run()`'s frame — **no longer clobbered**, which is the `7067e6d` fix working |

## 5. The one line that is not a pass, and why it is not a failure

```
d8_contract=FAIL first_bad=selector
```

`run_d8_diagnostics` repurposes `metadata[HMX_D8_META_SELECTOR]` for the second
coherence bit (`metadata[18] = (coh >> 1) & 1`), so the host's
registered-selector check cannot pass in a diagnostic build. **diag4's stdout
carries the identical line** (`d8_contract=FAIL first_bad=selector`), and diag4
failed for a different reason entirely (`d8_failure=16 name=FNV`). The
diagnostic payload is the measurement; the registered contract is not expected to
accept it.

Everything else differs between the two runs in exactly the right direction:

| field | diag4 | diag5 |
| --- | --- | --- |
| `d8_host_class` | `D8_CONTRACT_FAILED` | **`D8_CONTRACT_OK`** |
| `d8_failure` | `16` (`FNV`) | **`0` (`NONE`)** |
| `d8_observed_sha256` | (zero payload) | `9fd263c2…` |

## 6. What this establishes and what it does not

**Establishes:** the operand-FNV failure of every previous D8 run was the
misaligned vector load documented in
[hmx-v81-d8-pack-misalignment-cause.md](../../hmx-v81-d8-pack-misalignment-cause.md).
With the four source arrays 128 B aligned, the pack lands the registered tiles,
the handler's gate passes, and **no registered value changed** — the four FNVs,
the fill masks, the offsets, the issued order, the guard and the
critical-interval ban are all untouched.

**Does not establish:** anything about D8. `HMX_D8_DIAG` removes the critical
interval from the translation unit; the audit on this exact binary reports
`mxclracc=0`. The D8 question is now *unblocked*, not answered. Labels unchanged:
`B3_R2_SYNC_UNPROVEN`, `C2 NOT_RUN`, `D8_CONTRACT_FAILED`.
