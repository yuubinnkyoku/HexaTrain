# diag5 (`0x0D1A6006`, layout 5) — confirmation run and verdict

Run: one session, one run, no retry. `run_utc.txt` = `2026-12-01T17:15:18Z`.
Stamp `0x0D1A6006`, sentinel `0x0D1A6005` in `metadata[31]` (the sentinel is a
layout constant, not the stamp).

**Verdict: the physical prediction was confirmed; the pre-registration carried a
defect that this run exposed.** Of the nine rows the pre-registration required,
eight were produced exactly as filed. The ninth (`results[75..90]`, the ahi head)
was mis-transcribed — a byte-order error on its first two words — and matches
only after the correction in §3a. Read literally, the filed table says
FALSIFIED; read as intended, the payload matches it. That distinction is recorded rather than smoothed over,
because a pre-registration is only worth what its literal text is worth.

This closes the operand-FNV blocker; it is **not** a D8 observation and the D8
critical interval is absent from this binary (§1).

## 1. The binary

| field | value |
| --- | --- |
| file | `skel.bin` (this directory), 39384 B |
| sha256 | `bfbd925f52445a3cfbed95787f4d6bff849765f46e28a36a32c3285d9023a713` |
| on-device digest | same, checked before the run (`D8_DIAG5_DIGEST_OK`) |
| audit | `d8_disasm_audit=PASS mode=diagnostic packs=64 guard=12 mxclracc=0 mma=0 convert=0 store=0`; `pack_source_align=PASS`, sources `0xB400/0xBC00/0xC400/0xCC00`. The `mxclracc=0` is the count **inside the audited symbol** `run_mode46_d8_one_trial` |
| host | `hexatrain_hmx_acc_residual_test` sha256 `3fa41a94…`, `build_id_status=MATCH` |

## 2. Identity and gate

`online_endpoints=1`, `endpoint=<redacted-endpoint>`,
`serialno=324753221196 boot_serialno=324753221196 qemu=` —
`D8_DIAG5_DEVICE_OK`, then `build_id=0x0d1a6006 dsp_build_id=0x0d1a6006
build_id_status=MATCH`, `IDENTITY_OK=PASS`, `RESOURCE_CLEANUP_OK=PASS`.

The endpoint address is redacted: `scripts/verify_local.ps1`'s `secret-path-audit`
rejects a raw `ip:port` in any changed file, and it was right to. The identity
evidence does not depend on the address; the serial and the two build ids do the
work. (The same string was already committed in this file's first revision,
which the audit cannot see because it only scans changed files.)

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
| `results[75..90]` (ahi head) | **as filed:** `003C 00BC 1000 9000 …` — **corrected:** `3C00 BC00 1000 9000 0800 8800 0000 8000 0000 8000 0000 8000 0000 8000 0000 8000` | `3C00 BC00 1000 9000 …`, identical to the corrected row | ✓ corrected / ✗ as filed |
| `results[21]` (`base & 127`) | `0` (recorded) | `0` | ✓ |

The sharpest single discriminator behaved as predicted in substance:
`results[75]` is `0x3C00` (`ahi_local[0]`, u16 value 15360), where diag4
reported `0xCB76` (`e3c1_x[1020]`'s low half). Twelve rows match their filed
text; the thirteenth matches only after the byte-order correction below.

### 3a. The one row that did not match as filed, and why the run is not at fault

The pre-registration's `results[75..90]` row read `003C 00BC 1000 9000 …`. The
payload reads `3C00 BC00 1000 9000 …`. `results[75 + i]` is assigned
`(int)a[i]` where `a` is a `const uint16_t *`, so the word holds the u16 VALUE
`0x3C00`; `00 3C` would be its little-endian byte encoding. The declared row is
therefore the first two words written in byte order — but entries 3..16
(`1000 9000 0800 8800 …`) are correct as values, so no single endianness
convention reproduces the row. It is simply mis-transcribed on its first two
entries.

The declaration was self-contradictory from the start: the cause document's
justification for the row cites the ISS line `sim_pack_head ahi 3c00 bc00 1000
9000 …`, which is the corrected order. My verification at the time compared the
payload against the corrected values rather than against the filed text, which is
exactly the mistake a pre-registration exists to prevent. Both the defect and the
verification slip are recorded in worklog §67.

## 4. Supporting readings

| reading | value | meaning |
| --- | --- | --- |
| `metadata[11]` | `0xFDF80000` | `base` (the diagnostic handler repurposes `[10..18]`; this is `META_MMA`'s slot holding `base`), still outside the skel image |
| `metadata[12]` | `1` | C2 write-back calibration passed, so the vector readings are valid |
| `metadata[16]` | `0` | `inside_image` = outside |
| `metadata[17]`, `[18]` | `0`, `0` | both coherence directions passed |
| `metadata[13]` | `0xC6231266` | `fnv_ahi` in the repurposed `META_STORE` slot |
| `metadata[14]`, `[15]` | `0x3C00`, `0xBC00` | `local0`, `local1` — the generator's own capture |
| `metadata[19..22]` | `C6231266 / 3B2D22D2 / 8B88609F / A66AF695` | the four FNVs in their **registered** slots |
| `metadata[23]`, `[24]` | `0xF5EBD5C5`, `0xF5EBD5C5` | zero-guard pre/post, registered |
| `metadata[29]` | `1` | the handler's gate flag |
| `results[26]` | `0x02020408` | `&hmx_d8_diag_attr` |
| `results[29]` | `0x0035EB58` | `&attr` in `run()`'s frame — **no longer clobbered**, which is the `7067e6d` fix working |

## 5. The host's contract block, read precisely

The stdout block needs more care than "one line is not a pass":

```
d8_host_class=D8_CONTRACT_OK
d8_contract=FAIL first_bad=selector
d8_contract_fail=selector
d8_contract_fail=mxclracc
... 18 more ...
d8_label=D8_CONTRACT_FAILED
```

- **`d8_contract=FAIL first_bad=selector` is the only real contract failure.**
  `run_d8_diagnostics` repurposes `metadata[HMX_D8_META_SELECTOR]` for the second
  coherence bit, so a diagnostic payload can never satisfy the registered
  selector check. diag4's stdout carries the identical line, while diag4 failed
  for an unrelated reason (`d8_failure=16`).
- **The 18 following `d8_contract_fail=` lines are vacuous, not 18 findings.**
  `hmx_d8_contract_check` is fail-fast (`if (!c.x_ok) return c;`), so every
  later `_ok` flag is still zero when the first check returns. Printing them as
  failures overstates the damage; the block should be read as "stopped at
  selector".
- **`d8_host_class=D8_CONTRACT_OK` is not "the contract passed".** That function
  looks only at `rpc_status`, the cleanup slot and `metadata[26]`: it means
  execution started, the handler reported `HMX_D8_FAIL_NONE`, and cleanup was
  clean. It says nothing about the registered field checks.
- **`d8_label=D8_CONTRACT_FAILED` is correct and stays.** No D8 result exists in
  this build, so the project label does not move.

The direction of travel between the two runs is still unambiguous:

| field | diag4 | diag5 |
| --- | --- | --- |
| `d8_failure` | `16` (`FNV`) | **`0` (`NONE`)** |
| `d8_host_class` | `D8_CONTRACT_FAILED` | `D8_CONTRACT_OK` (failure/cleanup only) |
| `d8_observed_sha256` | (zero payload) | `9fd263c2…` |
| `metadata[19]` (FNV ahi) | (gate never passed) | `0xC6231266`, the registered value |

## 6. What this establishes and what it does not

**Establishes:** the operand-FNV failure of every previous D8 run was the
misaligned vector load documented in
[hmx-v81-d8-pack-misalignment-cause.md](../../hmx-v81-d8-pack-misalignment-cause.md).
With the four source arrays 128 B aligned, the pack lands the registered tiles,
the handler's gate passes, and **no registered value changed** — the four FNVs,
the fill masks, the offsets, the issued order, the guard and the
critical-interval ban are all untouched.

**Does not establish:** anything about D8. `HMX_D8_DIAG` removes the critical
interval from the D8 handler, and the audit reports `mxclracc=0` **within that
symbol**. The object is not free of the instruction: it holds eight, in
`run_mode43_one_trial` (1), `run_mode44_one_trial` (1), `run_mode45_one_trial`
(2) and `run_one` (4), which this run never dispatches because the host asks for
mode 46. An earlier revision of this file said "the build has no `mxclracc` in it
at all"; that was wrong about the object and is corrected here. The D8 question
is now *unblocked*, not answered. Labels unchanged: `B3_R2_SYNC_UNPROVEN`,
`C2` `NOT_RUN`, `D8_CONTRACT_FAILED`.

## 7. Corrections from the independent review (2026-12-06)

A second implementation, written without compiling the repository's model, was
asked to falsify this record. It confirmed the mechanism arithmetic and found
four defects in the prose, all now fixed:

| # | was | is |
| --- | --- | --- |
| 1 | pre-registration `results[75..90]` = `003C 00BC …`; "`results[75]` is `0x003C`" | values are `3C00 BC00 …`; `0x3C00`. Byte-order error, corrected in the pre-registration §4a and here (§3, §3a) |
| 2 | cause doc mapped the FNV mirrors to `metadata[11..14]` | `metadata[19..22]`. The diagnostic repurposes `[10..18]`; `[11]` is `base`, `[13]` is `fnv_ahi`, `[14]/[15]` are `local0/local1` |
| 3 | "the diagnostic build has no `mxclracc` in it at all" | zero **in the audited D8 handler**; eight elsewhere in the object, in modes this run never dispatches (§6) |
| 4 | "the one line that is not a pass" | one real contract failure (selector, by design) plus 18 vacuous lines from the check's fail-fast return; `d8_host_class=OK` covers only failure/cleanup (§5) |

Two process findings, recorded because they matter more than the typos:

- **A result banner had been added to the pre-registration** after the run
  (`c3eab89`). It is removed; the verdict lives here, and the git history
  (`b0407c3` → `3c8bf10` → the run) is what shows the file predated the run.
- **The post-run verification compared the payload against corrected values**,
  not against the filed row. That is the failure mode a pre-registration exists
  to remove, and it is why the defect survived my own check.

Unchanged: the payload, the binary, the digests, the eight exactly-matching rows,
and the labels. One further limitation, noted by the reviewer: `run_utc.txt` is written
by the runner after the run, so it reads as a release time (9 s before the next
holder acquired), not a start time. It always was that way in this series.
