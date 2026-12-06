# diag5 confirmation run — binding pre-registration

Status: **binding.** Written before the run, committed before the run. The
prediction this run exists to test is fixed in
[hmx-v81-d8-pack-misalignment-cause.md](hmx-v81-d8-pack-misalignment-cause.md) §6
and is not restated differently here.

## 1. What this run is, and is not

It is **one** diagnostic run of the fixed build, to test the single claim of the
cause document: that the operand-FNV gate failed because the pack read its source
from `src & ~127`, and that making the four source arrays 128 B aligned makes the
gate pass **without any registered value changing**.

It is **not** a D8 observation. `HMX_D8_DIAG` removes the critical interval from
the D8 handler; the audit on the exact binary to be deployed reports
`mxclracc=0 mma=0 convert=0 store=0` **for that symbol**. The interval is absent
from the trial, not merely unreached. (The object still contains eight
`mxclracc` instructions in modes 43/44/45 and `run_one`, which a mode-46 run
never dispatches; an earlier revision of this paragraph said the build had none
"at all", which was wrong about the object — corrected 2026-12-06.)

## 2. The binary

| field | value |
| --- | --- |
| stamp | `0x0D1A6006` |
| file | `build/d8skel/diag5-confirm.so` |
| size | 39384 B |
| sha256 | `bfbd925f52445a3cfbed95787f4d6bff849765f46e28a36a32c3285d9023a713` |
| source | `d42667d` working tree (the `aligned(128)` commit + the docs after it) |
| audit | `d8_disasm_audit=PASS mode=diagnostic packs=64 guard=12 mxclracc=0`, `pack_source_align=PASS`, sources `0xB400/0xBC00/0xC400/0xCC00` |

The build is **not reproducible** between invocations (worklog §45.5; two
consecutive builds of this same source differ in SHA at the same size). The file
above is therefore the object of record: it is the one that is deployed, the one
the digest check compares against, and the one committed to evidence. A rebuild
is not a substitute for it and must not be substituted during the run.

Host side, rebuilt for this stamp. The first attempt deployed diag4's host
executable and the identity run refused it
(`build_id=0x0d1a6005 dsp_build_id=0x0d1a6006 build_id_status=MISMATCH`,
`identity_fail=BUILD_ID`) — the build id is compiled into the host binary, so the
host is not "unchanged" across stamps. The rebuild differs from the diag4
executable in **3 bytes** and reproduces the same NEEDED list.

| field | value |
| --- | --- |
| file | `build/d8host5/hexatrain_hmx_acc_residual_test` |
| size | 43528 B |
| sha256 | `3fa41a94c2e1f33926b6eff95d35b0100d1a8775bd74ecb14442d1b35cbaf0f8` |
| built with | `aarch64-linux-android21-clang` (NDK r27c), `-O2 -std=gnu11 -DHMX_PROBE_BUILD_ID=0x0D1A6006`, `-I<sdk>\incs -I<sdk>\incs\stddef -I<sdk>\incs\stdint -Ibuild\d8gen`, linked against `build/d8host/libhexatrain_hmx_acc_residual.so` and `<sdk>\ipc\fastrpc\remote\ship\android_aarch64\libcdsprpc.so` |
| stub | `build/d8host/libhexatrain_hmx_acc_residual.so`, 7968 B, sha256 `f69f918af6540cf37d555b6a2ad0f69759305b48c303302a8e3b1be0a19f00eb` |

## 3. Protocol

One NPU gate acquisition, one run, **zero retries**. Order inside the gate:
Tier 2 identity (exactly one online endpoint, `ro.serialno == ro.boot.serialno`,
not an emulator) → deploy → on-device `sha256sum` against §2 → identity run
(`-strict-build-id`, `build_id_status=MATCH`) → the single diagnostic run → pull
evidence into `docs/evidence/diag5-0x0D1A6006/`.

No `--timeout` on the gate: the wait policy is to block until acquired.

### 3a. Scheduling safeguards (added 2026-12-02 01:05, before the run)

The gate was found held by another project with the device at **176 MB
MemAvailable** (and `status` reporting a `token` for a *different* project than
the one holding the lock — reported, not acted on). A run started into that has a
live chance of `HAP_compute_res_acquire` failing, which diag3 already
experienced; a failed acquisition would consume the one session for nothing.

Two safeguards, neither of which touches any declared reading or verdict:

1. The gate is acquired with a memory floor, so the lock is taken only once the
   device has recovered. **Amended 01:58:** the floor was set to 4 GB, but with
   the lock held the device trended 4.3 → 3.9 → 3.4 GB and never recovered, so
   holding the lock was blocking every other project for nothing. The gate is
   now acquired with `--min-mem 1` and the run's own pre-flight (below) is the
   real gate. Lowering a floor does not weaken any safety condition: the run
   still refuses to start below 1 GB.
2. The run script re-checks `/proc/meminfo` **before deploying anything** and
   exits 13 if `MemAvailable < 1 GB`. That is a refusal to start, not a run, so
   it does not violate "one run, zero retries"; nothing was uploaded and no
   probe was issued.
3. The run script **asserts lock ownership** before deploying (exit 15 if
   `gate.sh status` does not name this project). Added after the first attempt
   exposed a steal race in `gate.sh`; see
   [evidence/npu-gate-incident-20261202](evidence/npu-gate-incident-20261202/README.md).
   A steal can only land in the window between `mkdir` and the heartbeat write,
   so an ownership check one second later detects it; the heartbeat is fresh
   afterwards, so no further steal can fire during the run.

## 4. Declared readings

Pass requires **all** of the following. Every value is from the cause document
§6; none is chosen after seeing the run.

| slot | required |
| --- | --- |
| `results[16]` | `0xC6231266` |
| `results[17]` | `0x3B2D22D2` |
| `results[18]` | `0x8B88609F` |
| `results[19]` | `0xA66AF695` |
| `results[28]` | `1` |
| `metadata[26]` | `0` |
| `results[55..58]` | equal to `results[16..19]` |
| `results[59..62]`, `results[63..66]` | equal to `results[16..19]` |
| `results[75..90]` | `3C00 BC00 1000 9000 0800 8800 0000 8000 0000 8000 0000 8000 0000 8000 0000 8000` |

`results[21] = base & 127` is expected to be `0`; it is recorded, not required
(it has been 0 in every run so far).

The sharpest single discriminator is `results[75]`: `0xCB76` before the fix,
`0x3C00` after. A run that reports the four registered FNVs but repeats `0xCB76`
would be internally inconsistent and is a fail, not a near-miss.

### 4a. Post-run correction to this table (2026-12-06)

As committed before the run (`b0407c3`, amended pre-run in `c181348`, `085b44a`,
`8ed0cf0`, `3c8bf10`), the `results[75..90]` row read `003C 00BC ...`, and the
sentence above said `0x003C`. **Both were wrong: a byte-order error on the first
two words.** `results[75+i]` is assigned `(int)a[i]` from a `uint16_t *`, so it
holds the u16 VALUE `0x3C00`, not its little-endian bytes `00 3C`. The file's own
justification contradicted the table — §6 of the cause document quotes the ISS
`sim_pack_head ahi` line as `3c00 bc00 1000 9000`, which is the same sequence in
the correct order.

The payload (`docs/evidence/diag5-0x0D1A6006/slots.csv`) reads
`3C00 BC00 1000 9000 ...`, so **under this table's literal terms the run is
FALSIFIED, and under its stated intent it is confirmed.** The defect is in the
declaration, not the run: the declared sequence decodes to `0x3C00` when read as
the little-endian bytes of the u16 words that `a[i]` produces, and no single
endianness convention reproduces entries 3..16 of the declared row. Recorded
rather than quietly fixed; see `evidence/diag5-0x0D1A6006/READINGS.md` §7 and
worklog §67.

## 5. Verdicts

| verdict | condition |
| --- | --- |
| **PASS** | every row in §4 holds, and the run is valid |
| **FALSIFIED** | any row in §4 does not hold, with the run valid |
| **INVALID, discard** | gate exit 74 (`GATE_LOST`), identity failure, on-device digest mismatch, `build_id_status != MATCH`, or more than one diagnostic run executed |

A FALSIFIED verdict falsifies the cause document. It does not get a second run in
this session: the next step would be to re-open the analysis, not to retry.

An INVALID verdict consumes no interpretation: the evidence is kept, the result
is not read, and the report says so.

## 6. Labels

Unchanged by anything this run can produce: the run cannot retire
`B3_R2_SYNC_UNPROVEN` (it is not a D8 observation), cannot move `C2` (still
`NOT_RUN`), and cannot change `D8_CONTRACT_FAILED` to anything else, because no
`mxclracc` is executed. If the gate passes, the correct statement is "the
operand-FNV blocker is closed"; the D8 question itself remains unasked.

## 7. Evidence to commit on the day

`stdout.txt`, `slots.csv`, `meta.csv`, `skel.bin`, `skel.sha256`, `run_utc.txt`,
`device_dir.txt`, and `gate_status.txt` from `bash /d/npu-gate/gate.sh status`
taken after the session releases the lock (the file is a point-in-time snapshot,
so it shows the next holder; that limitation is recorded rather than hidden).
