# D8 body run, second attempt (stamp 0x0D1A6008) — run record and verdict

Run: 2026-12-19. One gate acquisition, one session, one identity call, **four
condition runs (A, B, C, D, each once)**, zero retries. Binding pre-registration:
[docs/hmx-v81-d8-body-prereg-r2.md](../../hmx-v81-d8-body-prereg-r2.md) at
`fcd6633` (+ the pre-run §3a amendment `cbfa0b4`).

**Verdict: PASS** (pre-registration §5).

## 1. The session

| step | result |
| --- | --- |
| gate | `bash /d/npu-gate/gate.sh with --project hexatrain-d8-body --min-mem 1 -- bash scripts/run_d8_body_r2.sh`, with `NPU_ADB_SERIAL=192.168.55.12:5555` (§3a); ACQUIRE 13:31:25 JST, RELEASE 13:31:59 JST (`gate_audit_excerpt.txt`); gate wrapper exit 0 |
| lock ownership assert | `lock_owner=hexatrain-d8-body expected=hexatrain-d8-body` → `D8_BODY_LOCK_OK` |
| adb bootstrap | `adb_server=OK attempt=1` |
| Tier 2 identity | `online_endpoints=2`; `selected_endpoint=192.168.55.12:5555 via NPU_ADB_SERIAL`; `serialno=324753221196 boot_serialno=324753221196 qemu=` → `D8_BODY_DEVICE_OK` |
| mem pre-flight | `mem_available_kb=10179420` → `D8_BODY_MEM_OK` |
| deploy + digest | skel `3aa73dc0…cb3b08`, host `c6370279…650987`, stub `04539410…25706b1` all equal §2 → `D8_BODY_DIGEST_OK` |
| identity run (`6 30 -strict-build-id`) | `build_id=0x0d1a6008 dsp_build_id=0x0d1a6008 build_id_status=MATCH`, `IDENTITY_OK=PASS`, `exit_code=0` |
| conditions | A(q=6) → B(q=7) → C(q=8) → D(q=9), each once, rc=0, `d8_contract=PASS first_bad=ok` |
| stop rule | never triggered; `STOP_STATUS=0` |
| gate status snapshot | `gate_status.txt` captured inside the session: `lock: HELD project=hexatrain-d8-body pid=1321` |
| run clock | `run_utc.txt`: start 2026-12-19T04:31:27Z, end 2026-12-19T04:31:57Z, `stop_status=0` |

The §3a amendment (owner: "-s で指定すればいいのでは") applied because two
online endpoints were attached (NX741J + an unrelated Xperia Z3 Tablet). With
`NPU_ADB_SERIAL` set the selected endpoint — this exact endpoint — is required
to be an online `device` and to pass the same serial/boot-serial/non-emulator
checks; the total-endpoint count is not required in that branch. No declared
value, build or budget changed.

## 2. The four conditions (declared vs observed)

| condition | q | rc | `d8_contract` | `d8_observed_sha256` | `d8_matched` | `d8_label` |
| --- | ---: | ---: | --- | --- | --- | --- |
| A | 6 | 0 | PASS first_bad=ok | `06e042bcc5b876ecae38cbf48b068b9e887a63951eba2da3f086bab4a81ac38d` | `safe` | `D8_CONTROL_SAFE` |
| B | 7 | 0 | PASS first_bad=ok | `06e042bcc5b876ecae38cbf48b068b9e887a63951eba2da3f086bab4a81ac38d` | `safe` | `D8_NO_VIOLATION_OBSERVED` |
| C | 8 | 0 | PASS first_bad=ok | `06e042bcc5b876ecae38cbf48b068b9e887a63951eba2da3f086bab4a81ac38d` | `safe` | `D8_NO_VIOLATION_OBSERVED` |
| D | 9 | 0 | PASS first_bad=ok | `06e042bcc5b876ecae38cbf48b068b9e887a63951eba2da3f086bab4a81ac38d` | `safe` | `D8_NO_VIOLATION_OBSERVED` |

All four conditions produced the exact-double `safe` reference digest
(`06e042bc…ac38d`, the new §4.3 value). No violation class was produced.

- **§4.1** 25 common u32 words: all match in all four conditions — build id
  `0x0D1A6008`, `mxclracc=1 mma=3 convert=1 store=1 pack=4 bias=2`, the four
  FNVs `C6231266 / 3B2D22D2 / 8B88609F / A66AF695`, guard pre/post `0xF5EBD5C5`,
  guard status `0x011FFF00`, failure 0, schema `0x0D8A5003`, readback
  `0x00200004`, reserved 0, cleanup 0.
- **§4.2** condition words: A `0x01A5A501 / 0x40 / 0x600`; B
  `0x01A5A507 / 0x1840 / 0x701`; C `0x01A5A503 / 0x1840 / 0x802`; D
  `0x01A5A505 / 0x40 / 0x903` — all match.
- `d8_results_ok=1`; host summary `d8_host_class=D8_CONTRACT_OK`,
  `d8_rpc_status=0`, `d8_capture=1`, `d8_cleanup=0`, `d8_failure=0 name=NONE`,
  `d8_schema=0x0d8a5003 expected=0x0d8a5003` for every condition.
- Recomputed from `X-slots.csv` (1,024 u16, u16-LE SHA-256): every condition
  gives `06e042bc…ac38d`, equal to the host's printed value.

## 3. Verdict and labels

**PASS** by §5: the session ran exactly as §3; every condition has
`d8_contract=PASS`; every declared value in §4 holds; each observed digest is
an allowed reference for its condition and `d8_label` is the matching class.

| label | before | after |
| --- | --- | --- |
| `B3_R2_SYNC_UNPROVEN` | UNPROVEN | **unchanged** (one build, one distance, one run; never `PROVEN`) |
| `C2 NOT_RUN` | NOT_RUN | **unchanged** |
| D8 | `D8_CONTROL_ANOMALY` | **`D8_NO_VIOLATION_OBSERVED`** — the terminal class of §4.3 for B/C/D; condition A is `D8_CONTROL_SAFE` |

**The critical interval executed four times in this session** — once for each
condition: `metadata[10]=1` (mxclracc), `[11]=3` (mma), `[12]=1` (convert),
`[13]=1` (store) in every condition's metadata. Across both attempts the
critical interval has now been executed 5 times (1 in c117515's condition A +
4 here).

**Budget used**: gate acquisitions 1, device sessions 1, identity calls 1,
condition runs 4, retries 0. Within the standing approval ceiling.

## 4. Evidence

Directory `docs/evidence/d8-body-0x0D1A6008/` — pre-run (`skel.bin`,
`skel.sha256`, `host.sha256`, `stub.sha256`, `audit-{A..D}.txt`,
`disasm-handler.txt`, `nm.txt`, `exact-refs.txt`, `README.md`), and from this
run: `identity.txt`, `{A..D}-stdout.txt`, `{A..D}-slots.csv`, `{A..D}-meta.csv`,
`run_utc.txt`, `gate_status.txt`, `device_dir.txt`, `session.txt`,
`gate_audit_excerpt.txt`, `READINGS.md`.

`session.txt` was redacted (ADB endpoint → `<redacted-endpoint>`, worktree
prefix removed); the other files are verbatim. Unlike c117515, the section-6
evidence exists because the r2 script writes it on every exit path (this time
the stop rule was not triggered).

## 5. What this establishes and what it does not

- Establishes: on this build (`0x0D1A6008`) and this one instruction distance,
  the decoded readback and exact-double reference model reproduce exactly; the
  control (A) and the three reuse conditions (B, C, D) all returned the `safe`
  reference. `D8_NO_VIOLATION_OBSERVED`.
- Does not establish: a universal ordering guarantee, another distance, full
  tile accuracy, timing, or anything about the internal MX pipeline.
  `B3_R2_SYNC_UNPROVEN` stays; never `PROVEN`.
- One build × one distance × one run. No retry was made.

## 6. Corrections

No §4 value was changed; no post-run correction is needed. Any future addition
must be a dated post-run subsection.
