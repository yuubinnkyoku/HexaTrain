# D8 body run (stamp 0x0D1A6007) — run record and verdict

Run: 2026-12-19. One gate acquisition, one session, one identity call, **one
condition run (A, q=6)**. Binding pre-registration:
[docs/hmx-v81-d8-body-prereg.md](../../hmx-v81-d8-body-prereg.md) at `c117515`.

**Verdict: FALSIFIED** (pre-registration §5).

## 1. The session

| step | result |
| --- | --- |
| gate | `bash /d/npu-gate/gate.sh with --project hexatrain-d8-body --min-mem 1 -- bash scripts/run_d8_body.sh`; ACQUIRE 11:32:01 JST, RELEASE 11:32:16 JST (`gate_audit_excerpt.txt`); no other event for this project in between |
| gate wrapper exit | 4 — the script's own stop-rule exit (§3 step 3), not a gate error (no GATE_LOST, exit 74) |
| lock ownership assert | `lock_owner=hexatrain-d8-body expected=hexatrain-d8-body` → `D8_BODY_LOCK_OK` |
| adb bootstrap | `adb_server=OK attempt=1` |
| Tier 2 identity | `online_endpoints=1`; `serialno=324753221196 boot_serialno=324753221196 qemu=`; endpoint redacted |
| mem pre-flight | `mem_available_kb=10443416` → `D8_BODY_MEM_OK` |
| deploy + digest | skel, host exe and stub all equal §2 (`D8_BODY_DIGEST_OK`) |
| identity run (`6 30 -strict-build-id`) | `build_id=0x0d1a6007 dsp_build_id=0x0d1a6007 build_id_status=MATCH`, `IDENTITY_OK=PASS`, `exit_code=0` |
| condition A (`6 46`) | rc=0, `d8_contract=PASS first_bad=ok`, `d8_label=D8_CONTROL_ANOMALY` → stop rule |
| condition B / C / D | **not run** (stopped after A by the registered stop rule) |
| retry | none |

`run_utc.txt` has `start_utc=2026-12-19T02:32:02Z` and `stamp=0x0D1A6007`.
(Run start coincides with the gate ACQUIRE.)

## 2. Condition A — stdout, verbatim

```
d8_rpc_status=0
d8_capture=1
d8_host_class=D8_CONTRACT_OK
d8_contract=PASS first_bad=ok
d8_selector condition=0 q_echo=6
d8_counts mxclracc=1 mma=3 convert=1 store=1 pack=4 bias=2
d8_fill mask=1 word=0xa5a5 form=1
d8_address=0x00000040
d8_fnv ahi=c6231266 alo=3b2d22d2 whi=8b88609f wlo=a66af695
d8_guard pre=f5ebd5c5 post=f5ebd5c5 status=0x011fff00
d8_failure=0 name=NONE
d8_schema=0x0d8a5003 expected=0x0d8a5003
d8_readback=0x00200004
d8_cleanup=0
d8_build_id dsp=0x0d1a6007 host_expected=0x0d1a6007
d8_results_ok=1
d8_observed_sha256=9c3f35bb960e88a8d36f27bedb5945ac5426ed279fe29b1e8e3efbb427ecb96a
d8_matched=none
d8_label=D8_CONTROL_ANOMALY
exit_code=0 ... verdict pass+cleanup ok
```

Full stdout: `A-stdout.txt`. Slots: `A-slots.csv`. Metadata: `A-meta.csv`.

## 3. Declared vs observed (§4)

- **§4.1, 25 common u32 words: all 25 match** — including build id
  `0x0D1A6007`, `mxclracc=1`, `mma=3`, `convert=1`, `store=1`, `pack=4`,
  `bias=2`, the four FNVs (`C6231266 / 3B2D22D2 / 8B88609F / A66AF695`), guard
  pre/post `0xF5EBD5C5`, guard status `0x011FFF00`, failure 0, schema
  `0x0D8A5003`, readback `0x00200004`, reserved 0, cleanup 0.
- **§4.2, condition A words: all 3 match** — fill echo `0x01A5A501`,
  address echo `0x00000040`, selector echo `0x00000600`.
- **§4.3: does not match.** `d8_observed_sha256` is
  `9c3f35bb960e88a8d36f27bedb5945ac5426ed279fe29b1e8e3efbb427ecb96a`,
  which is **not** any of the four declared reference digests. Host prints
  `d8_matched=none`, `d8_label=D8_CONTROL_ANOMALY`.
  Condition A's allowed set was `safe` only.

Recomputed from `A-slots.csv` (1,024 u16 values, SHA-256 over the u16-LE
serialisation): `9c3f35bb…c96a` — equal to the host's printed value;
`d8_results_ok=1`, 548 non-zero cells.

## 4. Verdict and labels

**FALSIFIED** per §5: the session ran (not INVALID), but condition A did not
produce the declared `safe` reference (`D8_CONTROL_ANOMALY`), so the declared
reading was not produced and the stop rule left fewer than four conditions run.
Per §5: re-analysis, **not** a retry.

Not INVALID: identity gate passed (`IDENTITY_OK=PASS`, `build_id_status=MATCH`),
all three on-device digests matched, exactly one condition run executed, no
`GATE_LOST`.

| label | before | after |
| --- | --- | --- |
| `B3_R2_SYNC_UNPROVEN` | UNPROVEN | **unchanged** (no D8 numeric evidence) |
| `C2 NOT_RUN` | NOT_RUN | **unchanged** |
| D8 | `D8_CONTRACT_FAILED` | **`D8_CONTROL_ANOMALY`** — the registered terminal class of this outcome; no numeric D8 answer |

**The critical interval was executed for the first time**: `metadata[10]=1`
(mxclracc), `[11]=3` (MMA), `[12]=1` (Convert), `[13]=1` (Store), guard
pre=post=`0xF5EBD5C5`, contract gate PASS.

## 5. Capture defects (recorded, not fixed)

- The script's stop-rule exit (`exit 4` at condition A) skips section 6 of
  `scripts/run_d8_body.sh`, so three planned evidence items are missing:
  the in-lock `gate.sh status`, `device_dir.txt`, and `end_utc` in
  `run_utc.txt`.
- `gate_status.txt` here is a **post-session** snapshot captured at 11:35:14
  JST (shows the next holder, `inkling2-hexagon`), the same limitation as
  diag5's snapshot. It is not an in-lock capture.
- `B-*` / `C-*` / `D-*` files do not exist — those conditions were not run.
- `session.txt` is the gate wrapper log; the ADB endpoint was replaced by
  `<redacted-endpoint>` and the worktree prefix was removed.
  `gate_audit_excerpt.txt` is the two relevant audit.log lines.

## 6. Observation outside the verdict (a lead for re-analysis only)

After re-ordering the 1,024 returned slots with the registered crouton store
mapping `store(s,o) = (s>>1)*64 + o*2 + (s&1)` (`cc_decode_tile`), the array
equals the `safe` reference in **1,023 of 1,024 cells**. The one difference is
decoded index 260 (s=8, o=4): `safe` `0x26ba` vs observed `0x26bc` (u16 values;
0.026275634765625 vs 0.02630615234375). The observed array in the as-returned
slot order is what the host hashes; that digest is not any of the four
references. **This observation does not change the verdict**: the registered
comparison is on the returned slot order and it is FALSIFIED by §5. It is
recorded as a lead for the FALSIFIED-branch re-analysis, not as a
reinterpretation.

## 7. Post-run addition — Phase E (2026-12-19, after the verdict)

The second reader's Phase E literal check confirmed the FALSIFIED verdict:
every §4.1/§4.2 word matched, the slot digest recomputed to the printed
`9c3f35bb…c96a`, no INVALID condition was present, and an exhaustive single-cell
search confirmed §6: the only one-cell change that makes the decoded array equal
`safe` is decoded index 260, 0x26bc -> 0x26ba (then digest = `c9abf30e…`).
This section is a post-run addition; it changes no §4 value and no verdict.

### 7.1 The comparison hashed two different cell orders

- The evidence contract (rev3) defines the reference arrays as "u16 LE, cell
  order `s*32+o`" (§1 rows 6–9), and item 9 requires the 2,048 B of `out_pos`
  returned "in decoded cell order".
- The handler returns `results[i] = (int)out[i]` (hmx_mode46_d8.h readback) —
  i.e. the raw VTCM word order, which is the PRM crouton order
  `store(s,o) = (s>>1)*64 + o*2 + (s&1)` (`hmx_b3_r2_store_u16`).
- `d8_observed_sha` (hmx_mode46_host.h) hashes the slots in exactly that
  returned order.

Values (u16 LE serialisation, SHA-256):

| array | digest |
| --- | --- |
| the 1,024 returned slots (as printed) | `9c3f35bb960e88a8d36f27bedb5945ac5426ed279fe29b1e8e3efbb427ecb96a` |
| the same slots after `cc_decode_tile` | `06e042bcc5b876ecae38cbf48b068b9e887a63951eba2da3f086bab4a81ac38d` |
| `safe` reference (decoded order, registered) | `c9abf30e3b440ddaa2e21bf0b0d327195c7eb8d3f23c5960abaa7debea20203d` |
| `safe` reference written in raw (crouton) order | `13e5e336e14057a4a79ded020fb7bafd6a648d2440c258ed1bc2bc96ff54172e` |

The last row is what the host would print for a perfect reproduction of `safe`:
`13e5e336…`, which is **not** any of the four registered digests. So this
registration, as implemented, could not PASS: the host hashes the returned slot
order while the registered references are hashes of the decoded order.
(For reference, the raw-order hashes of the other three references are
`429f0f2231f2c440d60f783f76f08ce1805b0b5b2d5bd593679411ffcb55955b`,
`28dbf6eed05a1294b781b918c5233a9caa2875faa24a353b90b15aeab2ccc185`,
`6fd73175234b2d2b951932950a33832f4a258d85c4d365938ada56591f1d281c` — none is
a registered digest either.)

An independent structural check of the single-cell claim: the returned slots
differ from the raw-order `safe` array in 1 cell, from raw-order wlo/ahi/both in
543 / 777 / 853 cells. A one-cell substitution can therefore only reach
raw-order `safe`, whose digest is `13e5e336…` — not allowed. So no single-cell
substitution reaches a registered digest.

### 7.2 The one-cell difference is an accumulation-precision effect

Recomputing the arithmetic for decoded (s=8, o=4) from the operand fixture:

| accumulation | value (×64) | FP16 bits |
| --- | --- | --- |
| CPU model: float32 sequential (per-MMA dot, then the three sums), 1024/1024 reproduce `safe` | 0.026275917887687683 | `0x26BA` |
| exact-double accumulation of the same products | 0.026303572114557028 | `0x26BC` |

The midpoint between the two FP16 values is `0x26BB` = 0.0262908935546875.
Applied to all 1,024 cells, the exact-double accumulation equals the decoded
observed array (i.e. `safe` except cell 260, where it gives the device's
`0x26BC`). The repo's own PRM notes record the HMX accumulator as 37-bit
floating point (hmx-v81-prm-layout-e3c-diagnosis.md), wider than a float32
chain. So the device value is the better-rounded one; this is a model-precision
artifact, not a synchronization signal.

### 7.3 Why the Phase B pre-validation could not see the order defect

Phase B compared the declaration values (§4) with the model: the reference
digests and all declared words matched exactly. The defect is not in a declared
value but in the host code that computes the compared value
(`d8_observed_sha` over the returned order). No row of the declaration says
which order the host hashes; a declaration-vs-model comparison cannot see the
host's choice. It is a CPU-checkable class of defect, but only by an end-to-end
identity check on the comparison path (a host digest self-test), which the
Phase B scope did not include.
