# Full-tile rev 2 Mode 49 run — terminal record

Run: 2026-12-20 13:32–13:33 JST. One gate acquisition, one session, one
identity call, one Mode 49 body run, zero retries. Binding registration:
[docs/hmx-v81-fulltile-device-prereg-rev2.md](../../hmx-v81-fulltile-device-prereg-rev2.md).
Phase B PASS was recorded at commit `ac68412` before the run.

**Terminal class: `B3_R2_FULL_TILE_SUPPORTED`.**
Contract PASSED, every cell is in its registered allowed set, and the
numeric gate (ratio ≥1.80, worsened=0) passed. **No retry.**

## 1. Raw evidence (first)

```text
ft_rpc_status=0
ft_capture=1
ft_contract=PASS first_bad=ok
ft_selector mode=49 q_echo=6 subcases=2
ft_schema=0x0c2a500a expected=0x0c2a500a
ft_counts total mxclracc=2 mma=4 convert=4 store=4
ft_counts_p mxclracc=1 mma=1 convert=2 store=2
ft_counts_b mxclracc=1 mma=3 convert=2 store=2
ft_recon loops=2 vectors=32
ft_rs=0x0001,0x1000 bias_sets=0,1 bias_loads=2
ft_guards vtcm=0x3 l2=0x3 untouched=1 sentinel_hits=0
ft_guard_echo vtcm=0x5a5a5a5a l2=0x5a5a5a5a expected=0x5a5a5a5a
ft_failure=0 first_bad_word=0x00000000 address_gate=0x0000001f cleanup=0 results_ok=1
ft_build_id dsp=0x0c2a6007 dsp2=0x0c2a6007 host_expected=0x0c2a6007
ft_operand_log 0x46543001,0x46543002,0x46543003 len=3
ft_restore fnv_pre=0x8b88609f fnv_post=0x8b88609f wgt=0x8b88609f match=1
ft_stream midkernel_tiles=3 midkernel_vectors=48 prologue_tiles=5 prologue_vectors=80 sync_count=14
ft_fnv p_act=0xc6231266 p_wgt=0x8b88609f ahi=0xc6231266 alo=0x3b2d22d2 whi=0x8b88609f wlo=0xa66af695
ft_subcase sub=P boundary_cells=423 boundary_out_of_set=0 boundary_alt_pos=1 boundary_alt_recon=1 boundary_alt_any=1 boundary_exact=422 nonboundary_bad_cells=0 nonboundary_bad_slots=0 both_nonzero=0 subnormal_bad=0 other_bad=0
ft_subcase sub=B boundary_cells=523 boundary_out_of_set=0 boundary_alt_pos=0 boundary_alt_recon=0 boundary_alt_any=0 boundary_exact=523 nonboundary_bad_cells=0 nonboundary_bad_slots=0 both_nonzero=0 subnormal_bad=0 other_bad=0
ft_observation boundary_out_of_set_cells=0 boundary_out_of_set_slots=0 boundary_alt_any_cells=1 boundary_alt_pos_cells=1 boundary_alt_recon_cells=1 nonboundary_bad_cells=0 nonboundary_bad_slots=0 both_nonzero_cells=0 subnormal_bad_cells=0 other_bad_cells=0
ft_numeric plain_mae=0.00130724467111 b3_mae=0.000708409827176 ratio=1.845322610 improved=427 equal=597 worsened=0
ft_label=B3_R2_FULL_TILE_SUPPORTED
```

The rev1 counter failure is gone: `ft_stream midkernel_tiles=3
midkernel_vectors=48` now matches the registered `stream_counts`.
The run passed all contract gates: counts, Rs, bias-set loads, guards,
untouched, sentinel (0), address gate, operand log, restore FNV, six
operand FNVs, sync count, schema/stamp double echo.

## 2. Per-cell allowed-set result

All 6,144 result slots (2 subcases × 3 branches × 1,024 cells) are inside
the registered allowed sets. Full per-cell table:
[observed-vs-allowed.csv](observed-vs-allowed.csv). Boundary deviation
census: [boundary-deviation-census.csv](boundary-deviation-census.csv).

| subcase | boundary cells | boundary exact | boundary alt | out-of-set | non-boundary bad | both nonzero | subnormal bad |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| P | 423 | 422 | 1 | 0 | 0 | 0 | 0 |
| B | 523 | 523 | 0 | 0 | 0 | 0 | 0 |

**The only boundary deviation is P cell 260** (s=8,o=4):
out_pos `0x27D5→0x27D6`, out_recon `0x27D5→0x27D6`, out_neg unchanged
(0). Direction **+1 ULP**, boundary distance **d=0.1875 ULP**, and the
value equals the registered **allowed alt** (in-set). B has no deviation.
This is exactly the registered in-set boundary deviation; no out-of-set
value exists.

Per-subcase observed SHA-256 (decoded cell order):

| subcase | half | sha256 |
| --- | --- | --- |
| P | pos | `8bf9e9616e904d3eff13e00361ec04eb37f966553313e525b9d5a7646c3e513c` |
| P | neg | `3fcddb24e66920f21ff2818aea0f3003f344ac006b546047e3151e6bce1a3309` |
| P | recon | `e87cbf162f8343da0bf254d9f1be4316dcf3443b3214818eb05d9da866fcb517` |
| B | pos | `06e042bcc5b876ecae38cbf48b068b9e887a63951eba2da3f086bab4a81ac38d` |
| B | neg | `a0f3984357bd7481c1f0402ca4a38d06c3af918955ceafabbb0b0ddb1c29bab2` |
| B | recon | `a18984c771614d677d2314bb21193797dcfbb7cd1b45e86aaebac7c4deeff9a5` |

## 3. Numeric gate

- plain MAE `0.00130724467111`, B3 MAE `0.000708409827176`
- **ratio 1.845322610** (gate ≥1.80)
- improved/equal/worsened **427 / 597 / 0** (gate worsened=0)
- no non-boundary strict mismatch, no both-nonzero cell, no subnormal-only
  FTZ pattern; all allowed-set gates passed.

Per the registered decision tree these reach the final branch:
**`B3_R2_FULL_TILE_SUPPORTED`**.

## 4. Session, gate, budget

| item | value |
| --- | --- |
| preflight | PASS, L186 exact `... test 6 49"`; old arguments absent |
| gate | ACQUIRE 13:32:51 JST → RELEASE 13:33:20 JST, pid 1737, wrapper exit 0 |
| identity | build_id `0x0c2a6007` MATCH, IDENTITY_OK=PASS, deploy 3 digests equal |
| memory | `mem_available_kb=9538268`, gate snapshot MemAvailable=9 GB (9573824 kB) |
| run clock | start `2026-12-20T04:32:53Z`, end `2026-12-20T04:33:19Z`, `stop_status=0` |
| body | q=6 mode=49, host exit 0, rpc_status=0, capture=1, cleanup=0 |
| budget | **1 build / 1 gate / 1 session / 1 identity / 1 body / 0 retry — consumed** |

Gate snapshot:

```text
== NPU gate status 2026-12-20 13:33:17 ==
lock:   HELD project=hexatrain-fulltile-rev2 pid=1737 since=2026-12-20 13:32:49 age=1s src=heartbeat
token:  hexatrain-fulltile-rev2 pid=1737 at=2026-12-20 13:32:50
mem:    MemAvailable=9 GB (9573824 kB)
```

## 5. Evidence hashes

`body-stdout.txt` sha256 `38a02f3f…f8216591` (32,557 B);
`body-slots.csv` `a67f1e02…d701fd` (6,144 values);
`body-meta.csv` `13d892ab…9f711c` (56 words);
redacted `session.txt` `c5b438b3…f94415`;
`gate_status.txt` `6c02b200…2d8e4a`; `gate_audit_excerpt.txt`
`1f34e7e2…a35c8a`. `observed-vs-allowed.csv` sha256
`e98c1a03…d0bf7123`; `boundary-deviation-census.csv` sha256
`59bbe889…60d3fd`.

No source, binary, metadata field or label from rev1/rev2 Phase A is
changed by this run record. Phase E independent post-validation: **PASS** —
see [POSTVALIDATION.md](POSTVALIDATION.md).
