# Realshape stage 1 rev 2 Mode 50 run — terminal record

Run: 2026-12-22 02:21:31–02:21:51 JST. One gate acquisition, one session,
one identity call, one Mode50 body invocation, zero retries. Phase B PASS
was recorded at commit `f69fbea`.

**Terminal class: `B3_R2_REALSHAPE_BOUNDARY_DEVIATION_OUT_OF_SET`.**
Contract PASSED, then the per-cell allowed-set gate found one
out-of-set boundary cell in **S1 B3**. **No retry.**

## 1. Raw evidence (first)

```text
rs_rpc_status=0
rs_capture=1
rs_contract=PASS first_bad=ok first_bad_sub=-1
rs_selector mode=50 q_echo=6 subcases=4 variants=2
rs_schema=0x0c2a500c expected=0x0c2a500c
rs_guards vtcm=0x3 l2=0x3 untouched=1 sentinel_hits=0
rs_guard_echo vtcm=0x5a5a5a5a l2=0x5a5a5a5a expected=0x5a5a5a5a
rs_failure=0 first_bad_word=0x00000000 address_gate=0x0000001f cleanup=0 results_ok=1
rs_restore fnv_pre=0xc6231266 fnv_post=0xc6231266 wgt=0xc6231266 match=1 total_sync=114
rs_sub sub=S0 ... sync=14 ...
rs_sub sub=S1 ... sync=78 ...
rs_sub sub=S2 ... sync=11 ...
rs_sub sub=S3 ... sync=11 ...
rs_sub_ok sub=S0..S3 ok=1 counts_ok=1 fnv_ok=1 sync_ok=1 first_bad_sub=-1
rs_subcase sub=S0 boundary_cells=946 boundary_out_of_set=0 boundary_alt_pos=1 boundary_alt_recon=1 boundary_alt_any=1 boundary_exact=945 nonboundary_bad_cells=0 ...
rs_subcase sub=S1 boundary_cells=4075 boundary_out_of_set=1 boundary_alt_pos=0 boundary_alt_recon=0 boundary_alt_any=0 boundary_exact=4074 nonboundary_bad_cells=0 nonboundary_bad_slots=0 both_nonzero=0 subnormal_bad=0 other_bad=1
rs_subcase sub=S2 boundary_cells=912 boundary_out_of_set=0 ... boundary_exact=912 ...
rs_subcase sub=S3 boundary_cells=1033 boundary_out_of_set=0 ... boundary_exact=1033 ...
rs_observation boundary_out_of_set_cells=1 boundary_out_of_set_slots=2 boundary_alt_any_cells=1 boundary_alt_pos_cells=1 boundary_alt_recon_cells=1 nonboundary_bad_cells=0 ... other_bad_cells=1
rs_label=B3_R2_REALSHAPE_BOUNDARY_DEVIATION_OUT_OF_SET
```

The contract is now fully PASS including **`rs_guards vtcm=0x3 l2=0x3`**
and **total_sync=114**. The per-sub labels printed by the host:

| sub | sub_label |
| --- | --- |
| S0 | `B3_R2_REALSHAPE_SUPPORTED` |
| **S1** | **`B3_R2_REALSHAPE_BOUNDARY_DEVIATION_OUT_OF_SET`** |
| S2 | `B3_R2_REALSHAPE_SUPPORTED` |
| S3 | `B3_R2_REALSHAPE_SUPPORTED` |

The global terminal is the worst per-sub class: **S1 out-of-set boundary**.

## 2. The out-of-set cell (per-cell census)

**S1 B3, decoded cell 2942 = (s=45, o=62)**; boundary distance
**d = 2.1006911993026733e-05 ULP**:

| branch | observed | allowed base p0 | allowed alt p1 | in-set |
| --- | --- | --- | --- | --- |
| out_pos | **0x5B84** | 0x5B85 | 0x5B86 | **NO** (−1 ULP vs base) |
| out_neg | 0x0000 | 0x0000 | — | yes |
| out_recon | **0x5B84** | 0x5B85 | 0x5B86 | **NO** (−1 ULP vs base) |

`boundary_out_of_set_cells=1`, `boundary_out_of_set_slots=2`
(pos and recon), `nonboundary_bad_cells=0`. The `other_bad=1` counter is
the same boundary cell (the host's other_bad counter includes boundary
bad cells); it is not an extra non-boundary failure.

The allowed set's alternative is only `p0+1 ULP` (0x5B86). The observed
value is **p0−1 ULP** (0x5B84), so it is outside the pre-registered
N1-informed one-sided set. This is an empirical boundary observation;
no post-hoc expansion is allowed and the terminal class is final.

The only in-set boundary deviation is the expected S0 plain cell260
(0x27D5→0x27D6, pos and recon; d=0.1875) — same as rev2. All other
boundary cells are exact. Full per-cell check:
[observed-vs-allowed.csv](observed-vs-allowed.csv). Deviation rows:
[boundary-deviation-census.csv](boundary-deviation-census.csv).

## 3. Numeric lines and RAW observation

Reported numeric lines (NOT a numeric-gate PASS; the boundary gate already
terminated the classification):

| sub | plain_mae | b3_mae | ratio | improved/equal/worsened |
| --- | ---: | ---: | ---: | --- |
| S0 | 0.00130724467111 | 0.000708409827176 | 1.845322610 | 427/597/0 |
| S1 | 0.00276550262028 | 0.00148581143957 | 1.861274282 | 1949/2147/0 |
| S2 | 0.00140227849216 | 0.000771437406667 | 1.817747597 | 427/597/0 |
| S3 | 0.0017187821837 | 0.000920324852373 | 1.867582060 | 494/530/0 |

All non-boundary cells are exact; both_nonzero=0 and subnormal bad=0 for
all sub. S0 and S2/S3 are SUPPORTED per-sub, but the aggregate terminal is
the S1 boundary out-of-set class.

`rs_observation` totals: out-of-set cells1/slots2, alt-any1,
nonboundary_bad0, both_nonzero0, subnormal0, other_bad1 (same boundary
cell). No numeric interpretation can change this.

## 4. Session, gate, budget

| item | value |
| --- | --- |
| preflight | PASS, L189 exact `... test 6 50"`; old arguments absent |
| gate | ACQUIRE 02:21:29 JST → RELEASE 02:21:52 JST, pid 511, wrapper exit 0 |
| identity | build_id `0x0c2a6009` MATCH, IDENTITY_OK=PASS, deploy 3 digests equal |
| memory | snapshot MemAvailable=6 GB (7265356 kB), preflight 1GB OK |
| run clock | start `2026-12-21T17:21:31Z`, end `2026-12-21T17:21:51Z`, `stop_status=0` |
| body | q=6 mode=50, host exit 0, rpc_status=0, capture=1, cleanup=0 |
| budget | **1 build / 1 gate / 1 session / 1 identity / 1 body / 0 retry — consumed** |

Gate snapshot:

```text
== NPU gate status 2026-12-22 02:21:48 ==
lock:   HELD project=hexatrain-realshape-2 pid=511 since=2026-12-22 02:21:28 age=0s src=heartbeat
token:  hexatrain-realshape-2 pid=511 at=2026-12-22 02:21:28
mem:    MemAvailable=6 GB (7265356 kB)
```

## 5. Evidence hashes

`body-stdout.txt` `d48ac411…2a01f1`; `body-slots.csv`
`d57d4204…d153956` (43,008 values; **byte-identical to realshape-1's
slots CSV**, a non-binding reproducibility observation); `body-meta.csv`
`057494dc…2fd8fa` (112 words); redacted `session.txt`
`571d1160…f436d`; `gate_status.txt` `cd6dfc5a…f32c01`;
`gate_audit_excerpt.txt` `4c1efa75…5dd8c`.
`observed-vs-allowed.csv` `2e0f1800…f82515b`;
`boundary-deviation-census.csv` `73abc290…2ee66`.

Phase E independent post-validation: **PASS** — see
[POSTVALIDATION.md](POSTVALIDATION.md). Terminal remains
`B3_R2_REALSHAPE_BOUNDARY_DEVIATION_OUT_OF_SET`; the out-of-set S1 B3
cell2942 is a rounding tie cell.
