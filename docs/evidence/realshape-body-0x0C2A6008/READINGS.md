# Realshape stage 1 Mode 50 run — terminal record

Run: 2026-12-21 00:34:58–00:35:26 JST. One gate acquisition, one session,
one identity call, one body invocation, zero retries. Phase B PASS was
recorded at commit `647870a`.

**Terminal class: `B3_R2_REALSHAPE_HOST_CONTRACT_FAILED`.**
Contract failed at the global **guard** gate. **No numeric interpretation,
no retry.**

## 1. Raw evidence (first)

```text
rs_rpc_status=0
rs_capture=1
rs_contract=FAIL first_bad=guard first_bad_sub=-1
rs_selector mode=50 q_echo=6 subcases=4 variants=2
rs_schema=0x0c2a500b expected=0x0c2a500b
rs_guards vtcm=0x3 l2=0x0 untouched=1 sentinel_hits=0
rs_guard_echo vtcm=0x5a5a5a5a l2=0x5a5a5a5a expected=0x5a5a5a5a
rs_failure=1 first_bad_word=0x00000000 address_gate=0x0000001f cleanup=0 results_ok=1
rs_build_id dsp=0x0c2a6008 dsp2=0x0c2a6008 host_expected=0x0c2a6008
rs_bias loads=4 sets=0x0100 rs_pair=0x10000001 bias0=10240 bias1=10496
rs_operand_log 0x46543001,0x46543002,0x46543003 len=3
rs_restore fnv_pre=0xc6231266 fnv_post=0xc6231266 wgt=0xc6231266 match=1 total_sync=112
rs_sub sub=S0 cells=1024 counts_total=67372034 counts_plain=33685761 counts_b3=33686273 recon=2/32 stream=3/48 prologue=5/80 sync=14 fnv=0xc6231266,0x3b2d22d2,0x8b88609f,0xa66af695
rs_sub sub=S1 cells=4096 counts_total=269492232 counts_plain=134744068 counts_b3=134748164 recon=8/128 stream=24/384 prologue=40/640 sync=76 fnv=0xcf29341f,0x1c4fe1dc,0x88fa0297,0x77747430
rs_sub sub=S2 cells=1024 counts_total=67372034 counts_plain=33685761 counts_b3=33686273 recon=2/32 stream=3/48 prologue=5/80 sync=11 fnv=0x450f54b6,0x211ed97e,0xf525e8cb,0x9f4dee05
rs_sub sub=S3 cells=1024 counts_total=67372034 counts_plain=33685761 counts_b3=33686273 recon=2/32 stream=3/48 prologue=5/80 sync=11 fnv=0xf525e8cb,0x9f4dee05,0x4d34a24a,0xb8bd5a22
rs_label=B3_R2_REALSHAPE_HOST_CONTRACT_FAILED
```

All printed per-sub count/stream/FNV values match the registered tables,
but `rs_guards` reports **L2 guard bits 0** (both low and high new
`hmx_rs_l2_arena` guards), while VTCM guard bits are 3 and untouched=1.
`rs_failure=1` is the registered FAIL_GUARD code. The host returns rc8
and the runner reports `RS_BODY_RUN rc=8`, `STOP_STATUS=1`.

Because the global contract gate failed before observation, the
`rs_subcase ...` and `rs_numeric ...` lines are their zero-initialized
defaults, not measurements. Likewise the per-sub `rs_sub_ok ... sync_ok=0`
values were never evaluated after the early guard return and must not be
read as actual sync failures (raw sync metadata is 14/76/11/11). The six
raw SHA lines are diagnostic only and were not interpreted.

## 2. What happened

- `first_bad=guard`, `first_bad_sub=-1` (a global check; no sub attribution
  was possible). The global L2 guard bits are 0; the VTCM guard is 3.
- This is a **DSH Mode 50 handler/guard-setup failure** in the new L2
  arena path, not a device/RPC/gate/identity/build failure: identity
  `0x0c2a6008` MATCH, all 3 deploy digests equal, rpc_status=0, capture=1,
  address_gate=0x1F, cleanup=0, results_ok=1, total_sync=112 and restore
  match=1 at the reported/last check.
- The immediate cause (new L2 guard not intact at final check) is proven
  by `rs_guards l2=0x0`; whether the guard was never correctly initialized
  or was overwritten during the new S1–S3 staging remains to be diagnosed.
  No rerun is permitted to probe it. The handler must be reviewed as a
  fresh implementation bug for any future registration.
- Registered classification is first-match: `guard` → **HOST_CONTRACT_FAILED**
  (not SUPPLY/SYNC). Per the prereg, there is **no numeric interpretation**
  and no post-hoc rescue.

## 3. Session and budget

| item | value |
| --- | --- |
| preflight | PASS, L189 exact `... test 6 50"`; old arguments absent |
| gate | ACQUIRE 00:34:56 JST → RELEASE 00:35:28 JST, pid 16289, exit wrapper 4 |
| identity | build_id `0x0c2a6008` MATCH, IDENTITY_OK=PASS, deploy digests equal |
| memory | `mem_available_kb=10220252`; snapshot MemAvailable=9 GB (10286084 kB) |
| run clock | start `2026-12-20T15:34:58Z`, end `2026-12-20T15:35:26Z`, `stop_status=1` |
| body | q=6 mode=50, host exit 8 (contract failure), rpc_status=0, capture=1 |
| budget | **1 build / 1 gate / 1 session / 1 identity / 1 body / 0 retry — consumed** |

Gate snapshot:

```text
== NPU gate status 2026-12-21 00:35:22 ==
lock:   HELD project=hexatrain-realshape-1 pid=16289 since=2026-12-21 00:34:55 age=1s src=heartbeat
token:  hexatrain-realshape-1 pid=16289 at=2026-12-21 00:34:56
mem:    MemAvailable=9 GB (10286084 kB)
```

The gate was held by another project for a period; the runner waited
without `--timeout` and did not acquire the gate until 00:34:56 JST.

## 4. Evidence

`body-stdout.txt` sha256 `eb5fced8…d77b59`; `body-slots.csv`
`d57d4204…d153956` (43,008 values); `body-meta.csv` `ba9d1a6a…294df3f1`
(112 words); redacted `session.txt` `57575c9b…1ad6ed`;
`gate_status.txt` `71002d77…52d1ec1`; `gate_audit_excerpt.txt`
`bc8ecd50…08f4b6`.

Phase E independent post-validation: **PASS** — see
[POSTVALIDATION.md](POSTVALIDATION.md). Root cause confirmed: Mode50
omitted the scalar L2 guard refill protocol. This is a verification PASS,
not a numerical PASS; terminal remains
`B3_R2_REALSHAPE_HOST_CONTRACT_FAILED`.
