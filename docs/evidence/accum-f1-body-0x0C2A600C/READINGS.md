# ACCUM-F1 Phase D run — retained convert confirmed the reset cause

Run 2026-12-22 22:45:21–22:45:39 JST (`run_utc`: 13:45:21Z–13:45:39Z),
after Phase B PASS record `abe3e02`. One gate, one session, one identity
call, one body, **retry0**.

**Terminal: `B3_R2_ACC_CELL_OUT_OF_SET` (6 /131,072 B3 cells).**
**Root cause is confirmed:** the retained second convert made prefix
n≥2 cumulative. G3 all passed; only six G2 cells remained out-of-set.

## Raw summary

```text
accum_contract=PASS first_bad=ok first_bad_seed=-1 first_bad_variant=-1
accum_schema=0x0c2a500f expected=0x0c2a500f
accum_guards vtcm=0x3 l2=0x3 untouched=1 sentinel_hits=0
accum_guard_echo vtcm=0x5a5a5a5a l2=0x5a5a5a5a
accum_restore match=1 total_sync=1426 init_sync=2
accum_g2 out_of_set_cells=6 first_seed=3 first_prefix=8 first_cell=114
          first_obs=0xa802 low=0xa806 high=0xa808
accum_g3 g3a_fail=0 g3b_bad=0 g3c_fail=0 delta=0.000079584575
          worst_abs=0.022403423 worst_seed=4 worst_prefix=14
accum_label=B3_R2_ACC_CELL_OUT_OF_SET
```

- metadata word28 **0x10010001** (actual retained pair), schema
  0x0C2A500F, total1426, init2, all guards/FNV/counts PASS.
- identity build_id `0x0c2a600c` MATCH, three deploy digests match,
  rpc_status0, capture1, cleanup0, results_ok1.

## Root-cause confirmation criterion — PASS

- **near_cum** (B3 recon in the cumulative ±1 ULP allowed band):
  **131,066 /131,072 =99.995%**; minimum over all seed×prefix n≥2 is
  **1023/1024 =99.90%** (criterion requires ≥90% each).
- **near_step** (old single-step baseline ±1): only **32/122,880
  =0.026%** for n≥2, versus accum-1's ~99.94% near_step.
- Therefore the 0x1000 Rs[0]=0 clear-bit was the root cause: the
  0x1001 Rs[0]=1 retained second convert restores in-acc cumulative
  behavior.

G3 is clean (all 40 seed×gate means <0.05; pooled bands pass); the
single remaining issue is G2's 6 out-of-set cells, which per first-match
still sets `B3_R2_ACC_CELL_OUT_OF_SET`. G2 takes precedence.

## The 6 out-of-set B3 cells

tuple = (seed, prefix, cell, obs, baseline, allowed_lo, allowed_hi)

```text
(3, 8, 114, 43010, 43015, 43014, 43016)   obs=0xa802 base-5
(4, 9, 322, 41819, 41813, 41812, 41814)   base+6
(5, 8, 424, 10760, 10758, 10757, 10759)   base+2
(6, 3, 841,  9597,  9595,  9594,  9596)   base+2
(7, 13, 76, 43992, 43990, 43989, 43991)   base+2
(7, 16, 443,46280, 46278, 46277, 46279)   base+2
```

All other 131,066 B3 cells are inside the prereg ±1 band. Boundary
census: boundary_cells65761, B3 dev66, plain reference dev35068; plain
is reference only. The six out-of-set cells include 3 boundary-mask and
3 non-boundary cells.

## Gate, identity, budget

- gate ACQUIRE 22:45:19 JST pid1517 → RELEASE 22:45:40 JST; snapshot
  22:45:37: HELD project=hexatrain-accum-f1, token held, MemAvailable
  4 GB (4543132 kB).
- run 13:45:21Z–13:45:39Z, stop0, runner exit0.
- **1 build /1 gate /1 session /1 identity /1 body /0 retry consumed.**
- `session.txt` endpoint redacted.

## Hashes (after endpoint redaction)

```
d3864903b6f0c5a8bc0bef3989f7d351d7f51ee19abb1047d098190342bf5add  body-stdout.txt 3783774
3e41ae766afaf9c6ee1cc0d4d2c2af0578f2573e18f87f535ddc90b0fe922734  body-slots.csv 3670006
4ab6e73cf71ae61b482bfc864916b2150f7105230ea4dc161b63ec11e6d9ec50  body-meta.csv 6991
00ed7113823fcb9c330b0b6386f6844f739cc73cc11f4f800f132e237618b785  session.txt 122649
234e8d503aa3e4f872a00cbb90a72e0d881e264c6456252c74b7542810b79130  gate_status.txt 236
fb1a7a8df28dd38f8ce20e6a11edd93daa7fde110de998ba4288a595fc770213  identity.txt 773
6a033bb2d5c3d7d7486439f71073849fc6e54524b723d8a242e2448f68e96812  run_utc.txt 91
2cabc130e4ea08eecc5b650ac82ca02e79cc9c852476d8cf16040467b5035f64  gate-audit-excerpt.txt 158
```

Phase E independent post-validation: **PASS** — see
[POSTVALIDATION.md](POSTVALIDATION.md). Terminal confirmed unchanged;
**accum-f1 is closed.** Transfer chunks from commit4beca5e are retained
as the auditable transfer record.
