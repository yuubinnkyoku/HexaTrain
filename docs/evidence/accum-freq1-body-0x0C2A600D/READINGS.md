# ACCUM-FREQ1 Phase D run — discriminator says intrinsic (not repeated readout)

Run 2026-12-23 02:18:19–02:18:46 JST (`run_utc` 17:18:19Z–17:18:46Z),
after Phase B PASS record `c25e4f7`. One gate, one session, one identity,
one body, **retry0**. The runner waited through the gate queue (llada and
c97 held it) without timeout.

**Terminal: `B3_R2_ACC_CELL_OUT_OF_SET` (same 6 cells).**
**Discriminator: diff=0 over all 786,432 result ints vs accum-f1.**
Repeated per-prefix readout does not alter ACC; the six outliers are
intrinsic to accumulation/conversion, not a readout-frequency effect.

## Raw summary

```text
accum_contract=PASS first_bad=ok first_bad_seed=-1 first_bad_variant=-1
accum_schema=0x0c2a5010 expected=0x0c2a5010
accum_guards vtcm=0x3 l2=0x3 untouched=1 sentinel_hits=0
accum_guard_echo vtcm=0x5a5a5a5a l2=0x5a5a5a5a
accum_restore match=1 total_sync=8146 init_sync=2
accum_g2 out_of_set_cells=6 first_seed=3 first_prefix=8 first_cell=114
          first_obs=0xa802 low=0xa806 high=0xa808
accum_g3 g3a_fail=0 g3b_bad=0 g3c_fail=0 delta=0.000079584575
          worst_abs=0.022403423 worst_seed=4 worst_prefix=14
accum_label=B3_R2_ACC_CELL_OUT_OF_SET
```

metadata word28=0x10010001, total_sync8146, init2, mx16/variant,
plain sync168, B3 sync850 all PASS. build_id 0x0c2a600d MATCH.
`accum_sha` 768 blocks all identical to accum-f1 (implied by exact
slot equality).

## Discriminator result

Comparing body-slots.csv to accum-f1's 786,432 ints:

- **diff_count = 0** (body-slots sha256 identical `3e41ae76…`)
- body-stdout sha differs only because schema/stamp/count diagnostics
  differ; the numeric result set is identical.
- G2/G3/boundary/g3 values identical: G2 out6, G3 all pass, boundary
  b3_dev66/plain_dev35068.

This selects **H_intrinsic**: the six out-of-set cells (and all
accumulation values) are unaffected by whether the chain was read at
every prefix or only once at the end. The previously-known fact that
0.3–0.5% outliers are far larger than 37-bit rounding means the exact
mechanism is still unresolved; this run excludes repeated-readout
frequency as the cause and is ready for a separate registration of
accumulation/convert mechanism.

## Gate, identity, budget

- gate ACQUIRE 02:18:18 JST pid1348 → RELEASE 02:18:47 JST; snapshot
  02:18:42 HELD project=hexatrain-accum-freq1, token held,
  MemAvailable=10 GB (10771868 kB).
- run 17:18:19–17:18:46Z (02:18:19–02:18:46 JST), stop0, runner0.
- **1 build /1 gate /1 session /1 identity /1 body /0 retry consumed.**
- session endpoint redacted.

## Hashes (after endpoint redaction)

```
2f771c9362d862f8689e3f0502c2200537aedea2e0f619603b2b7326332fe0f5  body-stdout.txt 3783952
3e41ae766afaf9c6ee1cc0d4d2c2af0578f2573e18f87f535ddc90b0fe922734  body-slots.csv 3670006
3b7bc5c521e6d90d950b16d01929d40e8403c1da891f7170887a962e541fe13c  body-meta.csv 7080
ef70a01ee1fe62b036f0d84b700330b9ed387dd90f21aa1f477b67305e887e17  session.txt 125628
218a55e62397fb35d2a04b4b530aadc49775bb4e7993c2d8ace4bbf165eed189  gate_status.txt 244
c076a23de646c4b1e97f2cccf25ab75381ed2b3998619858e4198baaecc6a4c7  identity.txt 773
7ce96502ddc74295048932fa7a74fe1a4bf8a24992546cfb6621d34331fba729  run_utc.txt 91
1d4a21495a3072fe5c188dd5485c4232932d32b6aa896af579a1bbb1e4f108ee  gate-audit-excerpt.txt 164
```

Phase E independent post-validation: **PASS** — see
[POSTVALIDATION.md](POSTVALIDATION.md). H_intrinsic confirmed; terminal
unchanged; **accum-freq1 is closed.**
