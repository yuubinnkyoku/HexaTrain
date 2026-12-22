# ACCUM-1 Phase D run — terminal `B3_R2_ACC_CELL_OUT_OF_SET`

Run 2026-12-22 18:21:09–18:21:30 JST (`run_utc` 09:21:09Z–09:21:30Z),
after Phase B PASS record `1a47719`. One gate acquisition, one session,
one identity call, one body, **retry0**.

**Terminal: `B3_R2_ACC_CELL_OUT_OF_SET`** (first-match: G2 before any G3
label). **Contract PASS; G2 fails massively.** No retry.

## Raw summary

```text
accum_rpc_status=0  accum_capture=1
accum_contract=PASS first_bad=ok first_bad_seed=-1 first_bad_variant=-1
accum_schema=0x0c2a500e expected=0x0c2a500e
accum_guards vtcm=0x3 l2=0x3 untouched=1 sentinel_hits=0
accum_guard_echo vtcm=0x5a5a5a5a l2=0x5a5a5a5a expected=0x5a5a5a5a
accum_failure=0 ... results_ok=1
accum_restore match=1 total_sync=1426 init_sync=2
accum_g2 out_of_set_cells=122848 first_seed=0 first_prefix=2 first_cell=0
          first_obs=0x47c7 low=0xe30f high=0xe311
accum_g3 g3a_fail=32 g3b_bad=1 g3c_fail=1 delta=29442.625961
          worst_abs=464493.339280 worst_seed=0 worst_prefix=2
accum_label=B3_R2_ACC_CELL_OUT_OF_SET
```

Slots 786,432 ints and metadata 896 words are present. All guards,
counts, per-step FNV, echo, restore, total_sync1426 and identity
build_id0x0c2a600b are PASS. **The failure is not the execution
contract; it is the G2 semantic gate.**

## G2 census — where it fails

Independent reconstruction from `body-slots.csv` gives out-of-set
counts **122,848 / 131,072 B3 cells** (93.72%, 15 of 16 prefixes).

| prefix n | out-of-set B3 cells (of 8192) |
| ---: | ---: |
| 1 | 0 |
| 2 | 8189 |
| 3 | 8189 |
| 4 | 8188 |
| 5 | 8190 |
| 6 | 8190 |
| 7 | 8190 |
| 8 | 8189 |
| 9 | 8189 |
| 10 | 8191 |
| 11 | 8191 |
| 12 | 8191 |
| 13 | 8189 |
| 14 | 8190 |
| 15 | 8191 |
| 16 | 8191 |

Plain reference out counts: prefix1 1334, then 8188–8192. Boundary
census: B3 dev61664 / boundary65761, plain dev63847 /65761.

**Exploratory observation for Phase E (not a gate reinterpretation):**
for B3 prefix n≥2, observed recon matches `RN16(64 · (oracle_n −
oracle_{n−1}))` — i.e. the single-step contribution — in
**122,808 / 122,880** cells (99.94%). prefix1 is all in-set; its result
is the first step. This pattern is consistent with the accumulator not
surviving the per-prefix convert/read sequence (mxclracc metadata says
it was cleared once per variant, so it is not an extra clear call).
That root-cause investigation belongs to Phase E; this run's terminal
remains **CELL_OUT_OF_SET**. The G3 raw numbers (g3a_fail32 etc.) are
reported but are not the classification because G2 has precedence.

## Gate, identity, budget

- gate ACQUIRE 18:21:07 JST pid478 → RELEASE 18:21:31 JST;
  snapshot 18:21:27 `HELD project=hexatrain-accum-1` token held,
  MemAvailable=7 GB (8260620 kB).
- identity build_id `0x0c2a600b` MATCH, IDENTITY_OK=PASS,
  three deploy digests equal; run 09:21:09–09:21:30Z, stop0, runner0.
- **budget consumed: 1 build /1 gate /1 session /1 identity /1 body /
  0 retry**. No retry.
- `session.txt` endpoint lines redacted.

## Hashes (after endpoint redaction)

```
facc3350b91f548b82123b7b03c2a5647f45baefa322aad55fe65ba098fe0666  body-stdout.txt 3784779
0b10d5a654b56293ac00f6192d923850a94fdbfe97e6676b8d482ae6773ec2c3  body-slots.csv 3669996
a96bf7b1e1f9795b9f3ab7a3a73c67f7d46d5dfad2435f6f3821164d09abded4  body-meta.csv 6991
342b346aedf52bb7341e74c5f11dd8c753d2ec56204b1518bdd1904a6454eb91  session.txt 120778
d21635189857410d3c721d80ae103c5da016d620a74366562b645f2c3bd4c8d9  gate_status.txt 232
385fa7afe0491ba9862d32923387d72368f51094af721d42bbca37a34a56b068  identity.txt 773
1442db7d35db2f21d7cb940e2235ccea3f8dcc72cba7f5e076bedbf5357ac0d2  run_utc.txt 91
bf9ad05263bae209636b8f077326981880bd57902e7c4ebaa8048572b28fe986  gate-audit-excerpt.txt 153
```

Phase E independent post-validation: **PASS** (63 checks, 0 FAIL) —
see [POSTVALIDATION.md](POSTVALIDATION.md). Terminal confirmed
unchanged. This validates the result, not an in-acc accumulator:
Phase F root-cause work follows.
