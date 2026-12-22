# Bias-1 Phase D successful run — terminal `B3_R2_BIAS_WITHIN_PREREG_BAND`

Run 2026-12-22 17:02:40–17:03:00 JST (`run_utc.txt`: 08:02:40Z–08:03:00Z).
The prior two gate attempts were dispatch-time blocks (see
[BLOCKED_GATE_MEM_LOW.md](BLOCKED_GATE_MEM_LOW.md)). A gate-serialized
diagnostic then showed the saved serial was **not enumerated**; two
current adb names for the same NX741J were present and both reached
MemAvailable=10GB. Re-running with the current serial succeeded.

**Terminal label: `B3_R2_BIAS_WITHIN_PREREG_BAND`.**
Contract PASS, G2 out-of-set cells **0**, G3 failures **0/32**.

## Raw run summary

```text
bias_contract=PASS first_bad=ok first_bad_seed=-1 first_bad_sub=-1
bias_selector mode=50 q_echo=6 seeds=8
bias_schema=0x0c2a500d expected=0x0c2a500d
bias_guards vtcm=0x3 l2=0x3 untouched=1 sentinel_hits=0
bias_guard_echo vtcm=0x5a5a5a5a l2=0x5a5a5a5a expected=0x5a5a5a5a
bias_failure=0 first_bad_word=0x00000000 address_gate=0x0000001f cleanup=0 results_ok=1
bias_restore fnv_pre=0x428125ed fnv_post=0x428125ed wgt=0x428125ed match=1 total_sync=890 init_sync=2
bias_g2 out_of_set_cells=0 first_seed=-1 first_sub=-1 first_cell=-1 first_obs=0x0000 low=0x0000 high=0x0000
bias_g3 fail_count=0 first_seed=-1 first_sub=-1 worst_abs=0.012537158 worst_seed=1 worst_sub=2 threshold=0.05
bias_label=B3_R2_BIAS_WITHIN_PREREG_BAND
```

Slot/meta counts: **344,064 / 688**. The host printed `bias_sha` for all
192 seed×sub×variant×half blocks; `bias_slots=` has 344,064 values and
`bias_meta=` 688 words in `body-stdout.txt`.

## Observation and signed bias

- G2: 0 out-of-set cells. Independent slot comparison: B3 recon has
  **3 cells at baseline−1 ULP, 0 at +1 ULP, 57,341 exact** (57,344 B3
  cells total), so all are inside the both-sided allowed set. Plain
  reference: 3 cells at −1, 2 at +1, 57,339 exact.
- G3: all 32 seed×sub B3 means satisfy `|mean|<0.05`; **worst
  |mean|=0.012537158 at seed1,S2** (the same worst as the CPU baseline).
  Range of the 32 means: −0.012537158 … +0.009969202. Mean-absolute
  range 0.2389–0.2548 ULP. Pooled descriptive means:
  S0 −0.000428277, S1 −0.000989793, S2 −0.002480886,
  S3 −0.002304561 ULP. Full per-seed lines (`bias_stats`) and all
  `bias_sub`/`bias_seed` metadata are in `body-stdout.txt`.
- Numeric gate threshold and ULP definition are prereg §4 (no retuning).

## Run, gate, budget

| item | value |
| --- | --- |
| gate | ACQUIRE 17:02:39 JST (pid1783) → RELEASE 17:03:01 JST |
| gate snapshot | HELD project hexatrain-bias-1, token held, MemAvailable=10 GB (11178568 kB) at 17:02:57 |
| identity | build_id 0x0c2a600a MATCH, IDENTITY_OK=PASS, 3 deploy digests match |
| run | start 08:02:40Z, end 08:03:00Z, stop_status=0, runner exit 0 |
| body | rpc_status=0, capture=1, cleanup=0, results_ok=1; identity/body separated |
| budget | this successful run is the one session / identity / body, retry0 |

The gate event log includes the earlier two exit76 attempts, the
17:02:10 diagnostic acquisition, and the successful 17:02:39 acquisition
in `gate-audit-excerpt.txt`. The sanitized diagnostic is
`gate-diagnostic-attempt3.txt`. Historical attempt logs remain
`session-attempt1-exit76.txt` and `session-attempt2-exit76.txt`.

## Hashes (after endpoint redaction)

```
8d927413796a5d06623b49f681ea864254e6ba4fe321f28c2f04dc88c900ef2d  body-stdout.txt 1648654
6ed80a0c5d16e92763eb2d34c78a68cfa7b44cdad7772efad82fc1f0e008d0f2  body-slots.csv 1605626
6f4774299c98922e0bdf695725d30bca50ecb8a12e2b27aa83f6a3d339fd6ac9  body-meta.csv 4393
05c1f428d9465813e6797ef5aea0526e0956dd58d7881db00fe4aa20bdd9e491  session.txt 45450
05e691fc49dd6289e27746a5f2ac2728ed0638440e6bc59470007ae8c769c276  gate_status.txt 234
ef173335a493d0f7b9c39f898078a143d473d2381bc24f7a1f0b9dd0ef90334a  identity.txt 773
d5fa5ec42388481696f1cbc8ddf6ca5ed86ec680bc064cc1a47efb67e707e383  run_utc.txt 91
8e2f1e380dc1408043e94725a9c416d994009a4ac4fdf2c2346f07c50831a284  gate-audit-excerpt.txt 776
7bc9e86a128a5c54a044442687a1a74c78167bcea38be24f8b349875712228d3  gate-diagnostic-attempt3.txt 557
```

Phase E independent post-validation: **PASS** — see
[POSTVALIDATION.md](POSTVALIDATION.md). Terminal confirmed;
**bias-1 (stage②) is closed.**
