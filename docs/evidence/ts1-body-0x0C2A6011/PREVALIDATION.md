# ts-1 Phase B independent pre-validation: PASS — run authorized

Date: 2026-12-28 JST. Vibe validated the pushed GitHub commit
**`50a7f43`** (parent `0af5d58`, single commit, 29 files), without
device access. Knowledge §122 records the result. **Phase B PASS;
one run is authorized.**

## Verified

| item | result |
| --- | --- |
| lineage | `50a7f43` → `0af5d58` → `7b31ce2`; single commit, 29 files ✓ |
| six fixture SHA-256 values | regenerated independently from the seed; all match ✓ |
| frozen constants | beta 0x3B33, lr 0x251F, -lr 0xA51F, a/b/c ✓ |
| 96 predictions vs Vibe frozen.json | 66 bit-exact; remaining 30 within 2 ulp ✓ |
| handler source | momentum/NS5/update/loop carry, six diagonal wlo=zero, buf0=0, NCA^T on the weight port, readout/order ✓ |
| independent counter enumeration | matches EXPECT_STEP_P/B, all totals and 24× per-step blocks ✓ |
| contract header | fail-closed; all 24 steps × both arms counts checked ✓ |
| negative lr-flip control | DSH 3.28852 vs Vibe 3.2889; both ≈600× outside band → REJECT ✓ |
| CPU test 73 PASS | genuine independent audit (fixture regeneration, oracle, all predictions, corrected FTZ, negative control) ✓ |
| runner / probe_dsp wiring | pre-gate self-check, §0 gate, 1body/0retry; wiring correct ✓ |
| prereg, evidence contract, worklog §140, research priorities | consistent with the instruction ✓ |

Vibe also checked the fixtures, cases header, generated oracle/prediction
headers and committed digest chain independently. The pass is based on the
GitHub commit because the local mount was unavailable; this is the
authoritative path.

## Non-blocking notes

- 30/96 prediction values differ by 1–2 ulp between Vibe's independent
  environment and DSH (`pred-table.csv`): BLAS reduction-order difference,
  roughly 15 orders of magnitude inside the 3× band slack. Not a gate.
- Negative-control t24: DSH 3.28852 vs Vibe 3.2889. This is a divergent
  orbit, so f16-boundary-level implementation/accumulation differences
  amplify over 24 steps. Both values are far outside the registered
  band (about 600×) and the REJECT is unambiguous. Not a gate.

## Authorization and boundary

- PASS is recorded before the body; **run once** with
  `scripts/run_ts1_body.sh` (project `hexatrain-ts1`, `--min-mem 1`,
  no timeout). Budget **1 build / 1 gate / 1 session / 1 identity / 1
  body / 0 retry**.
- Contract fail → fail closed, no numeric interpretation, no retry.
- After the run, raw results/meta go to Vibe for Phase E independent
  relL2/band/observed-branch/P-ceiling/count verification.
