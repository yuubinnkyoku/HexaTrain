# realshape-body-0x0C2A6008 — Mode 50 stage-1 Phase A evidence

Status (2026-12-21): **Phase A registration; Phase B PASS recorded; the
single run was executed and ended
`B3_R2_REALSHAPE_HOST_CONTRACT_FAILED` (guard; no numeric interpretation,
no retry).** Binding prereg:
[docs/hmx-v81-realshape-device-prereg-1.md](../../hmx-v81-realshape-device-prereg-1.md);
contract:
[docs/hmx-v81-realshape-device-evidence-contract-1.md](../../hmx-v81-realshape-device-evidence-contract-1.md).

**Mode 50**, q=6, **schema `0x0C2A500B`, stamp `0x0C2A6008`**. One
invocation runs **S0 → S1 → S2 → S3, plain → B3 at each sub**. Results
**43,008** slots, metadata **112** words. Branch
`codex/hmx-realshape-1-20261220` from `2918362`.

S0 is the rev2 32×32 positive control (unchanged Mode49 handler);
S1 is 64×64×64 multi-tile+k; S2 is 32×32 dX with transposed weight;
S3 is 32×32 dW with both operands transposed. Frozen rev1/rev2 evidence
and all seven policy digests are unchanged.

## Binaries / evidence files

| item | value |
| --- | --- |
| `skel.bin` | 138,648 B, sha256 `05717ea366521ead391de5bfe431ba900beea20d1db3ceac8af005d8ec212a11` |
| host exe | 504,952 B, sha256 `5a121b3f50591ec61aa8411f96aca3d210f5d5615758fd758a570f030889513e` |
| stub | 8,128 B, sha256 `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1` |
| boundary-band.serialized | 14,336 B, `0c38e90c5dee578ae68ccf888220a0fb01161d66de4ae45e87549b391684d99e` |
| allowed-sets.serialized | 172,032 B, `8016f328341db7519aeeb67d1f63f49d488919b71f1e992182cdccb4a584e3dc` |
| oracle-double.serialized | 114,688 B, `ddac24df86ef39038ae2603e2f383682772f60ca7455a9e6f979595c96a92623` |
| hmx_rs_cases.h / hmx_rs_expected.h | `53171c1e…` / `5abba352…` (full values in policy-digests.csv) |

Policy boundary counts (plain+B3): S0 946 (423+523), S1 4075
(2094+1981), S2 912 (454+458), S3 1033 (534+499). CPU exact-baseline
plain/B3 ratios: 1.845322281 / 1.861274622 / 1.817747597 / 1.867582060;
the registered numeric gate threshold is **1.80 for every sub**.

## Validation (CPU only)

- `hmx_rs_independent_test.py`: **25 checks PASS**; reconstructs all
  14,336 policy slots from the fixtures and checks S0 byte identity with
  rev2, mask counts/digests, oracle, S0–S3 allowed sets and ratios.
- `probe_rs_host_selftest.c`: **29 checks PASS** (contract, per-sub
  attribution, in-set/out-of-set, numeric, subnormal, layout).
- loop-aware counter audit: **36 checks PASS**; two mandatory negatives
  `audit-negative-counter-rev1plus.txt` (extra ++ → midkernel 32/4/4 FAIL)
  and `audit-negative-counter-loop.txt` (S1 tile loop 5 → total_sync FAIL).
- disasm audit: **13 checks PASS** on the real V81 object
  (`audit.txt`): static templates 4/8/6/6/3/24, S0 Mode49 helper templates,
  bias set bit1 present; `audit-negative-bias.txt` removes the setbit and
  is FAIL.
- runner preflight: PASS at L189 for exactly one `... test 6 50"`; modified
  copies for old 6 49/48/47 all exit90 before gate (preflight-bad*.txt).
- `scripts/run_hmx_rs_cpu.ps1`: PASS (independent, host selftest, counter
  audit positive and both negatives).
- `scripts/verify.ps1 -Profile Fast`: PASS.

The copied `disasm/` contains the actual disassembly of
`run_mode50_realshape`, the three shape helper routines and the unchanged
`run_mode49_fulltile` positive control.

## Next

Vibe independent Phase B, then record Phase B PASS before the single
session. Budget: **1 build / 1 session / 1 identity / 1 body / 0 retry**;
§0 gate project `hexatrain-realshape-1`, `--min-mem 1`. No run output exists
in this directory yet.

**Phase B pre-validation: PASS** — see [PREVALIDATION.md](PREVALIDATION.md).
It records the CRLF-vs-LF note for the two generated headers: CSV hashes
are Windows CRLF bytes; Git blob (LF) hashes are
`0f7192fa…341bff` / `844047b4…16a3`. The contract gate does not use these
file digests.

**Run (2026-12-21 00:35 JST): `B3_R2_REALSHAPE_HOST_CONTRACT_FAILED`.**
Contract `first_bad=guard`, `rs_guards vtcm=0x3 l2=0x0`; budget consumed,
no retry, no numeric interpretation. See [READINGS.md](READINGS.md).

**Phase E: PASS** — [POSTVALIDATION.md](POSTVALIDATION.md) confirms the
evidence/classification and identifies the cause: Mode50 omitted the
Mode49 scalar L2 guard refill. Numerical mission question carried to a
future realshape-2 registration.
