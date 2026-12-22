# accum-body-0x0C2A600B — ACCUM-1 (Mode 50, 8 seeds × 16 prefixes) Phase A evidence

Status (2026-12-22): **Phase E PASS; terminal confirmed
`B3_R2_ACC_CELL_OUT_OF_SET`. Contract PASS but G2 out-of-set
122,848/131,072 B3 cells (prefix1 only in-set). No retry.**
See [READINGS.md](READINGS.md) and
[POSTVALIDATION.md](POSTVALIDATION.md). The design record below is the Phase A
registration.
Binding prereg:
[docs/hmx-v81-accum-1-device-prereg.md](../../hmx-v81-accum-1-device-prereg.md);
contract:
[docs/hmx-v81-accum-1-device-evidence-contract.md](../../hmx-v81-accum-1-device-evidence-contract.md).

**Mode 50 / q=6 / schema `0x0C2A500E` / stamp `0x0C2A600B`**, branch
`codex/hmx-accum-1-20261222` from bias-1 head `d63b7b9`. Shape fixed to
S0 type 32×32/1,024 cells/k32; **N=8 seeds** (bias-1 list) × **K=16
prefixes** × plain/B3. One invocation returns **786,432 raw result ints**
(**262,144 logical output slots**). Metadata **896 words**.

## Chaining and layout

Per seed/variant one in-acc chain: `acc_0=0`, `acc_n=acc_{n-1}+A_n·W_n`,
`mxclracc` once at chain start (2 sites per seed); after **every** step
the prefix is converted/read. W then X per cell; per-step PRNG state
`seed_i XOR ((j+1)*0x9E3779B97F4A7C15 mod2^64)` fed to the registered
xorshift64 and 4u−2 mapping. Results order is
`(seed,variant,prefix,cell)` logical, raw block
`blk=(seed*2+variant)*16+(prefix−1)`, base `blk*3*1024` =
`pos[1024],neg[1024],recon[1024]`. `body-slots.csv` is raw 786,432.

Policy arrays are 262,144 entries in the same
seed→variant→prefix→cell order; oracle unique logical count is
8×16×1,024=131,072, duplicated for plain and B3 in the stored arrays.
All prefix baselines are nonzero normal; max|64·oracle|=7827.943585.
`allowed_low/high = baseline raw∓1`, midpoint exact.
Boundary-band (`bdist_ulp(oracle)<=0.25`) is duplicated: **131,522**
stored bits, **65,761** unique logical cells. Report-only.

## Files and digests

| item | value |
| --- | --- |
| skel.bin | **1,137,752 B**, sha256 `08d622107c4acde5ebe32974a64a4ce31dee5f2e99de9b689ede869dc3ad11bc` |
| host exe | **4,166,336 B**, sha256 `7e16f00cc83bcd4bf5f0cc45b6f03e8b46541e929e9e945217a6132b3dad57cc` |
| boundary-band.serialized | 262,144 B `83e04a0d…0e9aa97ec5` |
| allowed-sets.serialized | 1,048,576 B `d1dc5b0b…99ab14de` |
| oracle-double.serialized | 2,097,152 B `43bf3169…8ebe640ec` |
| hmx_accum_cases.h | `4c56c6a6…31d44edb60` |
| hmx_accum_expected.h | `4583ac59…bcf41c60` |

## Counts and sync (per seed, exact)

| variant | mma | cvt | store | sync | mx | recon loops/vectors | prologue | mid | mma_plain/b3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| plain | 16 | 32 | 32 | 48 | 1 | 16/256 | 0/0 | 0/0 | 16/0 |
| B3 | 48 | 32 | 32 | 130 | 1 | 16/256 | 80/1280 | 48/768 | 0/48 |

Per-step: plain 1 MMA/3 sync; B3 3 MMA/8 sync. Per seed 178; initial
true sync 2; **total_sync 1426**. per-step operand FNV
8×16×4 in metadata at 80+(seed*16+step)*4. Metadata contract is in
prereg §4 / contract header.

## CPU validations

- `hmx_accum_cpu_test.py`: **12 PASS** (baseline normal, allowed±1
  midpoint for 262144 entries, oracle duplication, boundary count,
  baseline G3a/G3b/G3c). Baseline gate max|mean|=0.020212888; pooled
  mean|e| gate =0.250260080,0.251793211,0.247818931,0.252284414,
  0.250118833; delta16−1=−0.000141246; all-prefix mean|e| range
  0.239553–0.259489, all-prefix max|mean|=0.023135728 (seed4,prefix14).
- `probe_accum_host_selftest.c`: **25 PASS** (contract mutation,
  G2 out-of-set, all terminal labels synthetic, boundary 65761,
  baseline ROUNDING_DOMINATED).
- `audit_hmx_accum_counters.py`: **21 PASS**; `audit_hmx_accum_disasm.py`:
  **7 PASS** (main syncht11, mxclracc2, two convert calls, echo).
- preflight PASS at L189 exact `6 50`; bad 49/48/47 exit90.
- `verify.ps1 -Profile Fast`: PASS (all previous CPU suites included).

The four accum-specific negatives (acc clear / chain K off-by-one /
stale operands / missing prefix store) and the four inherited negatives
were **not built in Phase A**; fail-closed coverage is argued in prereg
§5 (oracle/FNV/G2 and count/range checks). Phase B may accept this
non-blocking, as with bias-1.

**Phase D result:** `B3_R2_ACC_CELL_OUT_OF_SET` — see [READINGS.md](READINGS.md).
Contract PASS, guards3/3, sync1426; G2 out-of-set122,848 (B3),
first seed0 prefix2 cell0. Prefix1 is all in-set; prefix2–16 fail.
Observed prefix n≥2 matches the single-step rounding for 122,808/122,880
cells (consistent with accumulator not surviving prefix readout;
Phase E to investigate). No retry.

**Phase B pre-validation: PASS** — see [PREVALIDATION.md](PREVALIDATION.md).
Vibe independently rebuilt all digests/statistics, checked all 512 FNVs
and the selftest, and ran a 15-mutation sensitivity test (14 DETECTED;
one static guard blind spot is non-blocking because the device contract
catches it). The four accum-specific negatives remained not built and
were accepted as non-blocking.
