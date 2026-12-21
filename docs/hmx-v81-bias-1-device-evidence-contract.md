# Bias-1 (Mode 50, N=8 seeds) device evidence contract

Companion to [hmx-v81-bias-1-device-prereg.md](hmx-v81-bias-1-device-prereg.md).
Phase A, 2026-12-22. No device output is referenced here.

Mode **50**, q=6, schema **`0x0C2A500D`**, stamp **`0x0C2A600A`**, trials1.
Results exactly **344,064** ints (zero-extended u16), metadata **688**
words. Seed block k starts at k*43008; inside a block use the
realshape-2 offsets (S0 0, S1 6144, S2 30720, S3 36864; variant0 plain,
variant1 B3; branches pos/neg/recon).

Metadata: 0..8 generic; word9/12 build id,10 selector 0x0632,11 schema,
13 sentinel0,14 failure0,15 first_bad0,16 address_gate0x1F,17 cleanup0,
18 VTCM guard3,19 L2 guard3,20 untouched1,21/22 guard echo,
23..26 operand log (0x46543001/2/3,len3),27 bias loads2,28 rs pair
0x10000001,29 bias sets0x00000100,30/31 bias0=10240,bias1=10496,
32..34 restore FNV pre/post/wgt,35 restore match1,36 total_sync **890**,
37 seed count8,38 init sync2,39..47 zero.

Per-seed record base = 48 + seed*80, sub field at +sub*16. Each sub has
the realshape-2 16-field layout: counts total/plain/b3; recon loops/
vectors; mid tiles/vectors; prologue tiles/vectors; sync; FNV
ahi,alo,whi,wlo,plain_act,plain_wgt. Tail: +64 seed_lo,+65 seed_hi,
+66 echo_vtcm,+67 echo_l2; +68..79 zero. Full expected counts are in the
prereg §5 and `hmx_bias_contract.h`; the only sync differences from
realshape-2 are S0=11 (generic helpers instead of old Mode49) and total
sync114→890 (8×111 + init2). S1 remains78 (76 + per-seed guard2).

Policy files are registered once and referenced by per-seed index:
`hmx_bias_expected_*` length 114688; `hmx_bias_allowed_recon_low/high`
are raw FP16 `r0±1` for every policy slot; G2 for B3 requires
`low <= observed_recon_bits <= high`. Plain is reference-only.
`hmx_bias_boundary_mask` uses realshape-2's `d<=0.25 ULP` definition and
is report-only (total57222; per sub 8137/32859/8099/8127).
Digests: boundary `0f277411…`, allowed `28d21a2b…`, oracle `9cf77a9f…`,
cases.h `f59ddae7…`, expected.h `b2164f7c…` (full values in
`policy-digests.csv`).

Contract check: `hmx_bias_contract_check` verifies generic, schema,
selector, build, guards, echo, untouched, sentinel, address gate,
failure, cleanup, logs, bias/rs, restore, total sync, seed count, init
sync, then all 8 seed ids and 8×4 sub count/FNV records against
`hmx_bias_fnv`. `hmx_bias_observe_host` computes G2 out-of-set count and
32 B3 (seed×sub) mean signed errors; label order is
`B3_R2_BIAS_CONTRACT_FAILED` → `B3_R2_BIAS_CELL_OUT_OF_SET` →
`B3_R2_BIAS_OUT_OF_BAND` → `B3_R2_BIAS_WITHIN_PREREG_BAND`.
ULP definition and threshold are in prereg §4. `bias_slots=` has 344064
values and `bias_meta=` 688 words; `bias_sha` is per seed×sub×variant×half
(192 lines) canonical LE-u16 sha256.

Runner `scripts/run_bias_body.sh` is the only gate entry (self-gate after
preflight 6 50 exactly once, old 6 49/48/47 absent, exit90 otherwise).
§0 gate project `hexatrain-bias-1`, `--min-mem 1`, no timeout; budget
1 build/1 gate/1 session/1 identity/1 body/0 retry.
