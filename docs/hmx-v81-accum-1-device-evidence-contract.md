# ACCUM-1 (Mode 50, 8 seeds × 16 prefixes) device evidence contract

Companion to [hmx-v81-accum-1-device-prereg.md](hmx-v81-accum-1-device-prereg.md).
Phase A, 2026-12-22. No device output is referenced here.

Mode **50**, q=6, schema **`0x0C2A500E`**, stamp **`0x0C2A600B`**,
trials1. Shape fixed S0 type 32×32/1,024 cells/k32; seeds
`0xE3C0117E5EEDF00D+i` (i0..7); K16; plain then B3.

## Logical slots and raw results

**Logical slots 262,144** =8×2 variants×16 prefixes×1024 cells in
`(seed,variant,prefix,cell)` order. Raw **results 786,432 ints**: for
each block `blk=(seed*2+variant)*16+(prefix-1)`, base
`blk*3*1024`: pos[1024], neg[1024], recon[1024]. Oracle/allowed/boundary
arrays are indexed by `blk*1024+cell` (262,144 entries, plain==B3
duplicated). `body-slots.csv` is the 786,432 raw ints; `body-meta.csv`
is 896 words.

## Metadata contract

Global: 0..8 generic; 9/12 build id,10 selector (mode50,q6),11 schema
0x0C2A500E,13 sentinel0,14 failure0,15 first_bad0,16 address_gate0x1F,
17 cleanup0,18 VTCM guard3,19 L2 guard3,20 untouched1,21/22 echo
0x5A5A5A5A,23..26 operand log (0x46543001/2/3,len3),27 bias loads2,
28 rs pair0x10000001,29 bias sets0x100,30/31 bias0=10240,bias1=10496,
32..35 restore pre/post/wgt and match1,36 **total_sync=1426**,37 seeds8,
38 init_sync2,39 K16,40 gate points5,41..47 zero.

Per seed at 48+seed*4: seed_lo,seed_hi,echo_vtcm,echo_l2.
Per seed×step at 80+(seed*16+step)*4: `ahi,alo,whi,wlo` operand FNV
(same operands for both variants). Per seed×variant at
592+(seed*2+variant)*16: mma,cvt,store,sync,mx,recon_loops,
recon_vectors,pro_tiles,pro_vectors,mid_tiles,mid_vectors,mma_plain,
mma_b3 and 3 reserved zero; 848..895 zero. Expected per variant:
plain `{mma16,cvt32,store32,sync48,mx1,recon16/256,pro0/0,mid0/0,
mma_plain16,mma_b3 0}`; B3
`{mma48,cvt32,store32,sync130,mx1,recon16/256,pro80/1280,mid48/768,
mma_plain0,mma_b3 48}`. S1 guard sync2 is assigned to B3.
Per-step deltas: plain 1 MMA/3 sync; B3 3 MMA/8 sync; mxclracc only
once per variant chain (2 per seed). Total=8×178+2=1426, init2.

## Checks, classifier and data

`hmx_accum_contract_check` verifies all of the above and passes
`hmx_accum_step_fnv[8][16][4]` as the operand FNV oracle.
`hmx_accum_observe_host` computes:
- G2: B3 recon raw bits in `[allowed_low,allowed_high]` for all
  seed×prefix×cell. out_of_set cells any → `B3_R2_ACC_CELL_OUT_OF_SET`.
- G3 err = `(fp16_decode(obs) − 64·oracle)/ULP(obs bits)` (q6 domain,
  no /64); `ULP=e_bits==0 ? 2^-24 : 2^(e_bits−25)`; prefix own observed
  exponent. G3a all 8×5 (gate n1,2,4,8,16) |mean|<0.05; G3b pooled
  mean|e|(n) in [0.20,0.35]; G3c pooled mean|e|(16)−(1)<0.05.
  G3 violation plus the prereg §3 monotonic rule →
  `B3_R2_ACC_ERROR_GROWTH_DETECTED`; other G3 violation →
  `B3_R2_ACC_OUT_OF_BAND`; all pass → `B3_R2_ACC_ROUNDING_DOMINATED`.
  First match: contract fail → `B3_R2_ACC_CONTRACT_FAILED`.
- Reference only: plain stats and boundary-band census (per prefix).
- Diagnostic host fields: `accum_stats seed,n`, `accum_boundary`,
  `accum_pooled`, 768 `accum_sha seed,variant,prefix,half` lines,
  then `accum_slots=` (786432 ints) and `accum_meta=` (896 words).

Policy: oracle `43bf3169…`, allowed `d1dc5b0b…`, boundary
`83e04a0d…`, cases.h `4c56c6a6…`, expected.h `4583ac59…` (full in
`policy-digests.csv`). boundary band is `bdist_ulp(oracle)<=0.25`
duplicated per variant: 131,522 stored bits; unique seed×prefix×cell
65,761. allowed-sets serialized `<2H` (low,high) per slot:
low=baseline−1 raw, high=baseline+1 raw; midpoint=baseline all
262,144 entries (CPU PASS).

Runner `scripts/run_accum_body.sh` is the only gate entry;
self-gate after preflight requires exact one `6 50`, old6 49/48/47
absent, exits90 otherwise. §0 gate project `hexatrain-accum-1`,
`--min-mem 1`, no timeout; budget 1 build/1 gate/1 session/
1 identity/1 body/0 retry. Terminal labels as prereg §3.
