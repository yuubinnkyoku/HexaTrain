# ACCUM-CVT1 device evidence contract — same-ACC scale64/scale32 probe

Companion to [hmx-v81-accum-cvt1-device-prereg.md](hmx-v81-accum-cvt1-device-prereg.md).
Phase A 2026-12-23 JST. No device output yet.

> **Erratum (2026-12-24, Phase E).** The sentence below saying "Same
> accum-f1 schedule: fresh chain not used; each seed/variant has one
> chain clearing once" is incorrect. The implemented/run schedule is
> accum-freq1's fresh-chain schedule (n=1..16 fresh chains, mx=16,
> mma136/408), matching the registered §5 counts and device counters.
> See POSTVALIDATION. Original wording retained for audit history.

Mode50 q6, schema **`0x0C2A5011`**, stamp **`0x0C2A600E`**, trials1.
Same 8 seeds, K16, 5 frozen policy files, same primary gates. Result
array **1,572,864 ints** in two concatenated same-layout sections:
scale64 `[0..786431]`, scale32 `[786432..1572863]`. Within each section
block index `((seed*2+variant)*16+prefix_idx)*3*1024` gives
pos[1024],neg[1024],recon[1024].

Same accum-f1 schedule: fresh chain not used; each seed/variant has
one chain clearing once, readout at every prefix n=1..16. Each readout
does scale64 selectors0x0001/0x1001 then scale32 selectors0x2001/0x3001,
all Rs[0]=1. Four bias sets are loaded at init: sets0/1 from BIAS0/1
offsets10240/10496; sets2/3 from temporary 256B staging in POS/NEG
offsets4096/6144 via address|2,|3; POS/NEG are overwritten by the
first readout, bias register loaded once. Metadata: bias_loads27=4,
bias_sets29=0x03020100 (packed 0,1,2,3), word28=0x10010001, new
word41=0x30012001 (CVT3 low16=0x2001,CVT4 high16=0x3001),
word42=4096, word43=6144.

Counts per variant: mma136/408, cvt64, store64, sync200/882,
mx16, recon32 loops/512 vectors, prologue0/680, mid0/408, mma split
136/408. Per seed1082, init2, **total8658**. Metadata remains 896
words; all earlier hashes/fnv/counters stay otherwise unchanged.

Scale32 baseline and band are derived, not a new policy file:
`baseline32=(baseline64−0x0400)&0xffff`; `allowed32=baseline32±1`;
boundary mask is unchanged (`d32==d64`, all 262,144 normal).
Scale64 first section must equal accum-f1's 786,432 ints exactly.
Primary terminal uses scale64 gates only. `accum_cvt32_g2/g3/label`,
`accum_cvt32_stats`, `accum_cvt32_pooled`,
`accum_cvt32_boundary_total`, and `accum_sha32` are diagnostics.
If scale32 shows the same six with the same signed ULP differences,
that is scale-invariant and supports intrinsic ACC error; it does not
exclude a scale-proportional conversion error (pre-registered limit).

Runner `scripts/run_accum_cvt1_body.sh` only; gate project
`hexatrain-accum-cvt1`, `--min-mem 1`, no timeout; budget
1 build/1 gate/1 session/1 identity/1 body/0 retry.
