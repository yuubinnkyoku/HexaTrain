# ACCUM-FREQ1 device evidence contract — read-frequency control

Companion to [hmx-v81-accum-freq1-device-prereg.md](hmx-v81-accum-freq1-device-prereg.md).
Phase A, 2026-12-23 JST. No device output yet.

Mode50 q6, schema **`0x0C2A5010`**, stamp **`0x0C2A600D`**, trials1.
Same logical slots262,144 / raw results786,432 / metadata896 layout
as accum-f1, same five policy digests and same oracle/allowed/boundary
files. Same gates and labels.

Only read schedule differs: for each (seed,variant,prefix n=1..16),
one fresh chain from `mxclracc` runs n steps **without intermediate
convert/store/readback**; only step n performs the retained two-convert
readout. Result layout remains `(seed,variant,prefix,cell)` with each
block pos/neg/recon.

Metadata: same offsets, 8×32 counter values changed to expected:
plain mma136,cvt32,store32,sync168,mx16,recon16/256,mma_plain136;
B3 mma408,cvt32,store32,sync850,mx16,recon16/256,prologue680/10880,
mid408/6528,mma_b3 408. Per seed1018; init2; **total_sync8146**.
word28 rs_pair0x10010001 unchanged; FNV512 unchanged.

CPU audit must see two fresh loops n1..16 and j<n, readout only when
j==n−1, mx16 values and total8146. Disasm same convert sequence
0x0001 then0x1001, main syncht11, mxclracc2, no intermediate
convert/store. It also sees five `0x5a5a5a5a` sites because the
compiler duplicated branch structure; sentinel semantic unchanged.

`scripts/run_accum_freq1_body.sh` only gate entry; project
`hexatrain-accum-freq1`, `--min-mem 1`, no timeout, budget
1 build/1 gate/1 session/1 identity/1 body/0 retry. Discriminator is
all-result diff vs accum-f1 (786,432 ints), per prereg §2.
