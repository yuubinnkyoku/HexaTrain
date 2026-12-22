# ACCUM-F1 device evidence contract — retained second convert

Companion to [hmx-v81-accum-f1-device-prereg.md](hmx-v81-accum-f1-device-prereg.md).
Phase A 2026-12-22. No device output is referenced here.

Mode50 q6, schema **`0x0C2A500F`**, stamp **`0x0C2A600C`**, trials1.
All accum-1 shapes, layouts, result/meta field offsets, thresholds,
labels and expected counts/sync/FNV are unchanged. Only:

- metadata word28 `rs_pair` = **`0x10010001`** (was0x10000001);
- the two convert selectors in `hmx_rs_convert_and_read` are
  **0x0001 then 0x1001** (second has Rs[0]=1 retain; old0x1000
  clear+swap must be absent from the accum path);
- schema/stamp/build and skel/host hashes new.

All frozen policy data remains byte-identical to accum-1 (boundary
`83e04a0d…`, allowed `d1dc5b0b…`, oracle `43bf3169…`, cases
`4c56c6a6…`, expected `4583ac59…`); `body-slots` remains 786,432 raw
ints, metadata 896 words. Contract check expects meta28=0x10010001,
schema0x0C2A500F; all other word checks identical (plain sync48,
B3 sync130, total1426, init2, mx1, step FNV512).

Disasm audit must see, at the two convert sites of
`hmx_rs_convert_and_read`:
`r6=#0x1; cvt.hf=acc(r6); r7=#0x1001; cvt.hf=acc(r7)`.
The disasm audit now also checks old-rs-pair absent / new pair present.
The runner is `scripts/run_accum_f1_body.sh`; gate project
`hexatrain-accum-f1`, `--min-mem 1`, no timeout; budget
1 build/1 gate/1 session/1 identity/1 body/0 retry.
