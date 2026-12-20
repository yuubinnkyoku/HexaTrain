# Full-tile rev 2 — Phase B independent pre-validation record

Date: 2026-12-20. Validated branch `codex/hmx-fulltile-rev2-20261220`,
commit `28e7e8b` (parent rev1 head `86727d8`, 31 files +4316/−25).
Mode 49, schema `0x0C2A500A`, stamp `0x0C2A6007`.
**Result: Phase B PASS — all gate items agree. No device was touched.**

## Verified

- GitHub: `28e7e8b` is branch head, pushed; parent is rev1 head `86727d8`.
  No run files (session/identity/body-*) exist in the 6007 evidence dir;
  rev1 evidence (6006, 29 files) is unchanged.
- Minimal handler diff: `hmx_mode49_ft.h` is exactly +1/−1:
  `++midkernel_tiles; midkernel_tiles += 2;` → `midkernel_tiles += 2;`.
  The rest is schema/stamp, paths, audit and docs.
- Frozen data: `hmx_ft_cases.h`/`hmx_ft_expected.h` blob SHA equal rev1.
  Policy copy 5 files (allowed/boundary CSV+serialized, policy-digests)
  byte-identical to 6006. Seven digests equal the frozen values
  (49b0…,5f61…,e519…,0e58…,6875…,e251…,ce89…).
- Independent counter audit: tiles = Wlo `++` + `+=2` = 3;
  vectors 16+32=48; prologue 5/80 (`*16` assignment only);
  syncht 14 = `++sync_count` 14; no post-increment alternative or
  direct assignment. The rev1 source negative control is recorded:
  `FAIL midkernel_tiles_delta_3` with tiles=4.
  Disasm 25 PASS + counter 6 PASS on the V81 object; bias-index
  negative control re-confirmed.
- Preflight: PASS L186 exact `6 49`, old args absent; bad47/48 exit90,
  gate not acquired. Gate command project `hexatrain-fulltile-rev2`,
  `--min-mem 1`.
- PC sha256sum: skel.bin = build/d8skel/fulltile-body-r2.so 84,952 B
  `83f28b44…`, host 221,992 B `6cd77f73…`, stub 8,128 B `04539410…`;
  all match the registration and runner EXPECT_* values.
- Prereg rev2/contract: §0 gate, unchanged policy (explicitly not
  feeding back rev1 observation), counter audits (a)/(b), inherited
  decision tree, metadata diff only w9/w12 stamp and w11 schema,
  budget 1/1/1/0, `PROVEN` forbidden.
- Minor documentation fix included in this record commit:
  `hmx_ft_contract.h` header comment now points to
  `docs/hmx-v81-fulltile-device-prereg-rev2.md` (was rev1 path).
  No functional effect.

The one full-tile rev2 session is now permitted under §0 and the standing
approval: `bash scripts/run_fulltile_body.sh` (self-gating after preflight),
project `hexatrain-fulltile-rev2`, `--min-mem 1`, no timeout,
1 build / 1 session / 1 attempt / 0 retry.
