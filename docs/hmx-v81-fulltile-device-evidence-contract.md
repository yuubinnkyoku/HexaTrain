# Full-tile B3+R2 rev1 device evidence contract

Companion to [hmx-v81-fulltile-device-prereg-rev1.md](hmx-v81-fulltile-device-prereg-rev1.md).
Phase A, 2026-12-20. No device output is referenced here.

## 1. Registered artifacts

- Mode `49`, q=6, schema `0x0C2A5009`, stamp `0x0C2A6006`.
- Result slots: `HMX_FT_RESULT_SLOTS=6144` = 2 subcases × 3072.
- Metadata words: `HMX_FT_METADATA_LEN=56` (words 0..8 generic; 9..51
  full-tile fields; 52..55 reserved zero).
- Frozen operands: `hmx_ft_cases.h` (6 arrays × 1024 u16 from the frozen
  `operands_deploy` serialization, sha256
  `e5193d9980150245f7a0e0a6d9d7361db7be22c999c1a95594053dee1f0d47a3`).
- Generated policy arrays: `hmx_ft_expected.h`; evidence CSVs and
  serialized tables in `docs/evidence/fulltile-body-0x0C2A6006/`.
- Six frozen CPU digests are recorded in prereg §2; they were independently
  re-derived from the dump (`policy-digests.csv`). The new policy adds:
  `boundary-band.serialized` (2048 B) sha256
  `e251d3aa31a2fb31da10e4f0a68a427b6d80a3c92efbf25eabd1c5c8f4c55e07`,
  `allowed-sets.serialized` (24576 B) sha256
  `ce89e427e2e0aaf255646b1fc6a024b332e5ab558538bab477e6c2a8c71696e3`.

## 2. Result layout

All slots are zero-extended u16 values in decoded cell order `s*32+o`.

| base | contents |
| ---: | --- |
| 0 | P out_pos [0..1023] |
| 1024 | P out_neg [1024..2047] |
| 2048 | P out_recon [2048..3071] |
| 3072 | B out_pos [3072..4095] |
| 4096 | B out_neg [4096..5119] |
| 5120 | B out_recon [5120..6143] |

The host checks exactly 6144 slots, every slot in 0..0xFFFF, and that no
slot equals the output sentinel `0xA5A5` (`HMX_FT_META_SENTINEL_HITS == 0`).

## 3. Policy arrays and canonical serialization

- `hmx_ft_boundary_mask[2][1024]` (P then B): count P=423, B=523.
- `hmx_ft_expected_pos/neg/recon[2][1024]` = exact-double baseline after
  clamp (see prereg §4.3).
- `hmx_ft_allowed_pos_alt[2][1024]` and
  `hmx_ft_allowed_recon_alt[2][1024]` = `p1` and `r1` (for non-boundary
  equal to base).
- `boundary-band.serialized`: concatenated 0/1 mask bytes P then B, 2048 B.
- `allowed-sets.serialized`: for P then B and cell 0..1023, one little-endian
  `<6H` record `(mask, p0, p1, n0, r0, r1)` = 12 bytes/cell =24576 B.
- `hmx_ft_oracle_y[1024]` is the double true oracle and its bitwise
  little-endian serialization has sha256
  `5f61ff948a808595521b4b428aac916b62b6b70e6653fe9dd6686b7f0ada02c0`.
- Boundary policy: non-boundary cells strict `(p0,n0,r0)`; boundary
  `out_pos∈{p0,p1}`, `out_neg=={n0}`, `out_recon∈{r0,r1}`. `p1=p0+1` in
  raw fp16 bits (assert no overflow to inf). `r1=RN16(fp16(p1)−fp16(n0))`.

These arrays are the new policy; the old CPU f32-chain expected recon
arrays (0x0e58… /0x6875…) remain frozen provenance. They differ from the
exact baseline at cell260 exactly as described in prereg §2 and are not a
gate.

## 4. Full metadata word table (56 words)

Generic words 0..8 are identical to the other modes: `0=0x484D5831`,
`1=81`, `2=12288`, `3=elapsed`, `4=0`, `5=0`, `6=0`, `7=1`, `8=1`.
The remaining table (word: required):

| word | field | required |
| ---: | --- | --- |
| 9,12 | BUILD_ID, BUILD_ID2 | `0x0C2A6006` each |
| 10 | SELECTOR | `0x0631` (mode49, q=6) |
| 11 | SCHEMA | `0x0C2A5009` |
| 13 | COUNTS_TOTAL | `0x04040402` = mxclracc2, mma4, convert4, store4 |
| 14 | COUNTS_P | `0x02020101` = 1,1,2,2 |
| 15 | COUNTS_B | `0x02020301` = 1,3,2,2 |
| 16,17 | RECON_LOOPS, RECON_VECTORS | 2, 32 |
| 18 | BIAS_LOADS | 2 |
| 19 | RS_PAIR | `0x10000001` (0x1 then 0x1000) |
| 20 | BIAS_SETS | 0,1 = `0x00000100` |
| 21,22 | BIAS0_ADDR, BIAS1_ADDR | 10240, 10496 |
| 23,24 | VTCM_GUARD, L2_GUARD | 3,3 (both regions intact) |
| 25 | UNTOUCHED | 1 |
| 26,27 | FAILURE, FIRST_BAD | 0,0 |
| 28 | ADDRESS_GATE | `0x1F` |
| 29 | CLEANUP | 0 (run() writes after handler) |
| 30,31 | GUARD_ECHO_VTCM/L2 | diagnostic non-gate; expected `0x5A5A5A5A` |
| 32,33,34 | LOG0,LOG1,LOG2 | `0x46543001,0x46543002,0x46543003` |
| 35 | LOG_LEN | 3 |
| 36,37,38 | RESTORE_FNV_PRE/POST/WGT | each `0x8B88609F` |
| 39 | RESTORE_MATCH | 1 |
| 40,41 | MIDKERNEL_TILES/VECTORS | 3,48 |
| 42,43 | PROLOGUE_TILES/VECTORS | 5,80 |
| 44,45 | FNV_P_ACT,FNV_P_WGT | `0xC6231266`,`0x8B88609F` |
| 46 | FNV_AHI | `0xC6231266` |
| 47 | FNV_ALO | `0x3B2D22D2` |
| 48 | FNV_WHI | `0x8B88609F` |
| 49 | FNV_WLO | `0xA66AF695` |
| 50 | SYNC_COUNT | 14 |
| 51 | SENTINEL_HITS | 0 |
| 52..55 | reserved | 0 (not a gate in this revision) |

`HMX_FT_META_GUARD_ECHO_*` are diagnostic only and must not make the
contract fail.

## 5. Host classification contract

The all-in-one contract check first evaluates metadata, result shape/range,
rpc/capture/close, guards/untouched/sentinel, counts, Rs/bias/index,
operand-log, restore checksum, stream counts, FNV and sync count. If it
fails:

- first_bad `operand_log` / `restore_checksum` / `stream_counts` /
  `operand_fnv` → `B3_R2_OPERAND_SUPPLY_BLOCKED`;
- first_bad `sync_count` → `B3_R2_SYNC_UNPROVEN`;
- all other failures → `B3_R2_HOST_CONTRACT_FAILED`.

If contract passes:

1. any cell with both out_pos and out_neg nonzero →
   `B3_R2_LAYOUT_OR_RESOURCE_BLOCKED`.
2. any boundary-band cell outside its allowed tuple →
   `B3_R2_BOUNDARY_DEVIATION_OUT_OF_SET`.
3. any non-boundary strict mismatch: if the only bad cells are the designated
   `(s3,o30)` and `(s3,o31)` → `B3_R2_HVX_SUB_FTZ_OBSERVED`, otherwise
   `B3_R2_NUMERICAL_BLOCKED`.
4. if plain/b3 MAE ratio <1.80 or worsened>0 → `B3_R2_NUMERICAL_BLOCKED`.
5. otherwise `B3_R2_FULL_TILE_SUPPORTED`.

Additional printed observations (not gate): per-cell mismatch counts for
the boundary set, alt candidate usage, both-nonzero, subnormal bad, MAE
ratio/improved/equal/worsened, per-half SHA-256 digests for each subcase,
raw `ft_slots` and `ft_meta`. The classification is per-cell; digests are
reported only.

## 6. Evidence capture

- Full host stdout (`body-stdout.txt`) includes all `ft_*` lines and the raw
  slot/meta comma-separated lines.
- `body-slots.csv` and `body-meta.csv` are extracted from `ft_slots=` and
  `ft_meta=` after trimming newline; length must be 6144/56.
- `session.txt`, `identity.txt`, `run_utc.txt`, `gate_status.txt`,
  `gate_audit_excerpt.txt`, `device_dir.txt`, `skel.bin`, `skel.sha256`,
  `host.sha256`, `stub.sha256` follow the prior N1 evidence discipline.
- Phase E uses LF-normalized text hashing and the §78 three-point chain:
  local sha256 == GitHub blob text sha256 == server model recomputation.
