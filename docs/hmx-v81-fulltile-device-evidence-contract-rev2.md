# Full-tile B3+R2 rev 2 device evidence contract

Companion to [hmx-v81-fulltile-device-prereg-rev2.md](hmx-v81-fulltile-device-prereg-rev2.md).
Phase A, 2026-12-20. No device output is referenced here.

Rev2 is rev1's contract with: Mode 49 unchanged, **schema `0x0C2A500A`,
stamp `0x0C2A6007`**, new evidence dir `docs/evidence/fulltile-body-0x0C2A6007/`,
and the one-line counter fix (no other handler/kernel/policy change).
Rev1's device evidence contract remains the normative description of
everything not repeated here; all scientific arrays/policies are
byte-identical.

## 1. Registered artifacts

- Results: `HMX_FT_RESULT_SLOTS=6144`; metadata `HMX_FT_METADATA_LEN=56`.
- Result layout and all policy arrays: identical to rev1:
  sub0 P at 0/1024/2048 and sub1 B at 3072/4096/5120 for
  pos/neg/recon.
- `hmx_ft_cases.h`: sha256
  `e5193d9980150245f7a0e0a6d9d7361db7be22c999c1a95594053dee1f0d47a3`.
- `hmx_ft_expected.h`: byte-identical to rev1. Boundary counts 423/523.
- `boundary-band.serialized` sha256
  `e251d3aa31a2fb31da10e4f0a68a427b6d80a3c92efbf25eabd1c5c8f4c55e07`;
  `allowed-sets.serialized` sha256
  `ce89e427e2e0aaf255646b1fc6a024b332e5ab558538bab477e6c2a8c71696e3`.
- `policy-digests.csv` 7 rows identically equal to rev1.
- `scripts/audit_hmx_ft_counters.py` additionally checks the source
  arithmetic: midkernel_tiles 1+2=3, midkernel_vectors 16+32=48,
  prologue_tiles 5, prologue_vectors=5×16=80, sync sites 14 and
  ++sync_count 14. Negative control is the rev1 handler (4).

## 2. Metadata changes (all other rev1 requirements stand)

Words 0..8 generic are unchanged. The only expected-value changes from
rev1:

| word | rev2 required value |
| ---: | --- |
| 9,12 | `0x0C2A6007` (BUILD_ID, BUILD_ID2) |
| 11 | `0x0C2A500A` (SCHEMA) |
| 10 | `0x0631` (mode49, q6) — unchanged |

All other words:
13 `0x04040402`; 14 `0x02020101`; 15 `0x02020301`;
16=2, 17=32, 18=2; 19=`0x10000001`; 20=`0x00000100`;
21=10240,22=10496; 23=3,24=3; 25=1; 26=0,27=0; 28=`0x1F`; 29=0;
30,31 diagnostic echo (expected `0x5A5A5A5A`, non-gate);
32..34 `0x46543001/2/3`, 35=3;
36..38 all `0x8B88609F`, 39=1; 40=3,41=48,42=5,43=80;
44=`0xC6231266`,45=`0x8B88609F`,46=`0xC6231266`,47=`0x3B2D22D2`,
48=`0x8B88609F`,49=`0xA66AF695`; 50=14; 51=0; 52..55 reserved0.
Exact meta definitions are those in `hmx_ft_contract.h` and the rev1
evidence contract §4.

## 3. Classification

Unchanged from rev1: host contract first; then structural/layout,
`B3_R2_BOUNDARY_DEVIATION_OUT_OF_SET`, subnormal-only
`B3_R2_HVX_SUB_FTZ_OBSERVED`, numeric/MAE gate, otherwise
`B3_R2_FULL_TILE_SUPPORTED`. Contract failure mapping remains:
operand_log/restore_checksum/stream_counts/operand_fnv →
`B3_R2_OPERAND_SUPPLY_BLOCKED`; sync_count → `B3_R2_SYNC_UNPROVEN`;
other → `B3_R2_HOST_CONTRACT_FAILED`. Per-cell comparison against the
registered allowed sets is the gate; digests are report-only.

**`stream_counts` rev2 expected:** `midkernel_tiles=3`,
`midkernel_vectors=48`, `prologue_tiles=5`, `prologue_vectors=80`,
`sync_count=14`.

## 4. Phase A evidence mapping

`docs/evidence/fulltile-body-0x0C2A6007/` contains the rev2 `skel.bin`,
`host.sha256`, `stub.sha256`, `audit.txt` (disasm + counter),
`audit-negative-bias.txt`, `audit-negative-counter.txt`, `disasm-handler.txt`,
`nm.txt`, the copied frozen policy files, `preflight-pass.txt`,
`preflight-bad47.txt`, `preflight-bad48.txt`, and README.

`scripts/run_fulltile_body.sh` is the only entry (self-gates after
preflight). It checks exact `6 49` and absence of old 6 47/6 48; failure
exits90 before gate. After Phase B PASS it is run exactly once, with
project `hexatrain-fulltile-rev2`, `--min-mem 1`, no timeout.
