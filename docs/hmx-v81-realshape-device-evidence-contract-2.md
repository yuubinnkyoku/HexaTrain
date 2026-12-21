# B3+R2 realshape stage 1 rev 2 (Mode 50) — device evidence contract

Companion to
[hmx-v81-realshape-device-prereg-2.md](hmx-v81-realshape-device-prereg-2.md).
Phase A, 2026-12-21. No device output is referenced here.

Mode **50**, q=6, schema **`0x0C2A500C`**, stamp **`0x0C2A6009`**, trials1.
Results **43,008** slots, metadata **112** words. Result and metadata
layouts, all 14,336 policy slots, boundary/allowed/oracle files, and all
policy/oracle digests are exactly those of realshape-1 (same file bytes).
The only expected metadata change from realshape-1:

- word 11 schema `0x0C2A500C`; words 9/12 build id `0x0C2A6009`.
- **S1 sub record sync (base48+16+9 = word73): 78**;
- **global TOTAL_SYNC word36: 114** (S0 14, S2 11, S3 11 unchanged).
- GUARD_ECHO words21/22 are now Mode50's own scalar reads (diagnostic only,
  not gate; expected 0x5A5A5A5A when landed).

All other required metadata values and contract gate fields are the same
as [the realshape-1 evidence contract](hmx-v81-realshape-device-evidence-contract-1.md):
counts per sub (S0 04040402/02020101/02020301; S1 10102008/08080804/
08081804; S2/S3 04040402/02020101/02020301), recon 2/32 or8/128, mid
3/48 or24/384, pro 5/80 or40/640, FNV all16, bias loads4, bias sets0x100,
rs pair0x10000001, bias0/1 addresses10240/10496, operand log3 values,
restore match1, untouched1, guards must end at3/3, sentinel_hits0,
address_gate0x1F, cleanup0. Guard echo is not a contract gate.

New guard-protocol acceptance: disasm must contain the 2 straight-line
syncht sites in `run_mode50_realshape`, 4 new echo memuh reads (main total
6), and the 2 scalar refill loops (#0x20; 0x5A5A5A5A immediates).
`audit-negative-refill.txt` is the required negative: removing the two
refill calls makes the audit FAIL those checks.

The classifier, numeric MAE definition/threshold (ratio≥1.80,
worsened=0), per-sub attribution, terminal labels and budget are unchanged
from realshape-1. The only permitted runner is `scripts/run_realshape_body.sh`;
it self-gates after exact `6 50` preflight (old6 49/48/47 absent; bad copy
exit90) with project `hexatrain-realshape-2`, `--min-mem 1`, no timeout.
