# ACCUM-F1 — Phase B independent pre-validation record

Date: 2026-12-22. Validated via GitHub branch only (PC unreachable):
`codex/hmx-accum-f1-20261222`, commit `e7ecc8c`. Mode50 q6, schema
`0x0C2A500F`, stamp `0x0C2A600C`. **Result: Phase B PASS — no blocker.
No device contact.**

## Verified

- Lineage `e7ecc8c` → proposal `05bd37b` → `5183725` → `d49521e` →
  `fdcce94`; 34-file single commit. All Phase A data/docs aligned.
- **Sole handler change verified:** `hmx_mode50_accum.h` has
  `#undef HMX_RS_RS_CVT2` + `#define HMX_RS_RS_CVT2 HMX_ACCUM_RS_CVT2`
  before the shared helper include; `hmx_accum_contract.h` includes
  rs contract first; `probe_dsp.c` removes its earlier direct
  `#include "hmx_mode50_rs.h"` (`+2/-1`). This is essential so the
  helper actually compiles with 0x1001.
- Historical headers (`hmx_b3_r2.h`, `hmx_mode50_rs.h`, cases, expected)
  are blob-identical/unchanged. Policy 5 files are blob-identical to
  accum-1; digest values match frozen accum-1.
- **RS_PAIR** =0x10010001, metadata word28 spec, selftest assertion and
  counter audit all reflect it.
- Actual accum-f1 disasm: `r6=#0x1 → cvt.hf=acc(r6) → r7=#0x1001 →
  cvt.hf=acc(r7)`. The only `#0x1000` text is a `memw` negative offset,
  not a convert immediate; the audit's absence check is consistent.
- CPU baseline identical (max0.020212888093, pooled5, delta
  −0.000141246317); counts plain48/B3 130/total1426/init2/mx1/cvt32
  unchanged; counter23 and disasm11 PASS; preflight arguments/runner
  gate project hexatrain-accum-f1, --min-mem1, no timeout,
  NPU_ADB_SERIAL, budget1/1/1/1/1/0.
- Root-cause criterion (near_cum dominance for all seed×prefix n≥2
  ≥90%, terminal decided separately) and prereg §0/contract/worklog
  §121/priorities all verified.

## Two minor wording fixes in this record commit (non-blocking)

1. Prereg said "build/host/stub hashes are new". Only skel and host are
   new; **stub is byte-identical** to accum-1 (`04539410…`) because the
   RPC interface is unchanged. Corrected.
2. Runner line2 said "accum-1"; corrected to "accum-f1 Phase F
   retained-convert trial". Cosmetic only.

Phase B PASS record: worklog §122. The single session is permitted:
`bash scripts/run_accum_f1_body.sh`, project `hexatrain-accum-f1`,
`--min-mem 1`, no timeout, 1 build/1 gate/1 session/1 identity/1 body/
0 retry. Use a currently live `NPU_ADB_SERIAL`.
