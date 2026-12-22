# bias-body-0x0C2A600A — bias-1 (Mode 50, N=8 seeds) Phase A evidence

Status (2026-12-22): **Phase E PASS; bias-1 (stage②) closed. Phase D
terminal
`B3_R2_BIAS_WITHIN_PREREG_BAND`** (contract PASS; G2 out-of-set0;
G3 32/32 pass; worst0.012537158 at seed1,S2). The two prior gate
attempts were dispatch-time blocks (GATE_MEM_LOW exit76); a
gate-serialized diagnostic found the saved endpoint stale and the rerun
with a current live endpoint succeeded. See [READINGS.md](READINGS.md),
[POSTVALIDATION.md](POSTVALIDATION.md)
and [BLOCKED_GATE_MEM_LOW.md](BLOCKED_GATE_MEM_LOW.md).
Binding prereg:
[docs/hmx-v81-bias-1-device-prereg.md](../../hmx-v81-bias-1-device-prereg.md);
contract:
[docs/hmx-v81-bias-1-device-evidence-contract.md](../../hmx-v81-bias-1-device-evidence-contract.md).

**Mode 50 / q=6 / schema `0x0C2A500D` / stamp `0x0C2A600A`**, branch
`codex/hmx-bias-1-20261222` from realshape-2 Phase E head `962f978`.
One invocation: **N=8 seeds × S0/S1/S2/S3, plain→B3**, results
**344,064** ints, metadata **688** words. Seeds are
0xE3C0117E5EEDF00D+i for i=0..7.

## Binaries and policy files

| item | value |
| --- | --- |
| skel.bin | **548,408 B**, sha256 `15ccf8248cf573bc938d037b920a54ba8d702568f38d2f2b2675f60e60e85e40` |
| host exe | **1,607,848 B**, sha256 `689222814d00fd6f50d6fe0af0d56ae38b6f13a8d1083e63497a5e739bc31e03` |
| boundary-band.serialized | 114,688 B, `0f277411…b29932c` |
| allowed-sets.serialized | 458,752 B, `28d21a2b…4792184` |
| oracle-double.serialized | 917,504 B, `9cf77a9f…5ddbc5` |
| hmx_bias_cases.h | `f59ddae7…5a0a75` |
| hmx_bias_expected.h | `b2164f7c…d9d9bf12` (includes per-seed FNV table) |

The boundary-band is report-only (same `d≤0.25 ULP` as realshape);
total boundary cells 57222 (S0 8137, S1 32859, S2 8099, S3 8127).
**G2 allowed set is both-sided for every B3 cell: recon raw bits
`{r0−1,r0,r0+1}`.** All baseline recon values are nonzero normal.
`allowed-sets.serialized` is 2×u16 little-endian `(low,high)` per policy
slot. Plain is reference-only.

## Counts and guard protocol

Per-seed per-sub sync: **S0=11, S1=78, S2/S3=11**; initial VTCM/L2
global guard protocol sync=2; **total_sync=890**. Bias loads=2.
Counts otherwise equal realshape-2 (total S0 04040402, S1 10102008,
S2/S3 04040402; recon2/32,8/128,2/32,2/32; mid3/48,24/384,3/48,3/48;
pro5/80,40/640,5/80,5/80); per-seed FNV in expected array.

Guard protocol: global VTCM+L2 fill→syncht→echo→refill×4→syncht; then
per seed L2 fill→syncht→self echo→refill×2→syncht. S0 now uses the
generic helper path (not old Mode49), hence its sync 14→11.

## CPU validations

- `hmx_bias_cpu_test.py`: 9 checks PASS (allowed low/high = baseline±1
  for all 114688; 32 B3 baseline means all <0.05, max0.012537158 at
  seed1/S2; digest equal; realshape-1 S1 seed0 equal).
- `probe_bias_host_selftest.c`: 21 checks PASS (contract, G2, G3 labels).
- `audit_hmx_bias_counters.py`: 36 checks PASS (loop-aware, per seed×sub,
  sync 11/78/11/11, total890, init2).
- `audit_hmx_bias_disasm.py`: 8 checks PASS on real V81 object
  (main syncht4, memuh10, 0x5a5a5a5a3, four fill_sub_meta/plain/b3 call
  sites, one hvx lock/unlock).
- Old realshape counter negatives (rev1-style extra++, loop off-by-one)
  re-run and FAIL; previous bias setbit negative remains recorded.
- preflight PASS at L189 exact `6 50`; bad copies 49/48/47 exit90
  before gate.

An optional seed-loop-one and stale-operand negative was recommended
but is **not built** in this Phase A; Phase B can request it or rely on
the source loop/counter audit. `verify.ps1 -Profile Fast`: PASS.

The first two attempts produced only exit76 logs (archived as
`session-attempt1-exit76.txt` and `session-attempt2-exit76.txt`). The
third, endpoint-corrected run produced the complete measurement; see
[READINGS.md](READINGS.md).

**Phase B pre-validation: PASS** — see [PREVALIDATION.md](PREVALIDATION.md).
The prereg §6 wording was corrected in the same record commit to state
that optional new seed-loop/stale-operand negatives were not implemented
and were accepted as non-blocking (fail-closed checks cover the cases).
