# accum-cvt1-body-0x0C2A600E — same-ACC multi-scale conversion probe (Phase A)

Status (2026-12-24 JST): **Phase E PASS; accum-cvt1 closed. Phase D —
terminal
`B3_R2_ACC_CELL_OUT_OF_SET` (same six). scale64 arm equals accum-f1
786,432 ints exactly; scale32 shows the same six with the same ULP
deltas. Scale-invariant result (does not distinguish ACC value error
from scale-proportional conversion error). G3 all pass. No retry.**
See [READINGS.md](READINGS.md) and [POSTVALIDATION.md](POSTVALIDATION.md).

**Phase E addendum (offline, 2026-12-24):** [OFFLINE_ANALYSIS.md](OFFLINE_ANALYSIS.md)
resolves the six outliers as the near-zero visibility of the registered
B3 three-term approximation gap (Model D); no further device probe is
needed. Terminal label unchanged.
Binding prereg:
[docs/hmx-v81-accum-cvt1-device-prereg.md](../../hmx-v81-accum-cvt1-device-prereg.md);
contract:
[docs/hmx-v81-accum-cvt1-device-evidence-contract.md](../../hmx-v81-accum-cvt1-device-evidence-contract.md).

Branch `codex/hmx-accum-cvt1-20261223` from proposal `21cc4c7`;
Mode50 q6, **schema `0x0C2A5011` / stamp `0x0C2A600E`**. Same 8 seeds ×
K16, same 5 policy files (byte-identical), same first-match primary
gates. This trial keeps accum-f1's readout schedule and reads the
same retained ACC at scale64 (sets0/1,0x0001 then0x1001) and scale32
(sets2/3,0x2001 then0x3001); all four conversions retain (Rs[0]=1).

Result array is **1,572,864 ints**: [0..786431] scale64, identical
layout to accum-f1; [786432..1572863] scale32. Bias sets2/3 are staged
once in the POS/NEG buffers before results overwrite them; bias_loads4.
Metadata: bias_sets0x03020100, rs_pair0x10010001, new
rs_pair32=0x30012001 at word41, bias2/3 addresses4096/6144 at42/43.

Counts: cvt64, store64, sync200(plain)/882(B3), recon32/512,
mx16, mma136/408; total_sync **8658**, init2, result ints1,572,864.
Scale32 baseline=`(baseline64−0x0400)&0xffff` (all normal) and allowed
=baseline32±1; boundary mask unchanged (d32==d64).

## Validation (Phase A)

- CPU14 PASS (adds scale32 normal/oracle baseline checks)
- host selftest28 PASS (adds baseline32 gate check)
- counter audit34 PASS, disasm audit16 PASS
- preflight PASS; bad47/48/49 exit90
- `verify.ps1 -Profile Fast` PASS

**Free reproduction check:** scale64 first half must exactly equal
accum-f1's 786,432 ints (already Phase E verified).
**Discriminator:** scale32 same six with same ULP deltas → scale-invariant
(supports intrinsic ACC error, but cannot exclude scale-proportional
conversion error); vanished/different → scale-dependent conversion.
Primary terminal is still decided on the scale64 arm only.
No run output exists yet.

**Phase B pre-validation: PASS** — see [PREVALIDATION.md](PREVALIDATION.md)
(run allowed; no blocker). The host size drop vs freq1 is expected:
the new host math no longer references the two 262,144-entry
allowed_low/high arrays (1,048,576 B), so the compiler omits them.

**Phase D BLOCKED before session (2026-12-24):** two gate acquisitions
ended with `GATE_MEM_LOW`/MEM_UNREACHABLE after 60s because the device
disappeared from ADB; no identity/body/session ran. See
[GATE_BLOCKED.md](GATE_BLOCKED.md). `gate-abort-session.log` is not a
completed run.

**Resumed 2026-12-24 15:22 JST:** after USB reconnect and clearing the
orphan llada token permitted by Vibe, the single session ran. Phase D
READINGS and hashes above supersede the blocked state. Retry0.
