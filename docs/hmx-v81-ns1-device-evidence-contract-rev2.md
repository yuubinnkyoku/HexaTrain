# NS-1 device evidence contract — Mode 51, rev 2

> **Final state (2026-12-26): Phase E PASS — ns-1 rev2 closed.**
> See `docs/evidence/ns1-body-0x0C2A6010/POSTVALIDATION.md`.

Companion to [hmx-v81-ns1-device-prereg-rev2.md](hmx-v81-ns1-device-prereg-rev2.md).
Phase A rev 2, 2026-12-26 JST. No device output yet. Supersedes the
rev1 contract of 2026-12-24 after the F1 operand fix.

Mode **51**, q6, schema **`0x0C2A5013`**, stamp **`0x0C2A6010`**,
trials1. Result ints **15,360**; metadata **128 words**.

| result range | content |
| --- | --- |
| 0–5119 | Arm P X_k, k=1..5, each 1024 uint16 f16 bits |
| 5120–10239 | Arm B hi X_k, k=1..5, each 1024 bits |
| 10240–15359 | Arm B lo X_k, k=1..5, each 1024 bits |

The start fixture is frozen in `hmx_ns1_cases.h`; oracles and CPU
predictions in `hmx_ns1_expected.h`. Readout values are actual f16
(post 1/64 rescale for the convert's scale64); Arm B value is hi+lo.
No host reordering. `hmx_ns1_results_ok` requires all 15,360 ints in
0..65535.

Metadata: 0..8 generic; 9/12 build id;10 selector;11 schema;
13 sentinel hits;14 failure;15 first bad;16 address gate;17 cleanup;
18/19 VTCM/L2 guards;20 untouched;21/22 echo;23–26 operand log
(0x46543001/2/3,len3);27 bias_loads2;28 rs_pair0x10010001;
29 bias_sets0x100;30/31 bias0/1 addresses;32–35 restore FNV/match;
36 total_sync=402;37 init_sync=2;38 iters5;39 completed_iters5;
40 gate_points5; count base64 with fields:
mma140,cvt120,store120,sync400,mx40,recon60/960,pro150/2400,
mid90/1440,mma_plain50,mma_b3 90. The contract verifies all of these
against the registered constants.

Arm P CPU model uses exact double matmul with f16 rounding at every
intermediate; Arm B uses the three-term matmul and hi/lo pair at
every intermediate. The oracle uses exact double NS5 from the
delivered start bits. Final band (Phase B confirmed):
`pred_p[k]/3 <= relP <= 3pred_p[k]` (all k) and relP5<0.026;
for B either all k in `pred_b/3..3pred_b` (subnormal-preserving) or
all k in `pred_b_ftz/3..3pred_b_ftz` (FTZ candidate).
Phase B independently reproduced and confirmed these final thresholds.
Rev2 fixed the three constant-diagonal b3_add wlo operands from
`hmx_ns1_ident` to the zero array; the read_pair −h·I subtraction and
arm P are unchanged. The counter totals are unchanged.

Labels: contract fail `B3_R2_NS_CONTRACT_FAILED`, out-of-band
`B3_R2_NS_PRECISION_OUT_OF_BAND`, success
`B3_R2_NS_PRECISION_WITHIN_PREREG_BAND`; pre-run
`B3_R2_NS_PRECISION_UNPROVEN`. No PROVEN.

Runner `scripts/run_ns1_body.sh`; project `hexatrain-ns1-rev2`,
`--min-mem 1`, no timeout; budget 1build/1gate/1session/1identity/
1body/0retry for rev2. Rev1 was not executed and consumed no session.
