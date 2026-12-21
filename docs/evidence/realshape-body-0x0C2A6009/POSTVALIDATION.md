# Realshape stage 1 rev 2 — Phase E independent post-validation record

Date: 2026-12-22. Validated branch `codex/hmx-realshape-2-20261221`,
commit `25c443d`. **Result: Phase E PASS — all checks agree. Terminal
confirmed: `B3_R2_REALSHAPE_BOUNDARY_DEVIATION_OUT_OF_SET`. No device
contact.**

## Verified

- Evidence sha256 and GitHub blob-SHA three-point checks; 25 text +3 binary
  files equal (skel.bin / allowed-sets.serialized closed via base64).
- `rs_sha` 24/24; slots↔CSV 14,336/14,336 policy cells; all in_set flags.
- Census counts re-enumerated: S0 946 boundary/alt1, S1 4075/out1,
  S2 912, S3 1033, nonboundary_bad0, both0.
- Numeric fully reproduced: MAE 12 digits, ratio, improved/equal/worsened.
  baseline(r0) ratios equal CPU baselines (e.g.1.845322281); raw differs
  from baseline exactly at the two deviation slots. Numeric is good
  (worsened0) but the boundary gate terminates first.
- S0 6,144 slots are byte-identical to rev2 fulltile body. Worklog §109 and
  research-priorities match.

## New finding — out-of-set cell is a tie cell

S1 B3 cell2942 (s45,o62) is a **rounding tie cell**: oracle is 0.4997 ULP
from base `0x5B85` and 0.5003 ULP from observed `0x5B84`, i.e. the true
value is about 2.8e-4 ULP from the fp16 rounding midpoint. The N1-informed
one-sided +1 allowed set did not consider the −1 side; an accumulation
order micro-difference is enough to flip it. This is not hardware
runaway — a boundary tie case. **Post-hoc expansion is forbidden, so the
terminal stays `B3_R2_REALSHAPE_BOUNDARY_DEVIATION_OUT_OF_SET`.**
S0/S2/S3 are SUPPORTED and numeric is good, but the boundary gate
determines the terminal.

Next is owner selection: (1) accept the terminal and proceed to stage②
(systematic bias), (2) new rev3 registration with a ±1 allowed set (new
registration, not post-hoc rescue), or another choice. No option is
started by this record. `PROVEN` remains unused.
