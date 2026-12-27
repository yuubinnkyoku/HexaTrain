# ts-1 Phase E independent post-validation — terminal CONTRACT_FAILED

Date: 2026-12-28 JST. Vibe independently reviewed the pushed Phase D
evidence. **Official terminal remains
`B3_R2_TRAINSTEP_CONTRACT_FAILED`; no retry; ts-1 is closed
(A → B → D → E).** The contract-fail result is not converted to PASS.

Vibe's Knowledge §123 records the validation. It used the committed
GitHub evidence only; no device contact. The result is a Phase E
verification completion, not a numeric PASS verdict: by prereg §4,
sentinel hits mean contract fail, no numeric interpretation and retry0.
DSH correctly applied that gate.

## Independently verified

1. **Raw evidence integrity**: the 73,728 `body-slots.csv` values have
   the SHA-256 in `body-digests.csv`; all 1024 metadata words (schema,
   build id, both count blocks and per-step arrays, restore FNV,
   guards, unused tail) match the frozen expectations.
2. **Sentinel collision confirmed**: exactly two slots equal `0xA5A5`,
   slot **18408** (P t18 row31 col8) and **22351** (P t22 row26
   col15). Vibe's independent RN16 model reproduces `pred_p` to
   4.7e-14 and the same two model cells are `0xa5a0` / `0xa5ac`.
   `0xA5A5` is a valid f16 value `-0.0220489501953125`, consistent
   with the W-entry distribution; 2 of 73,728 is in the statistical
   expectation. DSH's accidental-collision diagnosis is supported.
3. **Lineage/budget**: Phase B record `8b70e94` → one session → Phase
   D record `1dadca7`. The two `GATE_MEM_LOW` aborts happened before
   session (no session, identity or body) due to a stale
   `NPU_ADB_SERIAL`; Vibe reviewed them as pre-session gate aborts,
   not body retries, and accepted 1build/1gate/1session/1identity/
   1body/0retry compliance.
4. **Non-gating diagnostic** (not an official verdict): all 24-step
   relL2 values independently reprocessed and agree with DSH to 8
   digits. P is in band all steps (actual/pred 0.9739–1.1834, final
   `0.00180640 < 0.05`), B normal is in band all steps (t24
   `9.707952e-6`, ratio 0.9196–1.1113), B FTZ is outside band, so the
   diagnostic observed branch is normal/1. The convergence oracle is
   consistent after using the correct sign `W* = -NCA · A2^-1`:
   `||W*||=1.000029`, `||e0||=1.000003`, oracle e24/e0 = **0.2933**
   (frozen), model_P 0.2933, model_B 0.2932.
   Numerically this answers the 24-step learning-loop question
   favourably, but it cannot be called proof of the registered
   terminal because the frozen contract says CONTRACT_FAILED.

## Design lesson (binding for future registrations)

A single result sentinel can collide with a legitimate f16 output.
Here `0xA5A5` was near the center of the W-entry distribution, so
the generic "any result equals the sentinel" check gave an accidental
false positive. Future registrations must structurally eliminate this:
use a write-coverage counter, use multiple sentinel patterns, or drop
result-init sentinel checking (and establish write coverage another
way). This does not relax the frozen ts-1 contract or justify a rerun.

**Final state of ts-1: closed; terminal
`B3_R2_TRAINSTEP_CONTRACT_FAILED`; no further device contact; next
experiment selection awaits owner direction.**
