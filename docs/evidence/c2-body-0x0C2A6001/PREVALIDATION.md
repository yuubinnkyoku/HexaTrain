# C2 rev 3 — Phase B independent pre-validation record

Date: 2026-12-19. Validated commit: `3b44662` (registration + implementation),
follow-up `24063ab` (worklog one-line count correction only).
Branch: `codex/hmx-c2-rev3-20261219` (origin head verified).

**Result: PRE-VALIDATION PASS — 34 checks, 0 fail.** The second reader
reconstructed the values independently from the C source and the frozen
operands; no device was used for this validation.

## Verified

- all §4 digests rebuilt independently:
  - exact-double P = `f0d5969d7e978e828f75f088aba27b17e8a1de77577ec2ff547dc91badb8ee7e`;
  - f32 P (history) = `82107d6e53e2e6d7d07bf007357d722fdfcb4a17c00a3582c3b514e90f76ffb8`;
  - X final = `3fcddb24e66920f21ff2818aea0f3003f344ac006b546047e3151e6bce1a3309`
    (identical on both chains);
  - optional recon = `0e58d8f88c8ac00d005a3a93e743fedc90bdc3cb0e163d0a23b18c118e9336bb`
    (f32 chain; the `raw_recon` capture is decoded cell order, not store order);
- negative controls: exact P in raw store-crouton order =
  `f16b548e569918b404ba7b00e51d6a9cea917a9725380a5ba0baaec0939fa386`,
  X raw order = `0e908149530e54db0fefe11de5e9bffc60dee98c70b0d66c76e7154b43d66065`;
- cell 260 (s=8, o=4): f32 `0x27D4` → exact `0x27D5` (+1 ULP), expected X
  `0x0000`, classification unchanged;
- payload census 1,023 / 475 / 546 / 2, three anchor cells, and the two-chain
  equality of the census;
- packed FNVs: act `0xC6231266`, wgt `0x8B88609F`, wgt tail 128 B
  `0xA141C3C9`;
- map/address arithmetic: untouched 5,376 B = 1,920 + 128 + 3,328 = 42 × 128,
  alignment/extents, L2 arena, metadata word arithmetic, address gate `0x1F`;
- §9 classifier order matches `c2_classify`; the host comparator uses exact
  P/X and does not use recon as a device gate;
- `skel.bin` sha256 measured as `a2458f601f3a7eebf5bc85269444f7e24826dab3e6a62505844623e6446e555f`
  (34,872 B); disassembly audit evidence (68 checks PASS, 42 zero-fill vectors)
  and the Mode 47 contract header checked;
- budget: 1 build / 1 session / 1 attempt / 0 retry — within the standing
  owner-approval ceiling (worklog §72).

## Non-blocking note

The `Optional diagnostic recon` row of §4 is the f32-chain digest
`0e58d8f8…`. If the exact-double chain were used for an optional recon, the
same one-cell difference would make it `52ca149a8bae05879acc639edff5bac208e433bf846e219cd064057ab7a93f23`
(cell 260 `0x27D5`). Recon is not used by the §8 contract gate, the §9
classification, or the budget, so this does not affect the C2 verdict. Any
future exploit of optional recon must use the exact-chain value.

With the §15 condition (second-reader PASS recorded in the repo) satisfied,
the single registered run is unlocked under the standing approval.
