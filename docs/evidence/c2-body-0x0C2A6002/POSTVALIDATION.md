# C2 rev 4 — Phase E independent post-validation record

Date: 2026-12-19. **Result: PASS — 22 checks, 0 fail.** No device contact in
this validation. Branch `codex/hmx-c2-rev4-20261219`; validated records
`07981a3` (Phase B PASS, recorded before the run) and `aa03328` (run record).

## Verification chain (machine comparison only; no hand transcription)

- Normalized decimal text of the user-PC `body-slots.csv` has SHA-256
  `ac1a7120…`. The independently reconstructed server-side model (frozen
  fixture → exact P with cell 260 replaced by the registered in-set value
  `0x27D6` + expected X) has the **same normalized-text SHA-256**. All 2,048
  slots are therefore "exact expectation except allowed cell 260" + expected
  X. The `c2_slots` line in stdout has the same hash, so stdout and CSV
  agree.
- Observed P digest `8bf9e961…e513c` was recomputed from the model; it differs
  from exact `f0d5969d…` only at cell 260 (p=0 is registered as non-gate). X
  is 1,024/1,024 equal.
- All 32 metadata words match the §5.2 expectation: w29/w31 echo =
  `0x5A5A5A5A` (R4-1 "vmem fill landed" branch), final guards `0x3/0x3`
  after the scalar refill, schema `0x0C2A5005`, stamp `0x0C2A6002` twice,
  FNV act/wgt/wtail, address gate `0x1F`, counts/Rs/store addresses.
- Classification reproduced independently: match=1024, unknown=0,
  C2/C1 signature 0, x_mismatch=0 → §9 per-cell procedure →
  `C2_MINIMAL_SEQUENCE_SUPPORTED`.
- Session/budget/Tier 2: one gate (17:58:45–17:59:10 JST, wrapper exit 0),
  one session, one identity (serialno 324753221196, build_id MATCH), one
  body run, retry 0, STOP_STATUS=0. Three deployed file digests match the
  registered hashes. Four file hashes quoted in READINGS.md match actual
  files.
- Repository record: `07981a3` was pushed before the run (Phase B PASS,
  17:57 JST) so the §15 condition was met; `aa03328` is the branch head at
  validation. GitHub blob SHA-1 of `body-slots.csv` (`6062d468…`) and
  `body-meta.csv` (`650e77dd…`) match the local files, so the repo evidence
  is byte-identical to the raw observation. Worklog §80/§81 and
  research-priorities.md reflect the run accurately.

## Meaning and limit

The C2 ordering question was asked on the device and the HMX Store #2
overtaking-HVX-read signature was not observed. The registered sequence is
supported for **one build, one interleaving, one distance, one run**; this is
not `PROVEN`, not a full-tile claim, and not a performance claim.

Cell 260 was observed as `0x27D6` in both the rev3 and rev4 runs (two builds,
two runs; exact-double `0x27D5` +1 ULP), confirming the value of the
registered allowed-set treatment. The mechanism of the rev3 guard failure was
not retrospectively identified (the rev4 echo says its vmem fill landed);
READINGS's wording is the registered limit.

**Final labels**: `B3_R2_SYNC_UNPROVEN` unchanged; **C2
`C2_MINIMAL_SEQUENCE_SUPPORTED`**; D8 `D8_NO_VIOLATION_OBSERVED` unchanged.
The C2 critical interval has executed 2 times total (rev3 one, rev4 one).
The rev4 budget is fully consumed; no retry.
