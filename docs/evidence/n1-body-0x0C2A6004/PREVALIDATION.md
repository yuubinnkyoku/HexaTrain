# N1 rev 2 — Phase B independent pre-validation record

Date: 2026-12-19. Validated branch `codex/hmx-n1-rev2-20261219`, commit
`77898e1` (parent rev1 head `608511a`). **Result: PASS — prereg §16.3 all
items.** No device was touched for this validation.

## Verified

- GitHub `77898e1` is the pushed branch head. Its parent is `608511a`; the
  rev1 evidence directory (`n1-body-0x0C2A6003`) and C2 files are unchanged.
  C2 rev4 head remains `59c0d3b`.
- The 24 changed files are the rev2 docs/evidence, schema/stamp constants,
  runner, and related comments only. `hmx_n1_cases.h` and
  `hmx_n1_expected.h` were not in either the `608511a` or `77898e1` change
  list, hence are byte-identical by git history; local measured sha256
  `946026db…fdb2f444` / `170cd6f0…91da5c01` agree with worklog §86.
  `expected-digests.csv` is likewise unchanged. All science (B1–B7,
  M0–M3, 56 digests, combined digests, boundary mask, FNV constants,
  classification order) is the rev1-validated content. The B6 wording
  correction (accumulator selection; 26/32 final output-bit differences)
  was confirmed in the generator comment; no behavior change.
- Pre-gate argument self-check confirmed as implemented: exactly one match
  to the `6 48` execution line (L183), old C2 mode argument absent
  (constructed via `printf`, avoiding self-match), FAIL exits 90 with no
  gate acquisition, PASS self-execs `gate.sh` with
  `N1_BODY_INSIDE_GATE=1`. Both `preflight-pass.txt` and
  `preflight-bad.txt` were validated; the negative copy is caught.
- Build-artifact hashes match all three places (runner `EXPECT_*`,
  evidence `.sha256`, worklog §86): skel `6f4fee9d…c66d3` 67,800 B,
  host `8e10ac16…aba05` 184,304 B, stub unchanged `04539410…25706b1`.
- Prereg §16, evidence contract §8, worklog §86 and `audit.txt`
  (`35 checks, fail 0`) agree. The Phase B turn did not acquire the gate.

The §15/§16 boundary condition is met by worklog §87. One N1 rev2 session
is now permitted via `bash scripts/run_n1_body.sh` (directly — the script
itself performs the preflight and gate acquisition; do not wrap another
gate around it).
