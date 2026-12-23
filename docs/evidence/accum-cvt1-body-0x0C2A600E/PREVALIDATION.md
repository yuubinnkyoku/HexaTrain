# ACCUM-CVT1 — Phase B independent pre-validation record

Date: 2026-12-24 JST. Validated branch `codex/hmx-accum-cvt1-20261223`,
commit `42edd32` (base `21cc4c7`). Mode50 q6, schema `0x0C2A5011`,
stamp `0x0C2A600E`. **Result: Phase B PASS — run allowed. No device
contact.**

## Verified

- Lineage base is `21cc4c7` as required. Changed set is docs4 +
  evidence24 + host_tests5 + scripts3 only; no app/metadata/support
  changes. GitHub files preview omitted some files; directory blob
  SHA comparison and worktree mtime scan confirmed completeness.
- Code change is readout-only: `_sel` helper (0x2001/0x3001), dual
  wrapper, two call-site replacements. mxclracc remains only at the
  two chain starts (no clear in the helpers); all four converts use
  Rs[0]=1 retain. Counts independently re-enumerated:
  plain sync=136+64=200; B3=816+64+2=882; seed_total1082;
  **total=8×1082+2=8658**, cvt=store=64, recon32/512. This is a fresh
  re-count, not a simple scaling of f1.
- Metadata 896 unchanged: word41=0x30012001, 42/43=4096/6144,
  bias_loads4, bias_sets0x03020100, word28 unchanged.
- **Allowed-band equivalence checked:** the new in-code
  `(baseline−shift)±1` is identically the generator's
  `low/high=(r0∓1)&0xFFFF` construction, so the scale64 arm is
  bit-equivalent to f1; scale32 uses shift0x0400 correctly.
- All five policy files are byte-identical to freq1
  (allowed `d1dc5b0b…`, boundary `83e04a0d…`, oracle `43bf3169…`);
  no new policy file.
- disasm evidence: dual 0x1→0x1001, sel 0x2001→0x3001, retain,
  bias=mxmem2 ×4, dual call×2. PRM 2-bit set index matches worklog §90.
- Runner diff from freq1 is mechanical only: project
  `hexatrain-accum-cvt1`, `--min-mem 1`, no timeout, preflight `6 50`,
  bad47/48/49 exit90.
- Binary: skel `02f03a22…` 1,137,848 B matches build/evidence;
  host `86ff5c6b…` 3,119,104 B matches build; stub `04539410…`
  unchanged.
- prereg design notes (a)–(e) all reflected: separation limit,
  d32==d64, PRM 2-bit, free reproduction check, H_acc prediction.
- CPU gate: scale64 values identical to freq1; scale32 lines and
  check count 12→14 / 26→28 only. worklog §129 accurate; §126–128
  order repair verified (131 sections number-sorted).

## Non-blocking observation (host size)

The host executable is smaller than freq1 (4,166,368→3,119,104 B,
delta 1,047,264 B). This is explained by the new host observation:
it no longer references the two 262,144-entry uint16 static arrays
`hmx_accum_allowed_low/high` (2×262,144×2 =1,048,576 B), which the
compiler can omit. The executable hash matches all four recorded
places and build_id MATCH is checked in-session. No build-profile gap.

The dual helper inlines the prior helper and tail-jumps to `_sel`;
the audit checks the two main call sites and the selector sequences
in the separate helpers, which is appropriate.

Phase B PASS record: worklog §130. Run after record:
`bash scripts/run_accum_cvt1_body.sh`, project
`hexatrain-accum-cvt1`, `--min-mem 1`, no timeout, budget
1 build /1 gate /1 session /1 identity /1 body /0 retry.
