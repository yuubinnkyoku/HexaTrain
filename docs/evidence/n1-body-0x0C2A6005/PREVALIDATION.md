# N1 rev 3 — Phase B independent pre-validation record

Date: 2026-12-20. Validated branch `codex/hmx-n1-rev3-20261220`, commit
`cb05487` (parent `b5a890f`). **Result: PASS — prereg §17.3 all six gate
items.** No device was touched for this validation.

## Verified

- GitHub `cb05487` is the pushed branch head; lineage
  `cb05487→b5a890f→2b1bfb7→a47ac86→ac6d10d→77898e1`. The 25 changed files
  contain no rev1/rev2/C2 evidence modifications.
- **The `|1u` fix is fully confirmed.** `hmx_mode48_n1.h:129` is the C2
  rev4 form and the only functional source change. The address-normalized
  rev2→rev3 disassembly diff has exactly the `setbit(r20,#0x0)` insertion,
  the second bias load register change (r20→r2), and assembler padding
  changes (one `loop0` nop and tail nop count 2→0). The store/readback
  path, condition template and counts are byte/semantically unchanged; the
  loop head shift `0x3188→0x3190` is fully explained by setbit+nop.
- Scientific data unchanged: `hmx_n1_cases.h` `946026db…fdb2f444`,
  `hmx_n1_expected.h` `170cd6f0…91da5c01`, `expected-digests.csv`
  `4510976d…d446e6`; identical to rev2/rev1.
- Enhanced audit controls: rev3 object **37 checks fail=0**; rev2 object
  **fail=6** including **`FAIL bias1_set_index_setbit_0`**.
- Preflight: `preflight-pass.txt` (L183 `6 48`, old argument absent, gate
  skip) and `preflight-bad.txt` (old-argument copy → FAIL, no gate). No
  literal old-argument string in the runner.
- Build hashes match: skel `915b2cb0…63c3b` (67,800 B), host
  `24e7909d…f337d` (184,304 B), stub `04539410…25706b1`. Object stamp
  `0xc2a6005` double echo and schema `0xc2a5008` confirmed.
- Prereg §17, evidence contract §9 (metadata w9/w24 = `0x0C2A6005`, w23 =
  `0x0C2A5008`, others unchanged), budget 1 build/session/attempt/retry0
  agree.

GitHub API rate-limited partway through; commit structure (head, message,
changed-file list, key patch) was checked on GitHub and the evidence/files
on the local clean, pushed worktree at the same head. The two patch views
agree. The §17.3 gate is met by worklog §92.
