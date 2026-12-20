# Realshape stage 1 — Phase B independent pre-validation record

Date: 2026-12-20. Validated branch `codex/hmx-realshape-1-20261220`,
commit `0d0adc9` (parent `2918362`, 48 files +38441/−5). Mode 50, schema
`0x0C2A500B`, stamp `0x0C2A6008`. **Result: Phase B PASS — all items
agree, no blocker. No device was touched for this validation.**

## Verified

- Lineage/head/parent/match report; skel 138,648 B `05717ea3…`, host
  `5a121b3f…`, stub `04539410…`, boundary `0c38e90c…`, allowed
  `8016f328…`, oracle `ddac24df…` — all hashes recomputed from GitHub blobs.
- Full independent reconstruction (Vibe own fp16/PRNG implementation,
  **55 checks, 0 fail**):
  - input_truth from xorshift64 seed + anchor spec → `49b0c69c…`; six
    frozen arrays and S0 oracle `5f61ff94…` match.
  - S1 fixture from PRNG → cases.h four arrays byte equal; S2/S3
    transposes from frozen truth → eight arrays equal.
  - S1–S3 oracle recomputed from double truth → oracle-double.serialized
    byte equal.
  - All 14,336 policy slots reconstructed → both serialized files byte
    equal; boundary counts 423/523, 2094/1981, 454/458, 534/499; four CPU
    baseline ratios equal within 1e-12.
  - 12 FNV values (S1–S3 ×4) equal (plus S3_ahi==S2_whi consistency).
- Handler schedule independently enumerated from source and disassembly:
  plain `sync=2k+1`, B3 `sync=6k+2`, mid=3k, pro=5k; S1 4 tiles×k2 →
  mid 24/384, pro 40/640, sync76, total112; packed counts match prereg,
  contract, and audit.txt. Static templates 4/8/6/6/3/24, bias loads4,
  and `|1u` setbit confirmed.
- Negative controls: rev1-style `++` (mid 32/4/4 FAIL), loop off-by-one
  FAIL, bias setbit removal FAIL; preflight exact one `6 50`, bad copies
  of 49/48/47 all exit90 before gate. Auditor loop model equals Vibe's.
- Docs (prereg, contract, README, worklog §103, research-priorities)
  match; pre-run label `B3_R2_REALSHAPE_SYNC_UNPROVEN`; historical labels
  unchanged; `PROVEN` not used.

## CRLF digest note (non-blocking, recorded in this commit)

`policy-digests.csv` hashes for `hmx_rs_cases.h` / `hmx_rs_expected.h`
were computed on the Windows **CRLF** worktree bytes:
`53171c1e…dac6cb` / `5abba352…68eef9`.
The **GitHub/LF blob** digests are:

| artifact | LF blob sha256 |
| --- | --- |
| hmx_rs_cases.h | `0f7192fa9463bbfe3b2daa8a6198c3e31f8c0b1cd5d42d5eb445086258341bff` |
| hmx_rs_expected.h | `844047b4ad7e30f4b0ee555a1d338a7b9cbde7a6b754c2accd07903382dc16a3` |

The blob and worktree content differ only in line endings (confirmed by
git blob SHA); the contract gate does not use these two file digests.
Keep both conventions explicitly: CSV/registered generator digest is CRLF
worktree bytes; Git blob/Phase E text comparison is LF-normalized.

Phase B PASS record: worklog §104. The single session is now permitted
under §0 (project `hexatrain-realshape-1`, `--min-mem 1`, no timeout):
`bash scripts/run_realshape_body.sh`, 1 build /1 session /1 identity /
1 body /0 retry.
