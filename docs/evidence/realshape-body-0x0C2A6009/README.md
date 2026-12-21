# realshape-body-0x0C2A6009 — Mode 50 rev 2 Phase A evidence

Status (2026-12-22): **Phase A/B PASS recorded; the single run was executed
and ended `B3_R2_REALSHAPE_BOUNDARY_DEVIATION_OUT_OF_SET` (S1 B3 cell2942).
No retry; budget consumed.** Binding prereg:
[docs/hmx-v81-realshape-device-prereg-2.md](../../hmx-v81-realshape-device-prereg-2.md);
contract:
[docs/hmx-v81-realshape-device-evidence-contract-2.md](../../hmx-v81-realshape-device-evidence-contract-2.md).

**Mode 50**, q=6, **schema `0x0C2A500C`, stamp `0x0C2A6009`**. Branch
`codex/hmx-realshape-2-20261221` from `fcb578e`.

This is the minimal fix of realshape-1's Phase E root cause: the L2 guard
protocol now does Mode49's registered scalar refill:
vmem fill → syncht → self echo → scalar 32×memw refill ×2 → syncht.
Only S1 sync changes **76→78** and total sync **112→114**. All shapes,
43,008 slots, 14,336 policy slots, all frozen policy files/digests and
classification unchanged. Old realshape-1 evidence is untouched.

## Binaries and files

| item | value |
| --- | --- |
| `skel.bin` | **138,648 B**, sha256 `15cd9bea9806c623c40a1b9e7fa6679cee219c57a740559622787ef73e76a83c` |
| host exe | **504,952 B**, sha256 `05793e81f47a2c4bdb60804d1355023049778c2e97240a2607a376ae14d76b68` |
| stub | 8,128 B, sha256 `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1` |
| boundary-band | 14,336 B, `0c38e90c…d99e` (copy from realshape-1) |
| allowed-sets | 172,032 B, `8016f328…e3dc` (copy from realshape-1) |
| oracle-double | 114,688 B, `ddac24df…2623` (copy from realshape-1) |
| policy-digests.csv | copy from realshape-1, byte identical |

## Evidence / audit set

- `audit.txt`: disasm **17 checks PASS** + loop-aware counter **37 checks
  PASS**. New disasm checks: main syncht=2, memuh=6 (4 new echo reads),
  four #0x20 loops of which two contain `0x5A5A5A5A`, combined static
  templates 4/8/6/6/3/26.
- `audit-negative-refill.txt`: the required new negative — object built
  with the two `hmx_c2_scalar_refill_guard` calls removed. Audit FAIL:
  `four_loop20_blocks_two_bias_two_refill`,
  `two_scalar_refill_loops_32x_memw_5a5a5a5a`.
- `audit-negative-counter-rev1plus.txt`, `audit-negative-counter-loop.txt`,
  `audit-negative-bias.txt`: all old negatives re-run and FAIL.
- `preflight-pass.txt` (L189, exact `6 50`), `preflight-bad{47,48,49}.txt`
  (exit90 before gate).
- `disasm/`: actual V81 disassembly of Mode50 main, three helpers and the
  unchanged Mode49 S0 path.

CPU: independent S0–S3 policy audit **25 PASS**; host selftest **30 PASS**
(incl. 78/114); counter audit **37 PASS** (S1 sync 78, total 114);
`rs_cpu=PASS`. `verify.ps1 -Profile Fast`: PASS.

Frozen policy files copied byte-for-byte from realshape-1 (not
regenerated). CRLF note from realshape-1 remains applicable: CSV header
hashes are CRLF worktree digests; Git LF blob digests are
`0f7192fa…341bff` / `844047b4…16a3`.

## Next

Vibe independent Phase B (lineage, frozen policy, handler minimal diff,
new sync 78/114, protocol disasm + refill negative, hash/preflight).
No device contact until Phase B PASS record. Budget 1 build /1 session /
1 identity /1 body /0 retry; gate project `hexatrain-realshape-2`.

**Phase B pre-validation: PASS** — see [PREVALIDATION.md](PREVALIDATION.md).
The runner comment's "revision 1" text was corrected to "revision 2" in
the same record commit (cosmetic; stamp and SKEL were already correct).

**Run (2026-12-22 02:21 JST): `B3_R2_REALSHAPE_BOUNDARY_DEVIATION_OUT_OF_SET`.**
Contract PASS (`rs_guards vtcm=0x3 l2=0x3`, total_sync=114), S1 B3 cell
2942 out-of-set: pos/recon 0x5B84 vs allowed {0x5B85,0x5B86} (base−1 ULP,
d=2.1007e-05). See [READINGS.md](READINGS.md).

**Phase E: PASS** — [POSTVALIDATION.md](POSTVALIDATION.md) confirms all
hashes/census/numeric checks and identifies cell2942 as a rounding tie
cell. Terminal remains unchanged; post-hoc expansion forbidden.
