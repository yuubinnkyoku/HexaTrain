# fulltile-body-0x0C2A6007 — full-tile rev2 build / pre-run evidence

Status (2026-12-20): **Phase A registration, Phase B PASS, and the single
run record. Terminal `B3_R2_FULL_TILE_SUPPORTED`; no retry.**
Binding prereg:
[docs/hmx-v81-fulltile-device-prereg-rev2.md](../../hmx-v81-fulltile-device-prereg-rev2.md);
contract:
[docs/hmx-v81-fulltile-device-evidence-contract-rev2.md](../../hmx-v81-fulltile-device-evidence-contract-rev2.md).
**Mode 49**, schema **`0x0C2A500A`**, stamp **`0x0C2A6007`**.

**Run (2026-12-20): `B3_R2_FULL_TILE_SUPPORTED`** — contract PASS, all
6,144 result slots in registered allowed sets; one in-set P cell260
boundary alt (+1 ULP, d=0.1875), zero out-of-set, ratio 1.845322610,
worsened 0. See [READINGS.md](READINGS.md).

Rev2 reuses rev1's frozen scientific arrays and boundary policy
byte-for-byte and fixes only the one-line `midkernel_tiles` counter bug.
Rev1 evidence (`fulltile-body-0x0C2A6006/`) is unchanged. The old rev1
terminal is `B3_R2_OPERAND_SUPPLY_BLOCKED`. Rev2's terminal is
`B3_R2_FULL_TILE_SUPPORTED`.

## Files

| file | what |
| --- | --- |
| `skel.bin` | Mode49 rev2 object — **84,952 B**, sha256 `83f28b4407220676e45944a58d4fd02d50fb18a41e350b780457798b18847ba3` |
| `host.sha256` | host exe — **221,992 B**, sha256 `6cd77f739a9df5dabe90e6067bf7fb8e920f16fd3ee2a84860819ea23abe7cda` |
| `stub.sha256` | unchanged stub — 8,128 B, sha256 `045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1` |
| `audit.txt` | disasm 25 checks PASS + counter arithmetic 6 checks PASS |
| `audit-negative-bias.txt` | removing bias setbit → `FAIL bias1_set_index_setbit_0` |
| `audit-negative-counter.txt` | rev1 source bug → `FAIL midkernel_tiles_delta_3` (midkernel_tiles=4) |
| `disasm-handler.txt`, `nm.txt` | actual V81 object |
| `policy-digests.csv`, `boundary-band.*`, `allowed-sets.*` | frozen, byte-identical to rev1 |
| `preflight-pass.txt`, `preflight-bad47.txt`, `preflight-bad48.txt` | runner controls |

## Validation

- generator/prereg policy: boundary counts P423/B523 (unchanged);
  boundary-band and allowed-sets digests identical to rev1;
  `hmx_ft_cases.h`/`hmx_ft_expected.h` byte-identical.
- independent policy audit: 20 checks PASS; host classifier selftest:
  35 checks PASS; `ft_cpu=PASS`.
- full-tile disasm audit: 25 checks PASS (counts 2/4/4/4, vsub2,
  syncht14, bias_setbit present) and **source counter audit: 6 checks
  PASS** (midkernel_tiles=3, vectors48, prologue5/80, sync14).
- counter negative control on rev1 source: `FAIL midkernel_tiles_delta_3`
  with midkernel_tiles=4; bias-index negative control exits1 with
  `FAIL bias1_set_index_setbit_0`.
- runner preflight: PASS L186 `6 49`, old 6 47/6 48 absent; bad copies
  exit90 before gate.
- `scripts/verify.ps1 -Profile Fast`: PASS.

## Next

Vibe independent Phase B (lineage from `86727d8`, byte-identical data,
one-line handler diff, counter audit positive/negative, audit/preflight
controls, build hashes). **No device contact until Phase B PASS is
recorded.** Budget: 1 build / 1 session / 1 attempt / 0 retry; gate
project `hexatrain-fulltile-rev2`.

**Phase B pre-validation: PASS** — see [PREVALIDATION.md](PREVALIDATION.md).
The contract header comment's stale rev1 prereg path is corrected in the
same Phase B record commit (documentation only).

The single rev2 session was then executed and ended
**`B3_R2_FULL_TILE_SUPPORTED`**. Budget fully consumed; no retry.

**Phase E post-validation: PASS** — see
[POSTVALIDATION.md](POSTVALIDATION.md). The terminal class is confirmed;
the §83.6 full-tile mission is complete.
