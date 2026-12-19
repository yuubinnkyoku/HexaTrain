# Phase B — independent pre-validation record (d8-body-0x0D1A6007)

Recorded 2026-12-19 from the second reader's (Vibe's) Phase B report. The
pre-registration this clears is
[docs/hmx-v81-d8-body-prereg.md](../../hmx-v81-d8-body-prereg.md) §8, checked
against the Phase A commit `c117515` (`c1175156053ee0e4320371562b4b62def43336d8`).

## Result: PASS

The second reader reported **29 checks, 0 fail, PRE-VALIDATION PASS**.
No mismatch was found, so no correction to §4 was needed and the §7 correction
note stays empty.

## What was checked (as reported)

| check | result |
| --- | --- |
| registered 4 constants `C6231266 / 3B2D22D2 / 8B88609F / A66AF695` reproduced in the same run (gate) | match |
| the four reference digests of §4.3 (safe / wlo / ahi / both) | exact match |
| the `safe` head 16 values (§4.3) as u16 values | exact match |
| the 25 common words of §4.1 (guard FNV `0xF5EBD5C5`, guard status `0x011FFF00`, readback `0x00200004`, schema/magic/counts, …) | all match |
| the per-condition echoes of §4.2 (fill / address / selector, 12 words A–D) | all match |
| the classification table and the four digests vs registered revision 3 §9 | match |

The second reader took the declaration table from the committed text of
`c117515` and compared it literally, without normalising hex or endianness,
against an independently written Python verbatim port of the contract header
and the simulator C model. No gcc was available in their environment, so the
model was a Python port. The four digest matches also exercise the port itself.

## What this record is and is not

- It satisfies §8's condition ("the second reader reports PASS for this
  pre-validation and it is recorded in the repository"). The run is no longer
  prohibited by §8.
- It is a transcription of the second reader's report. The second reader's own
  model file is not part of this repository.
- It does **not** authorise the session. The §9 budget (1 gate acquisition,
  1 identity call, 4 condition runs A→B→C→D, 0 retries) is the owner's
  decision, and no owner approval had been given when this file was committed.
- It records no observation: the critical interval has still never been
  executed, and the labels remain `B3_R2_SYNC_UNPROVEN` / `C2 NOT_RUN` /
  `D8_CONTRACT_FAILED`.
