# D8 FALSIFIED — re-analysis registration (2026-12-19)

Status: **submitted** after the Phase E literal verification. This is a
**re-analysis registration**: it requests no device session and authorises no
device contact (CPU-only). It registers what the re-analysis found, what the
next device pre-registration must fix, and the values a Phase B check can verify.

Companions: the binding pre-registration
[hmx-v81-d8-body-prereg.md](hmx-v81-d8-body-prereg.md) (`c117515`), the run
record [evidence/d8-body-0x0D1A6007/READINGS.md](evidence/d8-body-0x0D1A6007/READINGS.md)
(§6–§7), worklog §70–§71.

## 1. The verdict being re-analysed

The one session of 2026-12-19 (stamp `0x0D1A6007`, build `1820472b…`) ran only
condition A. `d8_contract=PASS first_bad=ok`; all 25 common u32 words and the
3 condition-A echo words matched the declaration; `d8_observed_sha256 =
9c3f35bb…c96a` matched none of the four references → `d8_label=D8_CONTROL_ANOMALY`.
Per the pre-registration §5 the verdict is **FALSIFIED**; the stop rule ended
the session after A (B/C/D not run); no retry. The Phase E literal check
confirmed this verdict.

The critical interval executed for the first time in that session
(`mxclracc=1 mma=3 convert=1 store=1`).

## 2. Finding R-1 — the comparison hashed two different cell orders

**The registered references are hashes of the decoded cell order `s*32+o`; the
host hashed the returned slots in the raw (crouton) word order.**

- The evidence contract (rev3) §1 lists the reference arrays as "u16 LE, cell
  order `s*32+o`", and §2 item 9 requires "Full 2,048 B of `out_pos` returned
  as zero-extended u16 in **decoded cell order**".
- The handler's readback is `results[i] = (int)out[i]` over the raw VTCM tile —
  the PRM crouton order `store(s,o) = (s>>1)*64 + o*2 + (s&1)`
  (`hmx_b3_r2_store_u16`), not `s*32+o`.
- `d8_observed_sha` (hmx_mode46_host.h) hashes the slots in that returned order.

Values (SHA-256 over the 1,024 u16 values, u16 LE, as defined in §4.0 of the
pre-registration):

| array | digest |
| --- | --- |
| the 1,024 returned slots, as printed | `9c3f35bb960e88a8d36f27bedb5945ac5426ed279fe29b1e8e3efbb427ecb96a` |
| those slots after `cc_decode_tile` | `06e042bcc5b876ecae38cbf48b068b9e887a63951eba2da3f086bab4a81ac38d` |
| `safe` reference (decoded order, registered) | `c9abf30e3b440ddaa2e21bf0b0d327195c7eb8d3f23c5960abaa7debea20203d` |
| `safe` reference written in raw (crouton) order | `13e5e336e14057a4a79ded020fb7bafd6a648d2440c258ed1bc2bc96ff54172e` |

The last row is what the host would print if the device reproduced `safe`
exactly: `13e5e336…`, which is not one of the four registered digests. **As
implemented this registration could not PASS.**

The raw-order hashes of the other three references are `429f0f22…` (wlo),
`28dbf6ee…` (ahi), `6fd73175…` (both) — also none is a registered digest.

Single-cell check (independent of the second reader's exhaustive scan): the
returned slots differ from raw-order `safe` in 1 cell and from raw-order
wlo/ahi/both in 543 / 777 / 853 cells. A one-cell substitution can therefore
only reach raw-order `safe` (digest `13e5e336…`, not allowed), so no single-cell
substitution reaches a registered digest.

## 3. Finding R-2 — the one-cell difference is an accumulation-precision effect

After the registered decode the returned array equals `safe` in 1,023 of 1,024
cells. The difference is decoded index 260 (s=8, o=4): `safe` `0x26BA`
(0.026275634765625), observed `0x26BC` (0.02630615234375) — +2 in the u16 bits.

Recomputing the arithmetic for that cell from the operand fixture:

| accumulation | value (×64) | FP16 bits | vs `safe` |
| --- | --- | --- | --- |
| CPU model: float32 sequential (per-MMA dot, then the three sums) | 0.026275917887687683 | `0x26BA` | 0 / 1,024 cells differ |
| exact-double accumulation of the same products | 0.026303572114557028 | `0x26BC` | 1 / 1,024 cells differ (index 260) |

The exact-double accumulation equals the decoded observed array at all 1,024
cells (i.e. `safe` except cell 260, where it gives the device's `0x26BC`). The
midpoint between the two FP16 values is `0x26BB` = 0.0262908935546875. The
repo's PRM notes record the HMX accumulator as 37-bit floating point
(`hmx-v81-prm-layout-e3c-diagnosis.md`), wider than a float32 chain. So the
device value is the better-rounded one: a **model-precision artifact**, not a
synchronization signal, and not the cause of the FALSIFIED verdict (which comes
from R-1).

## 4. Why the Phase B pre-validation could not catch the order defect

Phase B (§8 of `c117515`) compared the declaration values of §4 against the
model: the four reference digests and every declared word matched exactly. The
defect is not in a declared value but in the **host code that computes the
compared value** (`d8_observed_sha` over the returned slot order). No row of
the declaration says which order the host hashes; a declaration-vs-model
comparison cannot see the host's choice. It is a CPU-checkable class of defect,
but only by an end-to-end identity check of the comparison path — a host digest
self-test — which the Phase B scope did not include.

## 5. Re-analysis declarations (for the next Phase B, literal values)

Every value below has a declared type. `hex64` = 64-char lowercase SHA-256 of
the 1,024 u16 values serialised u16 LE (§4.0 of the pre-registration); `u16` =
a 16-bit value; `index` = decoded row-major `s*32+o`.

| claim | declared value |
| --- | --- |
| SHA-256 of the 1,024 returned slots, raw order | `9c3f35bb960e88a8d36f27bedb5945ac5426ed279fe29b1e8e3efbb427ecb96a` |
| SHA-256 of those slots after `cc_decode_tile` (decoded order) | `06e042bcc5b876ecae38cbf48b068b9e887a63951eba2da3f086bab4a81ac38d` |
| SHA-256 of `safe` in decoded order (registered) | `c9abf30e3b440ddaa2e21bf0b0d327195c7eb8d3f23c5960abaa7debea20203d` |
| SHA-256 of `safe` written in raw crouton order | `13e5e336e14057a4a79ded020fb7bafd6a648d2440c258ed1bc2bc96ff54172e` |
| the unique decoded index where the decoded observation differs from `safe` | `260` (s=8, o=4) |
| `safe` u16 at index 260 | `0x26BA` |
| observed decoded u16 at index 260 | `0x26BC` |
| decoded observation with index 260 set to `0x26BA` → SHA-256 | `c9abf30e3b440ddaa2e21bf0b0d327195c7eb8d3f23c5960abaa7debea20203d` |
| float32 sequential accumulation: cells differing from `safe` | 0 of 1,024 |
| exact-double accumulation: cells differing from `safe` | 1 of 1,024 (index 260, `0x26BC`) |
| float32 chain value ×64 at index 260 | 0.026275917887687683 |
| exact-double value ×64 at index 260 | 0.026303572114557028 |
| midpoint `0x26BB` | 0.0262908935546875 |
| raw-order SHA-256 of `wlo` / `ahi` / `both` | `429f0f2231f2c440d60f783f76f08ce1805b0b5b2d5bd593679411ffcb55955b` / `28dbf6eed05a1294b781b918c5233a9caa2875faa24a353b90b15aeab2ccc185` / `6fd73175234b2d2b951932950a33832f4a258d85c4d365938ada56591f1d281c` |

## 6. Required fixes before any next device pre-registration

1. **One canonical cell order.** State unambiguously that the compared array is
   the decoded cell order `s*32+o` (the evidence contract's wording), and make
   the comparator conform: either the handler returns the decoded order
   (`results[s*32+o] = out[store(s,o)]`) or the host decodes before hashing.
   Whichever is chosen, the pre-registration §4.0 must say it, and the same
   text must be in the contract.
2. **A host digest self-test as a pre-run gate.** Feed the four reference
   arrays (decoded) through the host's own serialisation/comparison and require
   the registered digest (`c9abf30e…` etc.); include the negative control
   (`13e5e336…` raw order must not match). This is the check that would have
   caught R-1 without a device.
3. **The accumulator model.** Adopt an accumulation model that reflects the
   37-bit ACC (candidate: exact-double sum — it matches the device at index
   260), or explicitly register the single-cell delta. Recompute the four
   reference digests under the adopted model **in the new registration**: they
   would be new numbers; the numbers of `c117515` are not edited.
4. New build stamp and a fresh audit; then a new binding pre-registration with
   one session budget, separately approved.

## 7. What this document does not change

- It does not change the FALSIFIED verdict on `c117515`, nor any §4 value.
- It requests no device session and authorises no device contact.
- Labels: `B3_R2_SYNC_UNPROVEN` (unchanged), `C2 NOT_RUN` (unchanged),
  `D8_CONTROL_ANOMALY` (the terminal class of the session; the D8 question
  remains unanswered — no numeric D8 answer exists).
- The critical interval has been executed once (condition A only, one session,
  zero retries).
