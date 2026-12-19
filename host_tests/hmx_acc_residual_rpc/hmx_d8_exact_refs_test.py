#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 yuubinnkyoku
"""D8 exact-double reference derivation — the 2026-12-19 re-analysis model.

The c117515 D8 references were derived with a float32 sequential accumulation
chain (hmx_d8_min_sim.c / hmx_b3_r2_full_tile_sim.c). The single device
condition-A observation equals the exact-double accumulation in all 1,024 cells
and differs from the float32 chain at exactly one cell (decoded 260, 0x26BA ->
0x26BC): re-analysis R-2, docs/hmx-v81-d8-reanalysis-registration.md §3.

This program re-derives the four D8 reference arrays with the exact-double
model and writes them to build/hmx_d8_exact_reference_arrays.txt for the host
digest self-test (probe_d8_digest_selftest.c). It also checks:

  - the exact-double digests are the four declared in
    docs/hmx-v81-d8-body-prereg-r2.md §4.3;
  - the float32 chain (reproduced here and compared with the dump) is the old
    c117515 model, and differs from the exact model only for `safe`, cell 260.

Input : build/hmx_d8_reference_arrays.txt (what hmx_d8_min_sim writes).
Output: build/hmx_d8_exact_reference_arrays.txt (same section format, exact).
"""

import hashlib
import struct
import sys

T8 = 32
CELLS = T8 * T8
FILL = 0xA5A5

# docs/hmx-v81-d8-body-prereg-r2.md §4.3 — the exact-double references.
EXACT_SHA = {
    "safe": "06e042bcc5b876ecae38cbf48b068b9e887a63951eba2da3f086bab4a81ac38d",
    "wlo": "f0b3b4aa71b09377a826f2a6d98903d4aa56fdc45911c373057d3fe69881f6fb",
    "ahi": "b6328e88b4f9be50e6ace56b9a1db552a1ce3873f5d1f1a3016781cfe0760fcc",
    "both": "5285b463b94e16aac99635ae5a706c286665249be731292f8ad12449de32535d",
}
# c117515 (float32 chain), for the comparison only.
F32_SHA = {
    "safe": "c9abf30e3b440ddaa2e21bf0b0d327195c7eb8d3f23c5960abaa7debea20203d",
    "wlo": "f0b3b4aa71b09377a826f2a6d98903d4aa56fdc45911c373057d3fe69881f6fb",
    "ahi": "b6328e88b4f9be50e6ace56b9a1db552a1ce3873f5d1f1a3016781cfe0760fcc",
    "both": "5285b463b94e16aac99635ae5a706c286665249be731292f8ad12449de32535d",
}
CONDS = {"safe": (0, 0), "wlo": (0, 1), "ahi": (1, 0), "both": (1, 1)}

CHECKS = [0, 0]


def check(cond, tag):
    CHECKS[0] += 1
    if not cond:
        CHECKS[1] += 1
        print("FAIL " + tag)


def f16(v):
    return struct.unpack("<e", struct.pack("<H", v))[0]


def to16(x):
    return struct.unpack("<H", struct.pack("<e", x))[0]


def stored(h):
    """The registered convert law: a negative FP16 result stores 0."""
    return 0 if (h & 0x8000) else h


def sha(arr):
    return hashlib.sha256(b"".join(x.to_bytes(2, "little") for x in arr)).hexdigest()


def read_dump(path):
    lines = [l.strip() for l in open(path, "r", encoding="ascii") if l.strip()]
    i0 = lines.index("section=operands_deploy")
    j = i0 + 1
    bs = []
    while j < len(lines) and not lines[j].startswith("section="):
        bs.append(lines[j])
        j += 1
    raw = bytes(int(x, 16) for x in bs)
    u16 = list(struct.unpack("<%dH" % (len(raw) // 2), raw))
    names = ["ahi", "alo", "whi", "wlo", "a_plain", "w_plain"]
    ops = {n: u16[k * CELLS:(k + 1) * CELLS] for k, n in enumerate(names)}
    refs = {}
    cur = None
    for l in lines[j:]:
        if l.startswith("section="):
            cur = l.split("=", 1)[1]
            refs[cur] = []
            continue
        if cur and len(l) <= 4:
            refs[cur].append(int(l, 16))
    return ops, refs


def derive(ops, corrupt_ahi, corrupt_wlo):
    """Return (exact, f32) arrays for one condition, decoded cell order."""
    ahi = [FILL] * CELLS if corrupt_ahi else ops["ahi"]
    wlo = [FILL] * CELLS if corrupt_wlo else ops["wlo"]
    alo, whi = ops["alo"], ops["whi"]
    v = {
        "ahi": [f16(x) for x in ahi],
        "alo": [f16(x) for x in alo],
        "whi": [f16(x) for x in whi],
        "wlo": [f16(x) for x in wlo],
    }
    exact = []
    f32 = []
    for s in range(T8):
        for o in range(T8):
            tot = 0.0
            acc = 0.0
            for (na, nw) in (("ahi", "whi"), ("ahi", "wlo"), ("alo", "whi")):
                dot = 0.0
                for i in range(T8):
                    p = v[na][s * T8 + i] * v[nw][o * T8 + i]
                    tot += p
                    dot = struct.unpack("<f", struct.pack("<f", dot + p))[0]
                acc = struct.unpack("<f", struct.pack("<f", acc + dot))[0]
            exact.append(stored(to16(tot * 64.0)))
            f32.append(stored(to16(acc * 64.0)))
    return exact, f32


def main():
    dump = sys.argv[1] if len(sys.argv) > 1 else "build/hmx_d8_reference_arrays.txt"
    out = sys.argv[2] if len(sys.argv) > 2 else "build/hmx_d8_exact_reference_arrays.txt"
    ops, refs = read_dump(dump)

    exact_arrays = {}
    for name, (ca, cw) in CONDS.items():
        exact, f32 = derive(ops, ca, cw)
        exact_arrays[name] = exact
        check(sha(exact) == EXACT_SHA[name], "exact_digest_%s" % name)
        check(f32 == refs[name], "f32_reproduces_dump_%s" % name)
        check(sha(f32) == F32_SHA[name], "f32_digest_%s" % name)

    # The exact model differs from the float32 model only for safe, at one cell.
    for name in CONDS:
        d = [i for i in range(CELLS) if exact_arrays[name][i] != refs[name][i]]
        if name == "safe":
            check(d == [260], "safe_exact_diff_index_260")
            check(exact_arrays[name][260] == 0x26BC and refs[name][260] == 0x26BA,
                  "safe_exact_diff_values")
        else:
            check(d == [], "exact_equals_f32_%s" % name)

    with open(out, "w", encoding="ascii", newline="\n") as f:
        f.write("# D8 exact-double reference arrays (re-analysis R-2, 2026-12-19)\n")
        for name in ("safe", "wlo", "ahi", "both"):
            f.write("# sha256_%s=%s\n" % (name, EXACT_SHA[name]))
            f.write("section=%s\n" % name)
            for x in exact_arrays[name]:
                f.write("%04x\n" % x)

    print("d8_exact_refs_checks=%d fail=%d" % (CHECKS[0], CHECKS[1]))
    if CHECKS[1]:
        print("d8_exact_refs=FAIL")
        return 1
    print("d8_exact_refs=PASS exact-double references: safe 06e042bc… wlo/ahi/both unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
