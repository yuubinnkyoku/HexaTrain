#!/usr/bin/env python3
"""Generate the frozen N1 HMX accumulator-probe battery and expectations.

Input: build/hmx_b3_r2_registered_arrays.txt (produced by the CPU simulator).
Outputs:
  host_tests/hmx_acc_residual_rpc/hmx_n1_cases.h
  host_tests/hmx_acc_residual_rpc/hmx_n1_expected.h
  docs/evidence/n1-body-0x0C2A6004/expected-digests.csv
  docs/evidence/n1-body-0x0C2A6004/battery-design.csv

The generator is a pre-run CPU design tool.  The registered expectations are
the committed generated header plus the digest constants; no device value is
used anywhere in this file.
"""

import argparse
import csv
import hashlib
import random
import struct
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RPC = ROOT / "host_tests" / "hmx_acc_residual_rpc"

import sys

sys.path.insert(0, str(RPC))
import hmx_c2_independent_classifier_test as c2  # noqa: E402

T8 = 32
CELLS = 1024
CONDITIONS = 7
MODELS = 4

CONDITION_NAMES = [
    "B1_replay_c2_cell260",
    "B2_boundary_sweep_0p03",
    "B3_magnitude_sweep",
    "B4_rn16_ties",
    "B5_single_product",
    "B6_order_permutations",
    "B7_cancellation",
]
MODEL_NAMES = [
    "M0_exact_double_sequential",
    "M1_f32_product_then_double_sum",
    "M2_f32_chain",
    "M3_f32_pairwise_tree",
]


def f16v(bits):
    return c2.fp16_to_f64(bits)


def f16frac(bits):
    return Fraction.from_float(f16v(bits))


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _f32_from_double(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def greedy_fp16_sum(target):
    """Return <=32 non-negative FP16 bit patterns whose exact sum is target."""
    rem = Fraction(target)
    out = []
    while rem > 0 and len(out) < 32:
        lo, hi = 0, 0x7BFF
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if f16frac(mid) <= rem:
                lo = mid
            else:
                hi = mid - 1
        if f16frac(lo) == 0:
            return None
        out.append(lo)
        rem -= f16frac(lo)
    return out if rem == 0 else None


def c2_operands(dump_path):
    sections, _ = c2.read_dump(str(dump_path))
    raw = sections["operands_deploy"]
    words = list(struct.unpack("<%dH" % (len(raw) // 2), raw))
    a_plain = words[4 * CELLS:5 * CELLS]
    w_plain = words[5 * CELLS:6 * CELLS]
    return a_plain, w_plain


def make_conditions(a_plain, w_plain):
    """Return A[7][1024] and W[7][1024] in decoded (row*32+i) order."""
    A, W, desc = [], [], []

    # B1: the C2 rev4 fixture evaluated by one single-MMA path.
    A.append(list(a_plain))
    W.append(list(w_plain))
    desc.append("C2 rev4 fixture (A_plain,B1 replay)")

    # B2: e/16 ULP sweep around the boundary between 0x27D5 and 0x27D6.
    # all 32 row vectors are the same a=2^-10 vector; the 32 columns are
    # the sweep points (k=-16..15).
    a = [0x1400] * CELLS  # fp16 2^-10
    w = [0] * CELLS
    for k in range(-16, 16):
        mid = (f16frac(0x27D5) + f16frac(0x27D6)) / 2
        ulp = f16frac(0x27D6) - f16frac(0x27D5)
        v = mid + Fraction(k, 16) * ulp
        ws = greedy_fp16_sum(16 * v)
        assert ws is not None and len(ws) <= 32, ("B2", k, ws)
        o = k + 16
        w[o * 32:o * 32 + len(ws)] = ws
    A.append(a)
    W.append(w)
    desc.append("boundary sweep e=k/16 ULP around (0x27D5,0x27D6), k=-16..15; A=2^-10")

    # B3: four magnitude bands, eight offsets each.
    a = [0x1400] * CELLS
    w = [0] * CELLS
    bands = [
        ("subnormal_boundary_0x03ff", 0x03FF),
        ("small_0x1000", 0x1000),
        ("near_one_0x3c00", 0x3C00),
        ("near_64_0x5400", 0x5400),
    ]
    offs = [-7, -3, -1, 0, 1, 3, 7, 11]
    for bi, (nm, b) in enumerate(bands):
        ulp = f16frac(b + 1) - f16frac(b)
        mid = (f16frac(b) + f16frac(b + 1)) / 2
        for j, k in enumerate(offs):
            v = mid + Fraction(k, 16) * ulp
            ws = greedy_fp16_sum(16 * v)
            assert ws is not None, ("B3", nm, k, ws)
            o = bi * 8 + j
            w[o * 32:o * 32 + len(ws)] = ws
    A.append(a)
    W.append(w)
    desc.append("four bands x 8 offsets; A=2^-10")

    # B4: exact RN16 ties at 32 anchors (both lower parity classes included).
    anchors = [
        0x0000, 0x0001, 0x0002, 0x0011,
        0x03FE, 0x03FF, 0x0400, 0x0401,
        0x07FF, 0x0800, 0x1000, 0x1001,
        0x1800, 0x2000, 0x27D4, 0x27D5,
        0x27D6, 0x3000, 0x3BFF, 0x3C00,
        0x3C01, 0x4000, 0x4800, 0x4BFF,
        0x5400, 0x5401, 0x5BFF, 0x6400,
        0x0003, 0x0004, 0x0005, 0x0006,
    ]
    a = [0x1400] * CELLS
    w = [0] * CELLS
    for o, b in enumerate(anchors):
        mid = (f16frac(b) + f16frac(b + 1)) / 2
        ws = greedy_fp16_sum(16 * mid)
        assert ws is not None, ("B4", hex(b), ws)
        w[o * 32:o * 32 + len(ws)] = ws
    A.append(a)
    W.append(w)
    desc.append("32 exact midpoint ties (anchors list), A=2^-10")

    # B5: one product only: A row is [1,0,...], W[o,0] from the C2 W row4.
    a = [0] * CELLS
    for s in range(T8):
        a[s * 32] = 0x3C00  # 1.0
    w = [0] * CELLS
    for o in range(T8):
        w[o * 32] = w_plain[4 * 32 + o]
    A.append(a)
    W.append(w)
    desc.append("one product per cell: A[s,0]=1; W[o,0]=C2 W row4 entry o")

    # B6: 32 same-multiset order permutations. Row s and column s use the
    # same permutation of the C2 cell260 A row and W row, so the diagonal
    # cell (s,s) is exactly the same 32-product multiset in a different order.
    # The permutations are chosen only from CPU-side permutations where the
    # sequential f32 accumulator and the pairwise f32 tree accumulator differ
    # (after the final RN16, 26 of the 32 diagonal cells also differ in bits).
    # Off-diagonal cells are auxiliary (two permutations mix) and are still
    # compared to every model.
    av = [f16v(x) for x in a_plain[8 * 32:9 * 32]]
    w0 = w_plain[4 * 32:5 * 32]
    a_row8_bits = a_plain[8 * 32:9 * 32]

    def _models_for_perm(idx):
        ps = [av[idx[i]] * f16v(w0[idx[i]]) for i in range(32)]
        e = sum(ps)
        sf = 0.0
        for p in ps:
            sf = f32(sf + f32(p))
        tree = list(ps)
        while len(tree) > 1:
            tree = [f32(tree[i] + tree[i + 1])
                    for i in range(0, len(tree), 2)]
        return e, sf, tree[0]

    rng = random.Random(20261219)
    perms = []
    seen = set()
    while len(perms) < 32:
        idx = list(range(32))
        rng.shuffle(idx)
        if tuple(idx) in seen:
            continue
        e_acc, s_acc, t_acc = _models_for_perm(idx)
        if s_acc != t_acc:
            perms.append(idx)
            seen.add(tuple(idx))
    a = []
    for s in range(T8):
        a.extend(a_row8_bits[perms[s][i]] for i in range(32))
    w = []
    for o in range(T8):
        w.extend(w0[i] for i in perms[o])
    A.append(a)
    W.append(w)
    desc.append("32 diagonal same-multiset permutations of C2 cell260; off-diagonal auxiliary")

    # B7: mixed-sign cancellation around the 0/0x0001 boundary.
    a = [0x1400] * CELLS
    w = [0] * CELLS
    ulp = Fraction(1, 1 << 24)
    es = [-7, -5, -3, -1, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23]
    for j, k in enumerate(es):
        sign = -1 if j % 2 else 1
        v = (Fraction(1, 2) + Fraction(k, 16)) * ulp
        tuner = greedy_fp16_sum(16 * v)
        assert tuner is not None, ("B7", k, tuner)
        if sign < 0:
            tuner = [x | 0x8000 for x in tuner]
        wc = [0x3C00, 0xBC00] + tuner
        wt = tuner + [0x3C00, 0xBC00]
        w[(2 * j) * 32:(2 * j) * 32 + len(wc)] = wc
        w[(2 * j + 1) * 32:(2 * j + 1) * 32 + len(wt)] = wt
    A.append(a)
    W.append(w)
    desc.append("mixed-sign +/-1 cancellation; tuner order cf/tf; zero boundary")

    assert len(A) == CONDITIONS and len(W) == CONDITIONS
    for c in range(CONDITIONS):
        assert len(A[c]) == CELLS and len(W[c]) == CELLS
    return A, W, desc, perms, anchors, bands, offs, es


def model_aggregate(a, w):
    """Compute the four model prediction arrays for one condition."""
    a = [f16v(x) for x in a]
    w = [f16v(x) for x in w]
    out = [[[0] * CELLS for _ in range(2)] for _ in range(MODELS)]
    for s in range(T8):
        for o in range(T8):
            ps = [a[s * 32 + i] * w[o * 32 + i] for i in range(32)]
            e = 0.0
            for p in ps:
                e += p
            e1 = 0.0
            for p in ps:
                e1 += f32(p)
            sf = 0.0
            for p in ps:
                sf = f32(sf + f32(p))
            tree = list(ps)
            while len(tree) > 1:
                tree = [f32(tree[i] + tree[i + 1])
                        for i in range(0, len(tree), 2)]
            accs = (e, e1, sf, tree[0])
            idx = s * 32 + o
            for m, acc in enumerate(accs):
                p1 = c2.f64_to_fp16_rn(64.0 * acc)
                p2 = c2.f64_to_fp16_rn(-64.0 * acc)
                out[m][0][idx] = 0 if (p1 & 0x8000) else p1
                out[m][1][idx] = 0 if (p2 & 0x8000) else p2
    return out


def boundary_distance_ulp(v):
    """Distance of a nonnegative exact scaled value from its nearest RN16
    midpoint, in units of the local FP16 quantum."""
    v = abs(v)
    r = c2.f64_to_fp16_rn(v)
    rv = f16v(r)
    if rv <= v:
        lo, hi = r, r + 1
    else:
        lo, hi = r - 1, r
    if lo < 0:
        lo = 0
    if hi > 0x7BFF:
        hi = 0x7BFF
    lv, hv = f16v(lo), f16v(hi)
    if hv == lv:
        return 0.5
    return abs(v - (lv + hv) / 2.0) / (hv - lv)


def write_header(path, lines):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def u16_array_decl(name, values, per_line=16):
    lines = ["static const uint16_t %s[%d] = {" % (name, len(values))]
    for i in range(0, len(values), per_line):
        lines.append("    " + ", ".join("0x%04X" % v for v in values[i:i + per_line]) + ",")
    lines.append("};")
    return lines


def u16_matrix_decl(name, rows, per_line=16):
    lines = ["static const uint16_t %s[%d][%d] = {" % (name, len(rows), len(rows[0]))]
    for c, values in enumerate(rows):
        lines.append(" { /* %d: %s */" % (c, CONDITION_NAMES[c]))
        for i in range(0, len(values), per_line):
            lines.append("  " + ", ".join("0x%04X" % v for v in values[i:i + per_line]) + ",")
        lines.append(" },")
    lines.append("};")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", default=str(ROOT / "build" / "hmx_b3_r2_registered_arrays.txt"))
    args = ap.parse_args()
    a_plain, w_plain = c2_operands(Path(args.dump))
    A, W, desc, perms, anchors, bands, offs, es = make_conditions(a_plain, w_plain)

    # Frozen contract FNV constants: aggregate packed A/W over all 7
    # conditions and the final loaded (B7) W tail-128.
    def _packed(vals, act):
        out = [0] * CELLS
        if act:
            for s in range(32):
                for i in range(32):
                    out[((s >> 1) * 64) + i * 2 + (s & 1)] = vals[s * 32 + i]
        else:
            for o in range(32):
                for i in range(32):
                    out[((i >> 1) * 64) + o * 2 + (i & 1)] = vals[o * 32 + i]
        return out

    ha = hw = 2166136261
    for c in range(CONDITIONS):
        for b in struct.pack("<1024H", *_packed(A[c], True)):
            ha = ((ha ^ b) * 16777619) & 0xFFFFFFFF
        for b in struct.pack("<1024H", *_packed(W[c], False)):
            hw = ((hw ^ b) * 16777619) & 0xFFFFFFFF
    assert ha == 0xB750A99E and hw == 0x4003881F, (hex(ha), hex(hw))
    wt = 2166136261
    for b in struct.pack("<1024H", *_packed(W[6], False))[-128:]:
        wt = ((wt ^ b) * 16777619) & 0xFFFFFFFF
    assert wt == 0xA7B537C5, hex(wt)

    all_models = []
    for c in range(CONDITIONS):
        all_models.append(model_aggregate(A[c], W[c]))
    # All M1 == M0 (an FP16xFP16 product is exactly representable in f32).
    for c in range(CONDITIONS):
        assert all_models[c][0] == all_models[c][1], ("M1 != M0", c)

    # mask from exact M0 magnitude distances
    mask = [[0] * CELLS for _ in range(CONDITIONS)]
    boundary_counts = []
    for c in range(CONDITIONS):
        av = [f16v(x) for x in A[c]]
        wv = [f16v(x) for x in W[c]]
        cnt = 0
        for s in range(T8):
            for o in range(T8):
                acc = 0.0
                for i in range(32):
                    acc += av[s * 32 + i] * wv[o * 32 + i]
                if boundary_distance_ulp(64.0 * acc) <= 0.25:
                    mask[c][s * 32 + o] = 1
                    cnt += 1
        boundary_counts.append(cnt)

    cases_lines = [
        "// SPDX-License-Identifier: Apache-2.0",
        "// Copyright 2026 yuubinnkyoku",
        "// GENERATED by scripts/gen_hmx_n1_battery.py — do not hand edit.",
        "// N1 battery inputs, decoded layout: A[s*32+i], W[o*32+i].",
        "#ifndef HEXATRAIN_HMX_N1_CASES_H",
        "#define HEXATRAIN_HMX_N1_CASES_H",
        "#include <stdint.h>",
        "#define HMX_N1_CONDITIONS %d" % CONDITIONS,
        "#define HMX_N1_CELLS %d" % CELLS,
        "",
    ]
    for c in range(CONDITIONS):
        cases_lines.append("/* %d: %s */" % (c, CONDITION_NAMES[c]))
    cases_lines += u16_matrix_decl("hmx_n1_a", A, 16)
    cases_lines += [""]
    cases_lines += u16_matrix_decl("hmx_n1_w", W, 16)
    cases_lines.append("")
    cases_lines += [
        "static const char *const hmx_n1_condition_names[HMX_N1_CONDITIONS] = {",
        "    " + ", ".join('"%s"' % n for n in CONDITION_NAMES),
        "};",
        "",
        "#endif /* HEXATRAIN_HMX_N1_CASES_H */",
    ]
    cases_path = RPC / "hmx_n1_cases.h"
    write_header(cases_path, cases_lines)

    # digest rows
    digest_rows = []
    expected_lines = [
        "// SPDX-License-Identifier: Apache-2.0",
        "// Copyright 2026 yuubinnkyoku",
        "// GENERATED by scripts/gen_hmx_n1_battery.py — do not hand edit.",
        "// N1 pre-registered expectations: model/condition/pos or neg arrays.",
        "#ifndef HEXATRAIN_HMX_N1_EXPECTED_H",
        "#define HEXATRAIN_HMX_N1_EXPECTED_H",
        "#include <stdint.h>",
        "#define HMX_N1_MODELS %d" % MODELS,
        "static const char *const hmx_n1_model_names[HMX_N1_MODELS] = {",
        "    " + ", ".join('"%s"' % n for n in MODEL_NAMES),
        "};",
        "",
        "static const unsigned char hmx_n1_boundary_mask[HMX_N1_CONDITIONS][HMX_N1_CELLS] = {",
    ]
    for c in range(CONDITIONS):
        expected_lines.append("  { /* %s */" % CONDITION_NAMES[c])
        for i in range(0, CELLS, 32):
            expected_lines.append("    " + ", ".join(str(v) for v in mask[c][i:i + 32]) + ",")
        expected_lines.append("  },")
    expected_lines += ["};", ""]
    # per model flattened: [model][condition][half][cell]
    expected_lines.append(
        "static const uint16_t hmx_n1_expected[HMX_N1_MODELS][HMX_N1_CONDITIONS][2][HMX_N1_CELLS] = {")
    for m in range(MODELS):
        expected_lines.append(" { /* %s */" % MODEL_NAMES[m])
        for c in range(CONDITIONS):
            expected_lines.append("  { /* %s */" % CONDITION_NAMES[c])
            for half in range(2):
                arr = all_models[c][m][half]
                expected_lines += u16_array_decl("hmx_n1_exp_%d_%d_%d" % (m, c, half), arr, 16)
                # replace the declaration name with plain braces? arrays inline need braces only
            expected_lines.append("  },")
        expected_lines.append(" },")
    # The above emitted named arrays inside an initializer (illegal); rewrite below
    # with pure brace initializers instead.
    expected_lines = expected_lines[:expected_lines.index(
        "static const uint16_t hmx_n1_expected[HMX_N1_MODELS][HMX_N1_CONDITIONS][2][HMX_N1_CELLS] = {")]
    expected_lines.append(
        "static const uint16_t hmx_n1_expected[HMX_N1_MODELS][HMX_N1_CONDITIONS][2][HMX_N1_CELLS] = {")
    for m in range(MODELS):
        expected_lines.append(" { /* %s */" % MODEL_NAMES[m])
        for c in range(CONDITIONS):
            expected_lines.append("  { /* %s */" % CONDITION_NAMES[c])
            for half in range(2):
                arr = all_models[c][m][half]
                expected_lines.append("   {")
                for i in range(0, CELLS, 16):
                    expected_lines.append(
                        "    " + ", ".join("0x%04X" % v for v in arr[i:i + 16]) + ",")
                expected_lines.append("   },")
            expected_lines.append("  },")
        expected_lines.append(" },")
    expected_lines += ["};", ""]
    digest_lines = [
        "static const char *const hmx_n1_expected_sha[HMX_N1_MODELS][HMX_N1_CONDITIONS][2] = {",
    ]
    for m in range(MODELS):
        digest_lines.append(" { /* %s */" % MODEL_NAMES[m])
        for c in range(CONDITIONS):
            digs = []
            for half in (0, 1):
                b = b"".join(struct.pack("<H", v) for v in all_models[c][m][half])
                d = hashlib.sha256(b).hexdigest()
                digest_rows.append(dict(
                    condition=CONDITION_NAMES[c], model=MODEL_NAMES[m],
                    half="pos" if half == 0 else "neg", sha256=d))
                digs.append('"%s"' % d)
            digest_lines.append("  { %s }," % ", ".join(digs))
        digest_lines.append(" },")
    digest_lines += ["};", "", "#endif /* HEXATRAIN_HMX_N1_EXPECTED_H */"]
    expected_lines += digest_lines
    expected_path = RPC / "hmx_n1_expected.h"
    write_header(expected_path, expected_lines)

    ev = ROOT / "docs" / "evidence" / "n1-body-0x0C2A6004"
    ev.mkdir(parents=True, exist_ok=True)
    with open(ev / "expected-digests.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["condition", "model", "half", "sha256"])
        w.writeheader()
        w.writerows(digest_rows)

    with open(ev / "battery-design.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["condition", "description", "boundary_cells_of_1024"])
        for c in range(CONDITIONS):
            w.writerow([CONDITION_NAMES[c], desc[c], boundary_counts[c]])

    print("n1_generator conditions=%d cells=%d models=%d" % (CONDITIONS, CELLS, MODELS))
    for c in range(CONDITIONS):
        same = all(all_models[c][m] == all_models[c][0] for m in range(MODELS))
        print("  %s boundary=%d all_models_equal_m0=%s" %
              (CONDITION_NAMES[c], boundary_counts[c], same))
    print("n1_generator=PASS")


if __name__ == "__main__":
    main()
