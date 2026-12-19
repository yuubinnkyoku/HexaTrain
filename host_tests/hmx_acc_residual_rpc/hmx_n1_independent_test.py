#!/usr/bin/env python3
"""Independent CPU audit of the generated N1 battery and expectations.

Reads only the generated case/expected headers and the digest CSV, recomputes
the four models with independent math, and checks the registered digests,
boundary mask, FNV constants, and the known C2 replay anchors.
"""

import csv
import hashlib
import math
import re
import struct
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RPC = ROOT / "host_tests" / "hmx_acc_residual_rpc"
EV = ROOT / "docs" / "evidence" / "n1-body-0x0C2A6004"
CHECKS = {"n": 0, "fail": 0}

sys.path.insert(0, str(RPC))
import hmx_c2_independent_classifier_test as h  # noqa: E402

T8 = 32
CELLS = 1024
CONDITIONS = 7
MODELS = 4


def check(cond, tag):
    CHECKS["n"] += 1
    if not cond:
        CHECKS["fail"] += 1
        print("FAIL " + tag)
    return bool(cond)


def strip_comments(s):
    return re.sub(r"/\*.*?\*/", "", re.sub(r"//[^\n]*", "", s), flags=re.S)


def parse_u16_matrix(text, name):
    m = re.search(r"static const uint16_t\s+" + re.escape(name) +
                  r"\[(\d+)\]\[(\d+)\]\s*=\s*\{(.*?)\n\};", text, re.S)
    assert m, name
    nums = [int(x, 0) for x in re.findall(
        r"\b(?:0x[0-9A-Fa-f]+|\d+)\b", strip_comments(m.group(3)))]
    assert len(nums) == int(m.group(1)) * int(m.group(2))
    return [nums[i:i + int(m.group(2))]
            for i in range(0, len(nums), int(m.group(2)))]


def parse_mask(text):
    m = re.search(r"static const unsigned char\s+hmx_n1_boundary_mask"
                  r"\[[^\]]+\]\[[^\]]+\]\s*=\s*\{(.*?)\n\};", text, re.S)
    assert m
    nums = [int(x) for x in re.findall(r"\b[01]\b",
                                       strip_comments(m.group(1)))]
    assert len(nums) == 7 * 1024, len(nums)
    return [nums[i:i + 1024] for i in range(0, len(nums), 1024)]


def parse_digest_array(text):
    m = re.search(r"static const char \*const hmx_n1_expected_sha"
                  r"\[HMX_N1_MODELS\]\[HMX_N1_CONDITIONS\]\[2\]\s*=\s*\{(.*?)\n\};",
                  text, re.S)
    assert m
    return re.findall(r'"([0-9a-f]{64})"', m.group(1))


def f32(x):
    """Round a binary64 Python float to binary32 (RN-even)."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f16(v):
    return h.fp16_to_f64(v)


def models(a_bits, w_bits):
    """Return [4][2][1024] (positive, negative) arrays."""
    a = [f16(x) for x in a_bits]
    w = [f16(x) for x in w_bits]
    out = [[[0] * CELLS for _ in range(2)] for _ in range(MODELS)]
    for s in range(T8):
        for o in range(T8):
            ps = [a[s * 32 + i] * w[o * 32 + i] for i in range(32)]
            e0 = 0.0
            for p in ps:
                e0 += p
            e1 = 0.0
            for p in ps:
                e1 += f32(p)
            sacc = 0.0
            for p in ps:
                sacc = f32(sacc + f32(p))
            t = list(ps)
            while len(t) > 1:
                t = [f32(t[i] + t[i + 1]) for i in range(0, len(t), 2)]
            for m, acc in enumerate((e0, e1, sacc, t[0])):
                p = h.f64_to_fp16_rn(64.0 * acc)
                n = h.f64_to_fp16_rn(-64.0 * acc)
                idx = s * 32 + o
                out[m][0][idx] = 0 if p & 0x8000 else p
                out[m][1][idx] = 0 if n & 0x8000 else n
    return out


def bdist_ulp(acc):
    v = abs(64.0 * acc)
    r = h.f64_to_fp16_rn(v)
    rv = h.fp16_to_f64(r)
    if rv <= v:
        lo, hi = r, r + 1
    else:
        lo, hi = r - 1, r
    lv, hv = h.fp16_to_f64(lo), h.fp16_to_f64(hi)
    return abs(v - (lv + hv) / 2.0) / (hv - lv)


def fnv_update(state, data):
    for b in data:
        state = ((state ^ b) * 16777619) & 0xFFFFFFFF
    return state


def pack_act(a):
    out = [0] * CELLS
    for s in range(32):
        for i in range(32):
            out[((s >> 1) * 64) + i * 2 + (s & 1)] = a[s * 32 + i]
    return out


def pack_wgt(w):
    out = [0] * CELLS
    for o in range(32):
        for i in range(32):
            out[((i >> 1) * 64) + o * 2 + (i & 1)] = w[o * 32 + i]
    return out


def main():
    cases = (RPC / "hmx_n1_cases.h").read_text(encoding="utf-8")
    exp = (RPC / "hmx_n1_expected.h").read_text(encoding="utf-8")
    A = parse_u16_matrix(cases, "hmx_n1_a")
    W = parse_u16_matrix(cases, "hmx_n1_w")
    mask = parse_mask(exp)
    digests = parse_digest_array(exp)
    check(len(A) == CONDITIONS and len(W) == CONDITIONS, "shapes_A_W")
    check(len(digests) == MODELS * CONDITIONS * 2, "digest_count_56")
    check(all(len(r) == 1024 for r in A + W), "matrix_width")
    # B6 diagonal: same 32-product multiset as C2 cell260 in 32 orders.
    orig_multiset = sorted(
        Fraction.from_float(f16(A[0][8 * 32 + i]) * f16(W[0][4 * 32 + i]))
        for i in range(32))
    for s in range(32):
        got = sorted(
            Fraction.from_float(f16(A[5][s * 32 + i]) * f16(W[5][s * 32 + i]))
            for i in range(32))
        check(got == orig_multiset, "B6_diag_same_multiset_s%d" % s)
    # B5: exactly one nonzero product per cell, at i=0.
    b5_ok = True
    for s in range(32):
        for o in range(32):
            nz = sum(1 for i in range(32)
                     if A[4][s * 32 + i] != 0 and W[4][o * 32 + i] != 0)
            if nz != 1:
                b5_ok = False
    check(b5_ok, "B5_one_product_per_cell")

    pred = [models(A[c], W[c]) for c in range(CONDITIONS)]
    check(pred[0][0] == pred[0][1], "M1_equals_M0_everywhere")
    # The C2 replay condition is the exact C2 expectation.
    sha_b1p = hashlib.sha256(b"".join(
        struct.pack("<H", v) for v in pred[0][0][0])).hexdigest()
    sha_b1n = hashlib.sha256(b"".join(
        struct.pack("<H", v) for v in pred[0][0][1])).hexdigest()
    check(sha_b1p == "f0d5969d7e978e828f75f088aba27b17e8a1de77577ec2ff547dc91badb8ee7e",
          "B1_M0_pos_equals_C2_exact_digest")
    check(sha_b1n == "3fcddb24e66920f21ff2818aea0f3003f344ac006b546047e3151e6bce1a3309",
          "B1_M0_neg_equals_C2_X_digest")

    # Recompute every digest independently and compare to the header array.
    di = 0
    for m in range(MODELS):
        for c in range(CONDITIONS):
            for half in range(2):
                d = hashlib.sha256(b"".join(
                    struct.pack("<H", v) for v in pred[c][m][half])).hexdigest()
                check(d == digests[di], "digest_match_m%d_c%d_h%d" % (m, c, half))
                di += 1

    # Compare the digest CSV.
    rows = list(csv.DictReader(
        open(EV / "expected-digests.csv", encoding="utf-8")))
    check(len(rows) == 56, "csv_digest_rows_56")
    for r in rows:
        mi = ["M0", "M1", "M2", "M3"].index(r["model"][:2])
        ci = int(r["condition"].split("_")[0][1]) - 1
        got = hashlib.sha256(b"".join(
            struct.pack("<H", v)
            for v in pred[ci][mi][0 if r["half"] == "pos" else 1])).hexdigest()
        check(got == r["sha256"], "csv_" + r["model"][:2] + "_" +
              r["condition"].split("_")[0] + "_" + r["half"])

    # Boundary mask and counts from the independent exact model.
    for c in range(CONDITIONS):
        bad = 0
        for s in range(32):
            for o in range(32):
                acc = 0.0
                for i in range(32):
                    acc += f16(A[c][s * 32 + i]) * f16(W[c][o * 32 + i])
                want = 1 if bdist_ulp(acc) <= 0.25 else 0
                got = mask[c][s * 32 + o]
                if got != want:
                    bad += 1
        check(bad == 0, "boundary_mask_c%d" % c)
    # Counts straight from the mask rows.
    bcounts = [sum(r) for r in mask]
    check(bcounts == [423, 576, 640, 1024, 0, 535, 512],
          "boundary_counts_expected")

    # FNV aggregate + final W tail expected constants from the registered contract.
    ha = 2166136261
    hw = 2166136261
    for c in range(CONDITIONS):
        ha = fnv_update(ha, struct.pack("<1024H", *pack_act(A[c])))
        hw = fnv_update(hw, struct.pack("<1024H", *pack_wgt(W[c])))
    check(ha == 0xB750A99E, "fnv_act_aggregate")
    check(hw == 0x4003881F, "fnv_wgt_aggregate")
    tailbytes = struct.pack("<1024H", *pack_wgt(W[6]))[-128:]
    tstate = 2166136261
    tstate = fnv_update(tstate, tailbytes)
    check(tstate == 0xA7B537C5, "fnv_wtail_last_condition")

    # Check the expected model differences on the pre-registered battery.
    def flat(m):
        return [pred[c][m][half][i] for c in range(CONDITIONS)
                for half in range(2) for i in range(CELLS)]
    f0 = flat(0)
    dm = [sum(1 for a, b in zip(flat(m), f0) if a != b) for m in range(MODELS)]
    check(dm == [0, 0, 61, 56], "model_mismatch_counts")
    print("n1_independent model_mismatch_vs_m0=%s boundary=%s" %
          (dm, bcounts))
    print("n1_independent_checks=%d fail=%d" %
          (CHECKS["n"], CHECKS["fail"]))
    if CHECKS["fail"]:
        print("n1_independent=FAIL")
        return 1
    print("n1_independent=PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
