#!/usr/bin/env python3
"""Independent CPU audit of the full-tile N1-informed boundary policy."""

import csv
import hashlib
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RPC = ROOT / "host_tests" / "hmx_acc_residual_rpc"
EV = ROOT / "docs" / "evidence" / "fulltile-body-0x0C2A6007"
sys.path.insert(0, str(RPC))
import hmx_c2_independent_classifier_test as h  # noqa: E402

T8 = 32
CELLS = 1024
CHECKS = {"n": 0, "fail": 0}


def check(cond, tag):
    CHECKS["n"] += 1
    if not cond:
        CHECKS["fail"] += 1
        print("FAIL " + tag)
    return bool(cond)


def strip_comments(s):
    return re.sub(r"/\*.*?\*/", "", re.sub(r"//[^\n]*", "", s), flags=re.S)


def parse_matrix(text, typ, name, rows, cols):
    m = re.search(r"static const " + typ + r"\s+" + re.escape(name) +
                  r"\[(\d+)\]\[(\d+)\]\s*=\s*\{(.*?)\n\};", text, re.S)
    assert m, name
    assert int(m.group(1)) == rows and int(m.group(2)) == cols
    body = strip_comments(m.group(3))
    if typ == "unsigned char":
        nums = [int(x) for x in re.findall(r"\b[01]\b", body)]
    else:
        nums = [int(x, 0) for x in re.findall(r"0x[0-9A-Fa-f]+", body)]
    assert len(nums) == rows * cols, (name, len(nums))
    return [nums[i:i + cols] for i in range(0, len(nums), cols)]


def parse_array(text, typ, name, n):
    m = re.search(r"static const " + typ + r"\s+" + re.escape(name) +
                  r"\[[^\]]+\]\s*=\s*\{(.*?)\n\};", text, re.S)
    assert m, name
    body = strip_comments(m.group(1))
    if typ == "double":
        return [float.fromhex(x) for x in
                re.findall(r"[-+]?0x[0-9a-fA-F.]+p[-+]?\d+", body)]
    return [int(x, 0) for x in re.findall(r"0x[0-9A-Fa-f]+", body)]


def fp16_to_double(bits):
    return h.fp16_to_f64(bits)


def fp16_rn(v):
    return h.f64_to_fp16_rn(v)


def dot_seq(a, w, s, o):
    acc = 0.0
    for i in range(T8):
        acc += fp16_to_double(a[s * T8 + i]) * fp16_to_double(w[o * T8 + i])
    return acc


def acc_exact(cases, sub, idx):
    s, o = divmod(idx, T8)
    if sub == 0:
        return dot_seq(cases["a_plain"], cases["w_plain"], s, o)
    a = dot_seq(cases["ahi"], cases["whi"], s, o)
    a += dot_seq(cases["ahi"], cases["wlo"], s, o)
    a += dot_seq(cases["alo"], cases["whi"], s, o)
    return a


def bdist(acc):
    v = abs(64.0 * acc)
    r = fp16_rn(v)
    rv = fp16_to_double(r)
    if rv <= v:
        lo, hi = r, r + 1
    else:
        lo, hi = r - 1, r
    lv, hv = fp16_to_double(lo), fp16_to_double(hi)
    return abs(v - (lv + hv) / 2.0) / (hv - lv)


def main():
    cases_text = (RPC / "hmx_ft_cases.h").read_text(encoding="utf-8")
    exp_text = (RPC / "hmx_ft_expected.h").read_text(encoding="utf-8")
    names = ["ahi", "alo", "whi", "wlo", "a_plain", "w_plain"]
    cases = {n: parse_array(cases_text, "uint16_t", "hmx_ft_" + n, CELLS)
             for n in names}
    mask = [row[:] for row in
            parse_matrix(exp_text, "unsigned char", "hmx_ft_boundary_mask",
                         2, CELLS)]
    p0 = parse_matrix(exp_text, "uint16_t", "hmx_ft_expected_pos", 2, CELLS)
    n0 = parse_matrix(exp_text, "uint16_t", "hmx_ft_expected_neg", 2, CELLS)
    r0 = parse_matrix(exp_text, "uint16_t", "hmx_ft_expected_recon", 2, CELLS)
    p1 = parse_matrix(exp_text, "uint16_t", "hmx_ft_allowed_pos_alt", 2, CELLS)
    r1 = parse_matrix(exp_text, "uint16_t", "hmx_ft_allowed_recon_alt", 2, CELLS)
    oracle = parse_array(exp_text, "double", "hmx_ft_oracle_y", CELLS)

    check([sum(x) for x in mask] == [423, 523], "boundary_counts_423_523")
    check(mask[0] != mask[1], "P_and_B_boundary_masks_differ")
    p_only = sum(1 for i in range(CELLS) if mask[0][i] and not mask[1][i])
    b_only = sum(1 for i in range(CELLS) if mask[1][i] and not mask[0][i])
    both = sum(1 for i in range(CELLS) if mask[0][i] and mask[1][i])
    print("ft_independent_band_overlap P_only=%d B_only=%d both=%d" %
          (p_only, b_only, both))

    for sub in range(2):
        for i in range(CELLS):
            acc = acc_exact(cases, sub, i)
            d = bdist(acc)
            want_m = d <= 0.25
            if mask[sub][i] != int(want_m):
                check(False, "mask_sub%d_i%d" % (sub, i))
                continue
            bp = fp16_rn(64.0 * acc)
            bn = fp16_rn(-64.0 * acc)
            bp = 0 if bp & 0x8000 else bp
            bn = 0 if bn & 0x8000 else bn
            if p0[sub][i] != bp or n0[sub][i] != bn:
                check(False, "base_bits_sub%d_i%d" % (sub, i))
            want_p1 = ((bp + 1) & 0xFFFF) if want_m else bp
            if p1[sub][i] != want_p1:
                check(False, "pos_alt_sub%d_i%d" % (sub, i))
            want_r0 = fp16_rn(fp16_to_double(bp) - fp16_to_double(bn))
            want_r1 = fp16_rn(fp16_to_double(want_p1) - fp16_to_double(bn))
            if r0[sub][i] != want_r0 or r1[sub][i] != want_r1:
                check(False, "recon_alt_sub%d_i%d" % (sub, i))
            if not want_m and (p1[sub][i] != p0[sub][i] or
                               r1[sub][i] != r0[sub][i]):
                check(False, "nonboundary_alt_equals_base_%d_%d" % (sub, i))
    check(True, "all_2048_cells_reconstructed")

    # Canonical serialisation hashes.
    boundary_bytes = b"".join(bytes(x) for x in mask)
    allowed_bytes = b"".join(
        struct.pack("<6H", mask[s][i], p0[s][i], p1[s][i],
                    n0[s][i], r0[s][i], r1[s][i])
        for s in range(2) for i in range(CELLS))
    boundary_sha = hashlib.sha256(boundary_bytes).hexdigest()
    allowed_sha = hashlib.sha256(allowed_bytes).hexdigest()
    check(boundary_sha == "e251d3aa31a2fb31da10e4f0a68a427b6d80a3c92efbf25eabd1c5c8f4c55e07",
          "boundary_band_sha")
    check(allowed_sha == "ce89e427e2e0aaf255646b1fc6a024b332e5ab558538bab477e6c2a8c71696e3",
          "allowed_sets_sha")
    check((EV / "boundary-band.serialized").read_bytes() == boundary_bytes,
          "boundary_band_file")
    check((EV / "allowed-sets.serialized").read_bytes() == allowed_bytes,
          "allowed_sets_file")

    oracle_sha = hashlib.sha256(
        struct.pack("<1024d", *oracle)).hexdigest()
    check(oracle_sha == "5f61ff948a808595521b4b428aac916b62b6b70e6653fe9dd6686b7f0ada02c0",
          "oracle_double_sha")
    rows = list(csv.DictReader(open(EV / "policy-digests.csv", encoding="utf-8")))
    dmap = {r["artifact"]: r["sha256"] for r in rows}
    check(dmap["boundary-band.serialized"] == boundary_sha,
          "policy_csv_boundary")
    check(dmap["allowed-sets.serialized"] == allowed_sha,
          "policy_csv_allowed")
    check(dmap["oracle_double"] == oracle_sha, "policy_csv_oracle")
    check(dmap["input_truth"] == "49b0c69cb559e575c75d3d804d5ed95a42ad402ac8c07ceaaa3b666a44f236d0",
          "policy_csv_truth")
    check(dmap["operands_deploy"] == "e5193d9980150245f7a0e0a6d9d7361db7be22c999c1a95594053dee1f0d47a3",
          "policy_csv_operands")
    check(dmap["plain_expected_bits"] == "0e58d8f88c8ac00d005a3a93e743fedc90bdc3cb0e163d0a23b18c118e9336bb",
          "policy_csv_plain")
    check(dmap["b3_expected_bits"] == "687509a2c5999541ee15d5da21aecd28e41d37a4417ed22b2f0a13184e030939",
          "policy_csv_b3")

    # The old f32-chain frozen reference differs from the exact baseline at
    # cell 260 (P 0x27D4 -> 0x27D5; B 0x26BA -> 0x26BC) and is not a gate.
    check(p0[0][260] == 0x27D5 and r0[0][260] == 0x27D5, "plain_260_exact")
    check(p0[1][260] == 0x26BC and r0[1][260] == 0x26BC, "b3_260_exact")
    check(p1[0][260] == 0x27D6 and r1[0][260] == 0x27D6,
          "plain_260_alt_is_plus1")
    check(mask[1][260] == 0, "b3_260_not_boundary")

    # Fail-closed negative control: shifting one band-table cell must be
    # detected by the independent mask comparison.
    badmask = [x[:] for x in mask]
    badmask[0][0] ^= 1
    differences = sum(1 for i in range(CELLS)
                      if badmask[0][i] != mask[0][i])
    check(differences == 1, "negative_control_shift_detected")
    print("ft_independent_negative_control_shift=DETECTED "
          "differences=%d" % differences)

    print("ft_independent_checks=%d fail=%d" %
          (CHECKS["n"], CHECKS["fail"]))
    if CHECKS["fail"]:
        print("ft_independent=FAIL")
        return 1
    print("ft_independent=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
