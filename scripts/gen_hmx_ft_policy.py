#!/usr/bin/env python3
"""Generate the N1 rev3-informed full-tile boundary/allowed-set policy.

CPU-only.  The only inputs are the frozen B3+R2 CPU-simulator dump
(build/hmx_b3_r2_registered_arrays.txt) and the frozen digest constants in
docs/hmx-v81-b3-r2-full-tile-prereg.md section 6.4.  No device value is used.

The generated arrays are the N1-informed policy layer on top of the CPU
prereg.  The old f32-chain out_recon arrays remain frozen provenance and are
not modified: after N1 rev3 the bit gate is a per-cell allowed set built from
the exact-double sequential accumulator (P: one packet, B: 3 packets).
"""

import csv
import hashlib
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RPC = ROOT / "host_tests" / "hmx_acc_residual_rpc"
EVID = ROOT / "docs" / "evidence" / "fulltile-body-0x0C2A6007"
DUMP = ROOT / "build" / "hmx_b3_r2_registered_arrays.txt"

sys.path.insert(0, str(RPC))
import hmx_c2_independent_classifier_test as c2  # noqa: E402

T8 = 32
CELLS = 1024
SUBCASES = 2
NAMES = ["P", "B"]
COND_NAMES = ["Plain", "B3"]


def f16v(bits):
    return c2.fp16_to_f64(bits)


def fp16_rn(value):
    return c2.f64_to_fp16_rn(value)


def load():
    sections, _ = c2.read_dump(str(DUMP))
    raw = sections["operands_deploy"]
    assert len(raw) == 6 * CELLS * 2
    words = list(struct.unpack("<6144H", raw))
    vals = {}
    for k, name in enumerate(
            ["ahi", "alo", "whi", "wlo", "a_plain", "w_plain"]):
        vals[name] = words[k * CELLS:(k + 1) * CELLS]
    return sections, vals


def dot_sequential(a, w, s, o):
    """Binary64 left-to-right sum matching exec_mma_packet's dot_exact."""
    acc = 0.0
    for i in range(T8):
        acc += f16v(a[s * T8 + i]) * f16v(w[o * T8 + i])
    return acc


def acc_exact(vals, sub, cell):
    s, o = divmod(cell, T8)
    if sub == 0:
        return dot_sequential(vals["a_plain"], vals["w_plain"], s, o)
    acc = dot_sequential(vals["ahi"], vals["whi"], s, o)
    acc += dot_sequential(vals["ahi"], vals["wlo"], s, o)
    acc += dot_sequential(vals["alo"], vals["whi"], s, o)
    return acc


def bdist_ulp(acc):
    """N1 boundary distance in local ULP from the RN16 midpoint."""
    v = abs(64.0 * acc)
    r = fp16_rn(v)
    rv = f16v(r)
    if rv <= v:
        lo, hi = r, r + 1
    else:
        lo, hi = r - 1, r
    lv, hv = f16v(lo), f16v(hi)
    return abs(v - (lv + hv) / 2.0) / (hv - lv)


def clamped_rn(acc):
    p = fp16_rn(64.0 * acc)
    n = fp16_rn(-64.0 * acc)
    return (0 if (p & 0x8000) else p, 0 if (n & 0x8000) else n)


def rn_sub(p, n):
    return fp16_rn(f16v(p) - f16v(n))


def expect_header_error(msg):
    raise SystemExit("hmx_ft_generator=FAIL: " + msg)


def fmt_u16_array(name, rows, per=16):
    assert len(rows) == SUBCASES and all(len(r) == CELLS for r in rows)
    out = ["static const uint16_t %s[%d][%d] = {" % (name, SUBCASES, CELLS)]
    for r in rows:
        out.append("  {")
        for i in range(0, CELLS, per):
            out.append("    " + ", ".join("0x%04Xu" % x for x in r[i:i + per]) + ",")
        out.append("  },")
    out.append("};")
    return out


def fmt_mask(name, rows, per=32):
    out = ["static const unsigned char %s[%d][%d] = {" % (name, SUBCASES, CELLS)]
    for r in rows:
        out.append("  {")
        for i in range(0, CELLS, per):
            out.append("    " + ", ".join(str(x) for x in r[i:i + per]) + ",")
        out.append("  },")
    out.append("};")
    return out


def fmt_double_array(name, vals):
    out = ["static const double %s[%d] = {" % (name, CELLS)]
    for i in range(0, CELLS, 8):
        out.append("  " + ", ".join(float.hex(v) for v in vals[i:i + 8]) + ",")
    out.append("};")
    return out


def main():
    sections, v = load()
    # Re-derive the six frozen digests from the frozen serialisation.
    def sha(x):
        return hashlib.sha256(x).hexdigest()
    assert sha(sections["input_truth_x_then_w_f64le"]) == (
        "49b0c69cb559e575c75d3d804d5ed95a42ad402ac8c07ceaaa3b666a44f236d0")
    assert sha(sections["operands_deploy"]) == (
        "e5193d9980150245f7a0e0a6d9d7361db7be22c999c1a95594053dee1f0d47a3")
    assert sha(sections["plain_expected_bits"]) == (
        "0e58d8f88c8ac00d005a3a93e743fedc90bdc3cb0e163d0a23b18c118e9336bb")
    assert sha(sections["b3_expected_bits"]) == (
        "687509a2c5999541ee15d5da21aecd28e41d37a4417ed22b2f0a13184e030939")
    truth = sections["input_truth_x_then_w_f64le"]
    truth_vals = struct.unpack("<2048d", truth)
    x, w = truth_vals[:CELLS], truth_vals[CELLS:]
    oracle = []
    for s in range(T8):
        for o in range(T8):
            acc = 0.0
            for i in range(T8):
                acc += x[s * T8 + i] * w[o * T8 + i]
            oracle.append(acc)
    assert sha(struct.pack("<1024d", *oracle)) == (
        "5f61ff948a808595521b4b428aac916b62b6b70e6653fe9dd6686b7f0ada02c0")
    assert sha(sections["operands_deploy"]) == (
        "e5193d9980150245f7a0e0a6d9d7361db7be22c999c1a95594053dee1f0d47a3")

    p0 = [[0] * CELLS for _ in range(SUBCASES)]
    p1 = [[0] * CELLS for _ in range(SUBCASES)]
    n0 = [[0] * CELLS for _ in range(SUBCASES)]
    r0 = [[0] * CELLS for _ in range(SUBCASES)]
    r1 = [[0] * CELLS for _ in range(SUBCASES)]
    mask = [[0] * CELLS for _ in range(SUBCASES)]
    dist = [[0.0] * CELLS for _ in range(SUBCASES)]

    for sub in range(SUBCASES):
        for idx in range(CELLS):
            acc = acc_exact(v, sub, idx)
            d = bdist_ulp(acc)
            m = d <= 0.25
            dist[sub][idx] = d
            mask[sub][idx] = 1 if m else 0
            bp, bn = clamped_rn(acc)
            p0[sub][idx], n0[sub][idx] = bp, bn
            pa = ((bp + 1) & 0xFFFF) if m else bp
            p1[sub][idx] = pa
            r0[sub][idx] = rn_sub(bp, bn)
            r1[sub][idx] = rn_sub(pa, bn)
            if pa >= 0x7C00:
                expect_header_error("candidate overflow sub=%d idx=%d" % (sub, idx))

    # Canonical serialisations (little-endian, no newline).
    boundary_bytes = b"".join(bytes(mask[s]) for s in range(SUBCASES))
    allowed_bytes = b"".join(
        struct.pack("<6H", mask[s][i], p0[s][i], p1[s][i],
                    n0[s][i], r0[s][i], r1[s][i])
        for s in range(SUBCASES) for i in range(CELLS))
    boundary_sha = sha(boundary_bytes)
    allowed_sha = sha(allowed_bytes)
    counts = [sum(mask[s]) for s in range(SUBCASES)]
    if counts != [423, 523]:
        expect_header_error("unexpected boundary counts %r" % (counts,))

    # Public, human-readable CSVs.
    EVID.mkdir(parents=True, exist_ok=True)
    (EVID / "boundary-band.serialized").write_bytes(boundary_bytes)
    (EVID / "allowed-sets.serialized").write_bytes(allowed_bytes)
    with open(EVID / "boundary-band.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["subcase", "decoded_cell", "s", "o", "d_ulp"])
        for sub in range(SUBCASES):
            for i in range(CELLS):
                if mask[sub][i]:
                    wr.writerow([NAMES[sub], i, i // 32, i % 32,
                                 "%.17g" % dist[sub][i]])
    with open(EVID / "allowed-sets.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["subcase", "decoded_cell", "mask", "p0", "p1",
                     "n0", "r0", "r1"])
        for sub in range(SUBCASES):
            for i in range(CELLS):
                wr.writerow([NAMES[sub], i, mask[sub][i],
                             "0x%04X" % p0[sub][i], "0x%04X" % p1[sub][i],
                             "0x%04X" % n0[sub][i], "0x%04X" % r0[sub][i],
                             "0x%04X" % r1[sub][i]])
    with open(EVID / "policy-digests.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["artifact", "sha256"])
        for name, raw in [
                ("input_truth", sections["input_truth_x_then_w_f64le"]),
                ("oracle_double", struct.pack("<1024d", *oracle)),
                ("operands_deploy", sections["operands_deploy"]),
                ("plain_expected_bits", sections["plain_expected_bits"]),
                ("b3_expected_bits", sections["b3_expected_bits"]),
                ("boundary-band.serialized", boundary_bytes),
                ("allowed-sets.serialized", allowed_bytes)]:
            wr.writerow([name, sha(raw)])

    cases = [
        "/* Generated by scripts/gen_hmx_ft_policy.py. Frozen B3+R2 operands. */",
        "/* Source: build/hmx_b3_r2_registered_arrays.txt operands_deploy. */",
        "/* Decoded order: ahi[s*32+i], alo[..], whi[o*32+i], wlo[..], plain. */",
        "/* Do not edit by hand. No device value is used in this file. */",
        "#ifndef HEXATRAIN_HMX_FT_CASES_H",
        "#define HEXATRAIN_HMX_FT_CASES_H",
        "",
        "#define HMX_FT_CASE_CELLS 1024",
    ]
    for nm, arrname in [("ahi", "hmx_ft_ahi"), ("alo", "hmx_ft_alo"),
                        ("whi", "hmx_ft_whi"), ("wlo", "hmx_ft_wlo"),
                        ("a_plain", "hmx_ft_a_plain"),
                        ("w_plain", "hmx_ft_w_plain")]:
        a = v[nm]
        cases.append("static const uint16_t %s[HMX_FT_CASE_CELLS] = {" % arrname)
        for i in range(0, CELLS, 16):
            cases.append("  " + ", ".join("0x%04Xu" % x for x in a[i:i + 16]) + ",")
        cases.append("};")
    cases.append("")
    cases.append("#endif")
    (RPC / "hmx_ft_cases.h").write_text("\n".join(cases) + "\n", encoding="utf-8")

    exp = [
        "/* Generated by scripts/gen_hmx_ft_policy.py. Do not edit. */",
        "#ifndef HEXATRAIN_HMX_FT_EXPECTED_H",
        "#define HEXATRAIN_HMX_FT_EXPECTED_H",
        "",
        "#define HMX_FT_EXPECT_SUBCASES 2",
        "#define HMX_FT_EXPECT_CELLS 1024",
        "#define HMX_FT_BOUNDARY_COUNT_P 423",
        "#define HMX_FT_BOUNDARY_COUNT_B 523",
        '#define HMX_FT_BOUNDARY_BAND_SHA "%s"' % boundary_sha,
        '#define HMX_FT_ALLOWED_SETS_SHA "%s"' % allowed_sha,
        '#define HMX_FT_ORACLE_SHA "%s"' % sha(struct.pack("<1024d", *oracle)),
        "",
    ]
    exp += fmt_mask("hmx_ft_boundary_mask", mask)
    exp += fmt_u16_array("hmx_ft_expected_pos", p0)
    exp += fmt_u16_array("hmx_ft_expected_neg", n0)
    exp += fmt_u16_array("hmx_ft_expected_recon", r0)
    exp += fmt_u16_array("hmx_ft_allowed_pos_alt", p1)
    exp += fmt_u16_array("hmx_ft_allowed_recon_alt", r1)
    exp += fmt_double_array("hmx_ft_oracle_y", oracle)
    exp += ["", "#endif"]
    (RPC / "hmx_ft_expected.h").write_text("\n".join(exp) + "\n", encoding="utf-8")

    print("hmx_ft_generator boundary_counts=%r" % (counts,))
    print("hmx_ft_boundary_band_sha=%s" % boundary_sha)
    print("hmx_ft_allowed_sets_sha=%s" % allowed_sha)
    print("hmx_ft_oracle_sha=%s" % sha(struct.pack("<1024d", *oracle)))
    print("hmx_ft_generator=PASS")
    # Realshape stage-1 extension: S1-S3 fixtures/policy live in the
    # companion generator, which imports this file's frozen helpers.
    from gen_hmx_rs_policy import main as gen_hmx_rs_main
    return gen_hmx_rs_main()


if __name__ == "__main__":
    raise SystemExit(main())
