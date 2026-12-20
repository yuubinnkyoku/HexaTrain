#!/usr/bin/env python3
"""Generate the realshape (Mode 50) B3+R2 policy from frozen CPU data.

S0 is the rev2 32x32 fixture and is required to be byte-identical to the
rev2 policy. S1 is a 64x64x64 deterministic xorshift64 fixture using the
same seed and value range as the original fixture (no anchors). S2/S3 are
the 32x32 transposed deliveries derived from the frozen input truth.
"""

import csv
import hashlib
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RPC = ROOT / "host_tests" / "hmx_acc_residual_rpc"
EVID = ROOT / "docs" / "evidence" / "realshape-body-0x0C2A6008"
DUMP = ROOT / "build" / "hmx_b3_r2_registered_arrays.txt"
OLD_EVID = ROOT / "docs" / "evidence" / "fulltile-body-0x0C2A6007"
MASK64 = (1 << 64) - 1
SEED = 0xE3C0117E5EEDF00D

sys.path.insert(0, str(RPC))
sys.path.insert(0, str(ROOT / "scripts"))
import hmx_c2_independent_classifier_test as c2  # noqa: E402
import gen_hmx_ft_policy as gft  # noqa: E402


def sha(b):
    return hashlib.sha256(b).hexdigest()


def f16v(b):
    return c2.fp16_to_f64(b)


def fp16_rn(v):
    return c2.f64_to_fp16_rn(v)


def f32(v):
    return struct.unpack("<f", struct.pack("<f", v))[0]


def split_hi_lo(values):
    hi = [fp16_rn(v) for v in values]
    lo = [fp16_rn(f32(f32(v) - f32(f16v(b)))) for v, b in zip(values, hi)]
    return hi, lo


def rng_values(count):
    """Same xorshift64/range as rev2 truth: W first, then X, 4*u-2."""
    state = SEED
    w, x = [], []
    for _ in range(count):
        state ^= (state << 13) & MASK64
        state ^= state >> 7
        state ^= (state << 17) & MASK64
        state &= MASK64
        w.append(4.0 * ((state >> 11) / 9007199254740992.0) - 2.0)
        state ^= (state << 13) & MASK64
        state ^= state >> 7
        state ^= (state << 17) & MASK64
        state &= MASK64
        x.append(4.0 * ((state >> 11) / 9007199254740992.0) - 2.0)
    return x, w


def trans(a, n=32):
    return [a[s * n + i] for i in range(n) for s in range(n)]


def acc_plain32(a, b, s, o):
    acc = 0.0
    for i in range(32):
        acc += f16v(a[s * 32 + i]) * f16v(b[o * 32 + i])
    return acc


def acc_b3_32(a_hi, a_lo, b_hi, b_lo, s, o):
    acc = 0.0
    for a, b in ((a_hi, b_hi), (a_hi, b_lo), (a_lo, b_hi)):
        acc += acc_plain32(a, b, s, o)
    return acc


def acc_plain64(a, b, s, o):
    acc = 0.0
    for i in range(64):
        acc += f16v(a[s * 64 + i]) * f16v(b[o * 64 + i])
    return acc


def acc_b3_64(a_hi, a_lo, b_hi, b_lo, s, o):
    acc = 0.0
    for k in range(2):
        for a, b in ((a_hi, b_hi), (a_hi, b_lo), (a_lo, b_hi)):
            for i in range(k * 32, k * 32 + 32):
                acc += f16v(a[s * 64 + i]) * f16v(b[o * 64 + i])
    return acc


def oracle_dot(a, b, n, s, o):
    """Explicit left-to-right binary64 dot (no Python 3.12 compensated sum)."""
    acc = 0.0
    for k in range(n):
        acc += a[s * n + k] * b[o * n + k]
    return acc


def classify_acc(acc):
    d = gft.bdist_ulp(acc)
    m = d <= 0.25
    bp, bn = gft.clamped_rn(acc)
    pa = ((bp + 1) & 0xFFFF) if m else bp
    r0 = gft.rn_sub(bp, bn)
    r1 = gft.rn_sub(pa, bn)
    if pa >= 0x7C00:
        raise SystemExit("rs candidate overflow")
    return m, bp, pa, bn, r0, r1, d


def main():
    sections, old = gft.load()
    truth_raw = sections["input_truth_x_then_w_f64le"]
    truth = list(struct.unpack("<2048d", truth_raw))
    x0, w0 = truth[:1024], truth[1024:]
    old_boundary = (OLD_EVID / "boundary-band.serialized").read_bytes()
    old_allowed = (OLD_EVID / "allowed-sets.serialized").read_bytes()
    old_oracle = struct.pack("<1024d", *struct.unpack("<1024d",
        (OLD_EVID / "oracle-double.serialized").read_bytes())) \
        if (OLD_EVID / "oracle-double.serialized").exists() else None
    assert sha(old_boundary) == "e251d3aa31a2fb31da10e4f0a68a427b6d80a3c92efbf25eabd1c5c8f4c55e07"
    assert sha(old_allowed) == "ce89e427e2e0aaf255646b1fc6a024b332e5ab558538bab477e6c2a8c71696e3"

    cells = [1024, 4096, 1024, 1024]
    bases = [0, 6144, 30720, 36864]
    policy_bases = [0, 2048, 10240, 12288, 14336]
    names = ["S0", "S1", "S2", "S3"]
    all_mask = []
    all_p0 = []
    all_p1 = []
    all_n0 = []
    all_r0 = []
    all_r1 = []
    all_d = []
    all_oracle = []
    sub_counts = []

    # S1 truth: same PRNG/range; generate w then x per step (as in C).
    s1x, s1w = rng_values(4096)
    s1xh, s1xl = split_hi_lo(s1x)
    s1wh, s1wl = split_hi_lo(s1w)

    # S2: dY = X truth, W = W truth; weight delivery is transposed.
    s2dy, s2dw = x0, w0
    s2dhy, s2dly = split_hi_lo(s2dy)
    s2dwh, s2dwl = split_hi_lo(s2dw)
    s2_ahi = s2dhy
    s2_alo = s2dly
    s2_whi = trans(s2dwh)
    s2_wlo = trans(s2dwl)
    s2_wt = trans(s2dw)
    s2_oracle = [oracle_dot(s2dy, s2_wt, 32, s, i)
                 for s in range(32) for i in range(32)]

    # S3: X = X truth, dY = W truth; both deliveries transposed.
    s3x, s3dy = x0, w0
    s3xh, s3xl = split_hi_lo(s3x)
    s3dhy, s3dly = split_hi_lo(s3dy)
    s3_ahi = trans(s3dhy)
    s3_alo = trans(s3dly)
    s3_whi = trans(s3xh)
    s3_wlo = trans(s3xl)
    s3_tdy = trans(s3dy)
    s3_tx = trans(s3x)
    s3_oracle = [oracle_dot(s3_tdy, s3_tx, 32, o, i)
                 for o in range(32) for i in range(32)]
    s1_oracle = [oracle_dot(s1x, s1w, 64, s, o)
                 for s in range(64) for o in range(64)]
    s0_oracle = [oracle_dot(x0, w0, 32, s, o)
                 for s in range(32) for o in range(32)]
    assert sha(struct.pack("<1024d", *s0_oracle)) == (
        "5f61ff948a808595521b4b428aac916b62b6b70e6653fe9dd6686b7f0ada02c0")
    if old_oracle is not None:
        assert old_oracle == struct.pack("<1024d", *s0_oracle)

    # For each sub, variant 0 = plain (high only), variant 1 = B3.
    subs = [
        dict(cells=1024, acc=[None]*1024, oracle=s0_oracle),
        dict(cells=4096, acc=[None]*4096, oracle=s1_oracle),
        dict(cells=1024, acc=[None]*1024, oracle=s2_oracle),
        dict(cells=1024, acc=[None]*1024, oracle=s3_oracle),
    ]
    # S0 uses the frozen operands and the original acc_exact ordering.
    s0v = []
    for k in range(2):
        arr = []
        for idx in range(1024):
            arr.append(gft.acc_exact(old, k, idx))
        s0v.append(arr)
    subs[0]["acc"] = s0v[0]
    # S1
    for idx in range(4096):
        s, o = divmod(idx, 64)
        subs[1]["acc"][idx] = acc_plain64(s1xh, s1wh, s, o)
    for idx in range(1024):
        s, o = divmod(idx, 32)
        subs[2]["acc"][idx] = acc_plain32(s2_ahi, s2_whi, s, o)
        subs[3]["acc"][idx] = acc_plain32(s3_ahi, s3_whi, s, o)

    s0_b3 = []
    for idx in range(1024):
        s, o = divmod(idx, 32)
        s0_b3.append(gft.acc_exact(old, 1, idx))
    s1_b3 = []
    for idx in range(4096):
        s, o = divmod(idx, 64)
        s1_b3.append(acc_b3_64(s1xh, s1xl, s1wh, s1wl, s, o))
    s2_b3 = []
    for idx in range(1024):
        s, o = divmod(idx, 32)
        s2_b3.append(acc_b3_32(s2_ahi, s2_alo, s2_whi, s2_wlo, s, o))
    s3_b3 = []
    for idx in range(1024):
        s, o = divmod(idx, 32)
        s3_b3.append(acc_b3_32(s3_ahi, s3_alo, s3_whi, s3_wlo, s, o))

    variant_accs = [
        [s0v[0], s0_b3],
        [subs[1]["acc"], s1_b3],
        [subs[2]["acc"], s2_b3],
        [subs[3]["acc"], s3_b3],
    ]
    for si in range(4):
        ncell = cells[si]
        sc = 0
        for vi in range(2):
            mask = [0] * ncell
            p0 = [0] * ncell
            p1 = [0] * ncell
            n0 = [0] * ncell
            r0 = [0] * ncell
            r1 = [0] * ncell
            dd = [0.0] * ncell
            for idx in range(ncell):
                m, bp, pa, bn, rr0, rr1, d = classify_acc(
                    variant_accs[si][vi][idx])
                mask[idx] = int(m)
                p0[idx], p1[idx], n0[idx], r0[idx], r1[idx] = bp, pa, bn, rr0, rr1
                dd[idx] = d
            sc += sum(mask)
            all_mask.extend(mask)
            all_p0.extend(p0)
            all_p1.extend(p1)
            all_n0.extend(n0)
            all_r0.extend(r0)
            all_r1.extend(r1)
            all_d.extend(dd)
            all_oracle.extend(subs[si]["oracle"])
        sub_counts.append(sc)

    # Assert S0 begins with the exact rev2 bytes.
    assert bytes(all_mask[:2048]) == old_boundary, "S0 boundary differs from rev2"
    s0_allowed = b"".join(
        struct.pack("<6H", all_mask[i], all_p0[i], all_p1[i],
                    all_n0[i], all_r0[i], all_r1[i])
        for i in range(2048))
    assert s0_allowed == old_allowed, "S0 allowed differs from rev2"

    boundary_bytes = bytes(all_mask)
    allowed_bytes = b"".join(
        struct.pack("<6H", all_mask[i], all_p0[i], all_p1[i],
                    all_n0[i], all_r0[i], all_r1[i])
        for i in range(len(all_mask)))
    oracle_bytes = struct.pack("<%dd" % len(all_oracle), *all_oracle)
    boundary_sha = sha(boundary_bytes)
    allowed_sha = sha(allowed_bytes)
    oracle_sha = sha(oracle_bytes)

    EVID.mkdir(parents=True, exist_ok=True)
    (EVID / "boundary-band.serialized").write_bytes(boundary_bytes)
    (EVID / "allowed-sets.serialized").write_bytes(allowed_bytes)
    (EVID / "oracle-double.serialized").write_bytes(oracle_bytes)
    # per-sub digests in a reproducible csv, plus inherited row hashes
    with open(EVID / "policy-digests.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["artifact", "sha256"])
        wr.writerow(["input_truth", sha(sections["input_truth_x_then_w_f64le"])])
        wr.writerow(["oracle_double_s0", sha(struct.pack("<1024d", *s0_oracle))])
        wr.writerow(["operands_deploy", sha(sections["operands_deploy"])])
        wr.writerow(["plain_expected_bits", sha(sections["plain_expected_bits"])])
        wr.writerow(["b3_expected_bits", sha(sections["b3_expected_bits"])])
        wr.writerow(["boundary-band.s0", sha(bytes(all_mask[:2048]))])
        wr.writerow(["allowed-sets.s0", sha(s0_allowed)])
        wr.writerow(["boundary-band.serialized", boundary_sha])
        wr.writerow(["allowed-sets.serialized", allowed_sha])
        wr.writerow(["oracle-double.serialized", oracle_sha])
        for i in range(4):
            a = policy_bases[i]
            sub_b = boundary_bytes[a:a + 2 * cells[i]]
            # Build per sub digest from the flat arrays (variant 0 then 1).
            sub_allow = b"".join(struct.pack(
                "<6H", all_mask[a + j], all_p0[a + j], all_p1[a + j],
                all_n0[a + j], all_r0[a + j], all_r1[a + j])
                for j in range(2 * cells[i]))
            wr.writerow(["boundary-band.%s" % names[i], sha(sub_b)])
            wr.writerow(["allowed-sets.%s" % names[i], sha(sub_allow)])
    with open(EVID / "boundary-band.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["subcase", "variant", "decoded_cell", "s", "o", "d_ulp"])
        for si in range(4):
            ncell = cells[si]
            n = 64 if si == 1 else 32
            for vi in range(2):
                for i in range(ncell):
                    off = policy_bases[si] + vi * ncell + i
                    if all_mask[off]:
                        wr.writerow([names[si], "plain" if vi == 0 else "b3",
                                     i, i // n, i % n, "%.17g" % all_d[off]])
    with open(EVID / "allowed-sets.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["subcase", "variant", "decoded_cell", "mask", "p0",
                     "p1", "n0", "r0", "r1"])
        for si in range(4):
            ncell = cells[si]
            for vi in range(2):
                for i in range(ncell):
                    off = policy_bases[si] + vi * ncell + i
                    wr.writerow([names[si], "plain" if vi == 0 else "b3",
                                 i, all_mask[off],
                                 "0x%04X" % all_p0[off],
                                 "0x%04X" % all_p1[off],
                                 "0x%04X" % all_n0[off],
                                 "0x%04X" % all_r0[off],
                                 "0x%04X" % all_r1[off]])

    # Arrays.
    def fmt_u16(name, arr, per=16):
        lines = ["static const uint16_t %s[HMX_RS_POLICY_SLOTS] = {" % name]
        for i in range(0, len(arr), per):
            lines.append("  " + ", ".join("0x%04Xu" % x for x in arr[i:i + per]) + ",")
        lines.append("};")
        return lines

    def fmt_mask(name, arr, per=32):
        lines = ["static const unsigned char %s[HMX_RS_POLICY_SLOTS] = {" % name]
        for i in range(0, len(arr), per):
            lines.append("  " + ", ".join(str(x) for x in arr[i:i + per]) + ",")
        lines.append("};")
        return lines

    def fmt_double(name, arr):
        lines = ["static const double %s[HMX_RS_POLICY_SLOTS] = {" % name]
        for i in range(0, len(arr), 4):
            lines.append("  " + ", ".join(float.hex(x) for x in arr[i:i + 4]) + ",")
        lines.append("};")
        return lines

    exp = [
        "/* Generated by scripts/gen_hmx_rs_policy.py. Do not edit. */",
        "#ifndef HEXATRAIN_HMX_RS_EXPECTED_H",
        "#define HEXATRAIN_HMX_RS_EXPECTED_H",
        "",
        "#define HMX_RS_TOTAL_SLOTS 43008",
        "#define HMX_RS_POLICY_SLOTS 14336",
        "#define HMX_RS_BOUNDARY_COUNT_S0 %d" % sub_counts[0],
        "#define HMX_RS_BOUNDARY_COUNT_S1 %d" % sub_counts[1],
        "#define HMX_RS_BOUNDARY_COUNT_S2 %d" % sub_counts[2],
        "#define HMX_RS_BOUNDARY_COUNT_S3 %d" % sub_counts[3],
        '#define HMX_RS_BOUNDARY_BAND_SHA "%s"' % boundary_sha,
        '#define HMX_RS_ALLOWED_SETS_SHA "%s"' % allowed_sha,
        '#define HMX_RS_ORACLE_SHA "%s"' % oracle_sha,
        "",
    ]
    exp += fmt_mask("hmx_rs_boundary_mask", all_mask)
    exp += fmt_u16("hmx_rs_expected_pos", all_p0)
    exp += fmt_u16("hmx_rs_expected_neg", all_n0)
    exp += fmt_u16("hmx_rs_expected_recon", all_r0)
    exp += fmt_u16("hmx_rs_allowed_pos_alt", all_p1)
    exp += fmt_u16("hmx_rs_allowed_recon_alt", all_r1)
    exp += fmt_double("hmx_rs_oracle_y", all_oracle)
    exp += ["", "#endif"]
    (RPC / "hmx_rs_expected.h").write_text("\n".join(exp) + "\n", encoding="utf-8")

    cases = [
        "/* Generated by scripts/gen_hmx_rs_policy.py. Do not edit. */",
        "#ifndef HEXATRAIN_HMX_RS_CASES_H",
        "#define HEXATRAIN_HMX_RS_CASES_H",
        "",
        "#define HMX_RS_S0_CELLS 1024",
        "#define HMX_RS_S1_CELLS 4096",
        "#define HMX_RS_S2_CELLS 1024",
        "#define HMX_RS_S3_CELLS 1024",
        "",
    ]
    for nm, arr in [
            ("hmx_rs_s1_ahi", s1xh), ("hmx_rs_s1_alo", s1xl),
            ("hmx_rs_s1_whi", s1wh), ("hmx_rs_s1_wlo", s1wl),
            ("hmx_rs_s2_ahi", s2_ahi), ("hmx_rs_s2_alo", s2_alo),
            ("hmx_rs_s2_whi", s2_whi), ("hmx_rs_s2_wlo", s2_wlo),
            ("hmx_rs_s3_ahi", s3_ahi), ("hmx_rs_s3_alo", s3_alo),
            ("hmx_rs_s3_whi", s3_whi), ("hmx_rs_s3_wlo", s3_wlo)]:
        cases.append("static const uint16_t %s[%d] = {" %
                     (nm, len(arr)))
        for i in range(0, len(arr), 16):
            cases.append("  " + ", ".join("0x%04Xu" % x for x in arr[i:i + 16]) + ",")
        cases.append("};")
    cases += ["", "#endif"]
    (RPC / "hmx_rs_cases.h").write_text("\n".join(cases) + "\n", encoding="utf-8")

    # Add the two generated-header hashes after writing them.
    rows = list(csv.DictReader(open(EVID / "policy-digests.csv",
                                    encoding="utf-8", newline="")))
    rows.append({"artifact": "hmx_rs_cases.h",
                 "sha256": sha((RPC / "hmx_rs_cases.h").read_bytes())})
    rows.append({"artifact": "hmx_rs_expected.h",
                 "sha256": sha((RPC / "hmx_rs_expected.h").read_bytes())})
    with open(EVID / "policy-digests.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["artifact", "sha256"])
        wr.writeheader()
        wr.writerows(rows)
    for path in ("hmx_rs_cases.h", "hmx_rs_expected.h"):
        h = sha((RPC / path).read_bytes())
        print("rs_%s_sha=%s" % (path, h))

    print("hmx_rs_boundary_counts=%r" % (sub_counts,))
    print("hmx_rs_boundary_band_sha=%s" % boundary_sha)
    print("hmx_rs_allowed_sets_sha=%s" % allowed_sha)
    print("hmx_rs_oracle_sha=%s" % oracle_sha)
    print("hmx_rs_generator=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
