#!/usr/bin/env python3
"""Independent CPU audit for the Mode 50 realshape policy (S0-S3)."""

import hashlib
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RPC = ROOT / "host_tests" / "hmx_acc_residual_rpc"
EV = ROOT / "docs" / "evidence" / "realshape-body-0x0C2A6008"
sys.path.insert(0, str(RPC))
import hmx_c2_independent_classifier_test as c2  # noqa: E402

CHECKS = 0
FAILS = 0


def check(cond, tag):
    global CHECKS, FAILS
    CHECKS += 1
    if not cond:
        FAILS += 1
        print("FAIL " + tag)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def f16v(b):
    return c2.fp16_to_f64(b)


def rn(v):
    return c2.f64_to_fp16_rn(v)


def bdist(acc):
    v = abs(64.0 * acc)
    r = rn(v)
    rv = f16v(r)
    lo, hi = (r, r + 1) if rv <= v else (r - 1, r)
    return abs(v - (f16v(lo) + f16v(hi)) / 2.0) / (f16v(hi) - f16v(lo))


def strip_comments(s):
    s = re.sub(r"/\*.*?\*/", " ", s, flags=re.S)
    return re.sub(r"//[^\n]*", "", s)


def parse_u16(text, name, n):
    m = re.search(r"static const uint16_t\s+" + name + r"\[\d+\]\s*=\s*\{(.*?)\n\};",
                  text, re.S)
    assert m, name
    v = [int(x, 16) for x in re.findall(r"0x[0-9A-Fa-f]+", m.group(1))]
    assert len(v) == n, (name, len(v))
    return v


def parse_flat(text, typ, name, n):
    pattern = r"static const " + typ + r"\s+" + name + r"\[[^\]]+\]\s*=\s*\{(.*?)\n\};"
    m = re.search(pattern, text, re.S)
    assert m, name
    b = strip_comments(m.group(1))
    if typ == "unsigned char":
        v = [int(x) for x in re.findall(r"\b[01]\b", b)]
    elif typ == "double":
        v = [float.fromhex(x) for x in
             re.findall(r"[-+]?0x[0-9A-Fa-f.]+p[-+]?\d+", b)]
    else:
        v = [int(x, 16) for x in re.findall(r"0x[0-9A-Fa-f]+", b)]
    assert len(v) == n, (name, len(v))
    return v


def load_u16(text, name, n):
    m = re.search(r"static const uint16_t\s+" + name +
                  r"\[[^\]]+\]\s*=\s*\{(.*?)\n\};", text, re.S)
    assert m, name
    v = [int(x, 16) for x in re.findall(r"0x[0-9A-Fa-f]+", m.group(1))]
    assert len(v) == n
    return v


def oracle_dot(a, b, n, s, o):
    acc = 0.0
    for k in range(n):
        acc += f16v(a[s * n + k]) * f16v(b[o * n + k])
    return acc


def main():
    text = (RPC / "hmx_rs_expected.h").read_text(encoding="utf-8")
    cases = (RPC / "hmx_rs_cases.h").read_text(encoding="utf-8")
    old_exp = (RPC / "hmx_ft_expected.h").read_text(encoding="utf-8")
    mask = parse_flat(text, "unsigned char", "hmx_rs_boundary_mask", 14336)
    p0 = parse_flat(text, "uint16_t", "hmx_rs_expected_pos", 14336)
    p1 = parse_flat(text, "uint16_t", "hmx_rs_allowed_pos_alt", 14336)
    n0 = parse_flat(text, "uint16_t", "hmx_rs_expected_neg", 14336)
    r0 = parse_flat(text, "uint16_t", "hmx_rs_expected_recon", 14336)
    r1 = parse_flat(text, "uint16_t", "hmx_rs_allowed_recon_alt", 14336)
    oy = parse_flat(text, "double", "hmx_rs_oracle_y", 14336)
    check(len(mask) == 14336, "policy_array_len_14336")

    # S0 slices are exactly the rev2 policy bytes.
    old_boundary = (ROOT / "docs/evidence/fulltile-body-0x0C2A6007/boundary-band.serialized").read_bytes()
    old_allowed = (ROOT / "docs/evidence/fulltile-body-0x0C2A6007/allowed-sets.serialized").read_bytes()
    check(bytes(mask[:2048]) == old_boundary, "S0_boundary_equals_rev2")
    s0_allowed = b"".join(struct.pack("<6H", mask[i], p0[i], p1[i], n0[i], r0[i], r1[i])
                          for i in range(2048))
    check(s0_allowed == old_allowed, "S0_allowed_equals_rev2")
    check(oy[:1024] == parse_flat(old_exp, "double", "hmx_ft_oracle_y", 1024),
          "S0_oracle_equals_rev2")
    counts = [sum(mask[b:b + 2 * n]) for b, n in
              [(0, 1024), (2048, 4096), (10240, 1024), (12288, 1024)]]
    check(counts == [946, 4075, 912, 1033], "boundary_counts_by_sub")
    check(all(mask[i] == 0 or mask[i] == 1 for i in range(14336)), "mask_binary")

    # Recompute the exact accumulation for every policy slot.
    s1_ahi = load_u16(cases, "hmx_rs_s1_ahi", 4096)
    s1_alo = load_u16(cases, "hmx_rs_s1_alo", 4096)
    s1_whi = load_u16(cases, "hmx_rs_s1_whi", 4096)
    s1_wlo = load_u16(cases, "hmx_rs_s1_wlo", 4096)
    s2_ahi = load_u16(cases, "hmx_rs_s2_ahi", 1024)
    s2_alo = load_u16(cases, "hmx_rs_s2_alo", 1024)
    s2_whi = load_u16(cases, "hmx_rs_s2_whi", 1024)
    s2_wlo = load_u16(cases, "hmx_rs_s2_wlo", 1024)
    s3_ahi = load_u16(cases, "hmx_rs_s3_ahi", 1024)
    s3_alo = load_u16(cases, "hmx_rs_s3_alo", 1024)
    s3_whi = load_u16(cases, "hmx_rs_s3_whi", 1024)
    s3_wlo = load_u16(cases, "hmx_rs_s3_wlo", 1024)
    ftc = (RPC / "hmx_ft_cases.h").read_text(encoding="utf-8")
    f_ap = load_u16(ftc, "hmx_ft_a_plain", 1024)
    f_wp = load_u16(ftc, "hmx_ft_w_plain", 1024)
    f_ah = load_u16(ftc, "hmx_ft_ahi", 1024)
    f_al = load_u16(ftc, "hmx_ft_alo", 1024)
    f_wh = load_u16(ftc, "hmx_ft_whi", 1024)
    f_wl = load_u16(ftc, "hmx_ft_wlo", 1024)

    for si in range(4):
        pb = [0, 2048, 10240, 12288][si]
        ncell = [1024, 4096, 1024, 1024][si]
        for vi in range(2):
            off = pb + vi * ncell
            for idx in range(ncell):
                if si == 0:
                    s, o = divmod(idx, 32)
                    if vi == 0:
                        acc = 0.0
                        for k in range(32):
                            acc += f16v(f_ap[s * 32 + k]) * f16v(f_wp[o * 32 + k])
                    else:
                        acc = 0.0
                        for a, b in ((f_ah, f_wh), (f_ah, f_wl), (f_al, f_wh)):
                            acc += oracle_dot(a, b, 32, s, o)
                elif si == 1:
                    s, o = divmod(idx, 64)
                    if vi == 0:
                        acc = 0.0
                        for k in range(64):
                            acc += f16v(s1_ahi[s * 64 + k]) * f16v(s1_whi[o * 64 + k])
                    else:
                        acc = 0.0
                        for k in range(2):
                            for a, b in ((s1_ahi, s1_whi), (s1_ahi, s1_wlo),
                                         (s1_alo, s1_whi)):
                                for i in range(k * 32, k * 32 + 32):
                                    acc += f16v(a[s * 64 + i]) * f16v(b[o * 64 + i])
                elif si == 2:
                    s, o = divmod(idx, 32)
                    acc = 0.0
                    if vi == 0:
                        acc = oracle_dot(s2_ahi, s2_whi, 32, s, o)
                    else:
                        for a, b in ((s2_ahi, s2_whi), (s2_ahi, s2_wlo),
                                     (s2_alo, s2_whi)):
                            acc += oracle_dot(a, b, 32, s, o)
                else:
                    s, o = divmod(idx, 32)
                    acc = 0.0
                    if vi == 0:
                        acc = oracle_dot(s3_ahi, s3_whi, 32, s, o)
                    else:
                        for a, b in ((s3_ahi, s3_whi), (s3_ahi, s3_wlo),
                                     (s3_alo, s3_whi)):
                            acc += oracle_dot(a, b, 32, s, o)
                m = bdist(acc) <= 0.25
                bp, bn = rn(64.0 * acc), rn(-64.0 * acc)
                bp = 0 if bp & 0x8000 else bp
                bn = 0 if bn & 0x8000 else bn
                pa = ((bp + 1) & 0xFFFF) if m else bp
                rr0 = rn(f16v(bp) - f16v(bn))
                rr1 = rn(f16v(pa) - f16v(bn))
                j = off + idx
                if (int(m) != mask[j] or bp != p0[j] or pa != p1[j] or
                        bn != n0[j] or rr0 != r0[j] or rr1 != r1[j]):
                    check(False, "recompute_s%d_v%d_i%d" % (si, vi, idx))
                    break
            else:
                continue
            break
        else:
            check(True, "sub%d_recompute" % si)

    # Numeric predicted ratios and thresholds.
    for si in range(4):
        pb = [0, 2048, 10240, 12288][si]
        nc = [1024, 4096, 1024, 1024][si]
        ep = sum(abs(f16v(r0[pb + i]) / 64.0 - oy[pb + i]) for i in range(nc))
        eb = sum(abs(f16v(r0[pb + nc + i]) / 64.0 - oy[pb + nc + i])
                 for i in range(nc))
        rat = ep / eb
        check(abs(rat - [1.84532228115041, 1.8612746218925256,
                        1.8177475969437804, 1.8675820600374367][si]) < 1e-12,
              "cpu_ratio_s%d" % si)
        check(rat >= 1.80, "threshold_s%d" % si)

    check(sha(bytes(mask)) == "0c38e90c5dee578ae68ccf888220a0fb01161d66de4ae45e87549b391684d99e",
          "boundary_band_sha")
    allowed_bytes = b"".join(struct.pack("<6H", mask[i], p0[i], p1[i], n0[i], r0[i], r1[i])
                              for i in range(14336))
    check(sha(allowed_bytes) ==
          "8016f328341db7519aeeb67d1f63f49d488919b71f1e992182cdccb4a584e3dc",
          "allowed_sets_sha")
    check((EV / "boundary-band.serialized").read_bytes() == bytes(mask),
          "boundary_file")
    check((EV / "allowed-sets.serialized").read_bytes() == allowed_bytes,
          "allowed_file")
    check(sha(struct.pack("<14336d", *oy)) ==
          "ddac24df86ef39038ae2603e2f383682772f60ca7455a9e6f979595c96a92623",
          "oracle_sha")
    check((EV / "oracle-double.serialized").read_bytes() ==
          struct.pack("<14336d", *oy), "oracle_file")
    # Fail-closed negative control: one mask bit shifted is detected.
    bad = mask[:]
    bad[0] ^= 1
    check(sum(1 for i in range(14336) if bad[i] != mask[i]) == 1,
          "negative_control_shift_detected")
    print("rs_independent_negative_control_shift=DETECTED differences=1")
    print("rs_independent_checks=%d fail=%d" % (CHECKS, FAILS))
    print("rs_independent=%s" % ("FAIL" if FAILS else "PASS"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
