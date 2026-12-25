#!/usr/bin/env python3
"""Independent CPU audit for the frozen ns-1 fixture/oracle/predictions."""
import re
import sys
from pathlib import Path
import numpy as np

RPC = Path(__file__).resolve().parent
CASES = (RPC / "hmx_ns1_cases.h").read_text(encoding="utf-8")
EXPECT = (RPC / "hmx_ns1_expected.h").read_text(encoding="utf-8")
checks = fails = 0


def ck(c, tag):
    global checks, fails
    checks += 1
    if not c:
        fails += 1
        print("FAIL " + tag)


def uarr(name):
    m = re.search(r"static const uint16_t hmx_ns1_" + name +
                  r"\[[^\]]+\]\s*=\s*\{(.*?)\n\};", CASES, re.S)
    v = np.array([int(x, 16) for x in re.findall(r"0x[0-9A-Fa-f]+", m.group(1))],
                 dtype=np.uint16)
    assert len(v) == 1024, (name, len(v))
    return v


def f16v(v):
    return v.view(np.float16).astype(np.float64)


def darr2(name):
    m = re.search(r"static const double hmx_ns1_" + name +
                  r"\[5\]\[1024\]\s*=\s*\{(.*?)\n\};", EXPECT, re.S)
    v = [float.fromhex(x) for x in
         re.findall(r"[-+]?0x[0-9A-Fa-f.]+p[-+]?\d+", m.group(1))]
    assert len(v) == 5 * 1024, (name, len(v))
    return np.array(v).reshape(5, 1024)


def darr1(name):
    m = re.search(r"static const double hmx_ns1_" + name +
                  r"\[5\]\s*=\s*\{(.*?)\};", EXPECT, re.S)
    v = [float.fromhex(x) for x in
         re.findall(r"[-+]?0x[0-9A-Fa-f.]+p[-+]?\d+", m.group(1))]
    assert len(v) == 5, (name, len(v))
    return np.array(v)


def q(a):
    return np.asarray(a, dtype=np.float64).astype(np.float16).astype(np.float64)


def rel(got, ref):
    return float(np.linalg.norm(got - ref) / np.linalg.norm(ref))


def mm3(ah, al, bh, bl):
    return ah @ bh + ah @ bl + al @ bh


def pair(v):
    h = q(v)
    l = q(v - h)
    return h, l


def flush_subnormal(a):
    bits = q(a).astype(np.float16).view(np.uint16)
    out = q(a).copy()
    out[(bits & 0x7C00) == 0] = 0.0
    return out


def pair_ftz(v):
    h = q(v)
    l = flush_subnormal(q(v - h))
    return h, l


def main():
    a_bits = int(re.search(r"HMX_NS1_COEFF_A_BITS 0x([0-9A-Fa-f]+)",
                           CASES).group(1), 16)
    b_bits = int(re.search(r"HMX_NS1_COEFF_B_BITS 0x([0-9A-Fa-f]+)",
                           CASES).group(1), 16)
    c_bits = int(re.search(r"HMX_NS1_COEFF_C_BITS 0x([0-9A-Fa-f]+)",
                           CASES).group(1), 16)
    ab = np.array([a_bits, b_bits, c_bits], dtype=np.uint16).view(np.float16)
    a, b, c = (float(x) for x in ab)
    ck((a_bits, b_bits, c_bits) == (0x42E4, 0xC4C6, 0x4010),
       "registered_coefficient_bits")

    xp = uarr("x0_p"); xh = uarr("x0_b_hi"); xl = uarr("x0_b_lo")
    ck(np.array_equal(xp, xh), "plain_start_is_b_hi")
    P0 = f16v(xp).reshape(32, 32)
    H0 = f16v(xh).reshape(32, 32)
    L0 = f16v(xl).reshape(32, 32)
    B0 = H0 + L0
    ck(abs(np.linalg.norm(P0) - 1.0) < 1e-2, "x0_norm")
    ck(np.isfinite(P0).all() and np.isfinite(L0).all(), "x0_finite")

    op_arr = darr2("oracle_p").reshape(5, 32, 32)
    ob_arr = darr2("oracle_b").reshape(5, 32, 32)
    pred_p = darr1("pred_rel_p")
    pred_b = darr1("pred_rel_b")
    pred_bf = darr1("pred_rel_b_ftz")

    # Recompute both double oracles from the delivered bits.
    op = P0.copy(); ob = B0.copy()
    mp = mb = 0.0
    for k in range(5):
        G = op.T @ op
        op = a * op + op @ (b * G + c * (G @ G))
        mp = max(mp, float(np.max(np.abs(op - op_arr[k]))))
        G = ob.T @ ob
        ob = a * ob + ob @ (b * G + c * (G @ G))
        mb = max(mb, float(np.max(np.abs(ob - ob_arr[k]))))
    ck(mp <= 1e-14 and mb <= 1e-14, "oracle_recomputed")

    # Plain prediction: all intermediate matrices rounded to f16.
    P = P0.copy(); pp = []
    for k in range(5):
        G = q(P.T @ P)
        G2 = q(G @ G)
        Bm = q(b * G + c * G2)
        P = q(a * P + P @ Bm)
        pp.append(rel(P, op_arr[k]))
    ck(np.allclose(pp, pred_p, rtol=1e-12, atol=1e-15), "plain_prediction")

    # B3-pair prediction (normal f16 subnormal preservation).
    bh, bl = H0, L0; pb = []
    for k in range(5):
        Gv = mm3(bh.T, bl.T, bh, bl); gh, gl = pair(Gv)
        G2v = mm3(gh, gl, gh, gl); g2h, g2l = pair(G2v)
        Bv = b * (gh + gl) + c * (g2h + g2l); bnewh, bnewl = pair(Bv)
        Xv = a * (bh + bl) + mm3(bh, bl, bnewh, bnewl)
        bh, bl = pair(Xv)
        pb.append(rel(bh + bl, ob_arr[k]))
    ck(np.allclose(pb, pred_b, rtol=1e-12, atol=1e-15), "b3_pair_prediction")

    # FTZ candidate: all subnormal low parts (including initial low) drop out.
    fh, fl = H0, flush_subnormal(L0); pbf = []
    for k in range(5):
        Gv = mm3(fh.T, fl.T, fh, fl); gh, gl = pair_ftz(Gv)
        G2v = mm3(gh, gl, gh, gl); g2h, g2l = pair_ftz(G2v)
        Bv = b * (gh + gl) + c * (g2h + g2l); bnewh, bnewl = pair_ftz(Bv)
        Xv = a * (fh + fl) + mm3(fh, fl, bnewh, bnewl)
        fh, fl = pair_ftz(Xv)
        pbf.append(rel(fh + fl, ob_arr[k]))
    ck(np.allclose(pbf, pred_bf, rtol=1e-12, atol=1e-15),
       "b3_ftz_prediction")

    # F1 regression (Phase B finding): the rev1 handler passed ident as wlo
    # for the three constant-diagonal b3_add calls, adding +G_h, +G2_h and
    # +X_h. Reproduce the deterministic as-written trajectory and confirm
    # it is far outside the accepted band.
    with np.errstate(over="ignore", invalid="ignore"):
        fh, fl = H0, L0; pf1 = []
        for k in range(5):
            Gv = mm3(fh.T, fl.T, fh, fl); gh, gl = pair(Gv)
            G2v = mm3(gh, gl, gh, gl); g2h, g2l = pair(G2v)
            Bv = b * (gh + gl) + c * (g2h + g2l) + gh + g2h
            bnewh, bnewl = pair(Bv)
            Xv = a * (fh + fl) + mm3(fh, fl, bnewh, bnewl) + fh
            fh, fl = pair(Xv)
            pf1.append(rel(fh + fl, ob_arr[k]))
    ck(abs(pf1[0] - 0.3282583186416449) < 1e-12,
       "f1_aswritten_k1_matches_phaseb")
    ck(not (pred_b[0] / 3.0 <= pf1[0] <= pred_b[0] * 3.0),
       "f1_aswritten_out_of_band")
    ck(np.isnan(pf1[3]) and np.isnan(pf1[4]), "f1_aswritten_overflow_nan")

    # Negative control: sign-flip b in the plain model; the frozen band
    # must reject it.
    with np.errstate(over="ignore", invalid="ignore"):
        Pbad = P0.copy(); pbad5 = None
        for k in range(5):
            G = q(Pbad.T @ Pbad); G2 = q(G @ G)
            Bm = q((-b) * G + c * G2)
            Pbad = q(a * Pbad + Pbad @ Bm)
        pbad5 = rel(Pbad, op_arr[4])
    ck((not np.isfinite(pbad5)) or
       not (pred_p[4] / 3.0 <= pbad5 <= pred_p[4] * 3.0),
       "negative_control_b_sign_flip_rejected")

    # Low-part subnormal census (the FTZ alert; counts reported for band review).
    bh, bl = H0, L0; zero_counts = []; sub_counts = []
    for k in range(5):
        Gv = mm3(bh.T, bl.T, bh, bl); gh, gl = pair(Gv)
        G2v = mm3(gh, gl, gh, gl); g2h, g2l = pair(G2v)
        Bv = b * (gh + gl) + c * (g2h + g2l); bnewh, bnewl = pair(Bv)
        Xv = a * (bh + bl) + mm3(bh, bl, bnewh, bnewl)
        bh, bl = pair(Xv)
        bits = bl.astype(np.float16).view(np.uint16)
        z = int(((bits & 0x7FFF) == 0).sum())
        s = int((((bits & 0x7C00) == 0) & ((bits & 0x7FFF) != 0)).sum())
        zero_counts.append(z); sub_counts.append(s)

    print("ns1_cpu_checks=%d fail=%d" % (checks, fails))
    print("ns1_cpu_oracle_maxabs_p=%.12g b=%.12g" % (mp, mb))
    print("ns1_cpu_pred_p=" + ",".join("%.12g" % x for x in pp))
    print("ns1_cpu_pred_b=" + ",".join("%.12g" % x for x in pb))
    print("ns1_cpu_pred_b_ftz=" + ",".join("%.12g" % x for x in pbf))
    print("ns1_cpu_f1_aswritten_relL2=" +
          ",".join("%.12g" % x for x in pf1))
    print("ns1_cpu_xlo_zero=" + ",".join(str(x) for x in zero_counts))
    print("ns1_cpu_xlo_subnormal=" + ",".join(str(x) for x in sub_counts))
    print("ns1_cpu_negative_b_flip_relL2_5=%s" % repr(pbad5))
    print("ns1_cpu=" + ("FAIL" if fails else "PASS"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
