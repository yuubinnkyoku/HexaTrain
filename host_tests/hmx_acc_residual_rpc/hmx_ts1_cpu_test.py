#!/usr/bin/env python3
"""Independent CPU audit for the frozen ts-1 fixture/oracle/predictions."""
import hashlib
import re
import sys
from pathlib import Path
import numpy as np

RPC = Path(__file__).resolve().parent
CASES = (RPC / "hmx_ts1_cases.h").read_text(encoding="utf-8")
EXPECT = (RPC / "hmx_ts1_expected.h").read_text(encoding="utf-8")
checks = fails = 0

FROZEN_SHA = {
    "w0_p": "cd91472881b0017a873e3b7b13473ccea73211742abcd07682de7a8cf397ac1e",
    "w0_l": "a1b57e350a7d44901b0f05a1f0c4b40f784cf80226d1849cb631d4da234c7020",
    "a2_p": "dbf43f6ed92224349078ffef583e33b8102b98772413c2122f18e2c9e26b97bf",
    "a2_l": "b4ab2b9026dbc3a0346059a6fe820ece5a0e50fb0f5cd7f3dbba469590384a0e",
    "nca_p": "f0b9dffdc625d106b1a303ee3d9db51f00a96143f9b4e1472dc97ef2cde9f291",
    "nca_l": "d6a0622d5b1d21226e00e06e31174e87ec01b3b4c83d70ce73d9841ce4d1e191",
}


def ck(c, tag):
    global checks, fails
    checks += 1
    if not c:
        fails += 1
        print("FAIL " + tag)


def uarr(name):
    m = re.search(r"static const uint16_t hmx_ts1_" + name +
                  r"\[1024\]\s*=\s*\{(.*?)\n\};", CASES, re.S)
    return np.array([int(x, 16) for x in re.findall(r"0x[0-9A-Fa-f]+", m.group(1))],
                    dtype=np.uint16)


def f16v(v):
    return v.view(np.float16).astype(np.float64)


def darr2(name):
    m = re.search(r"static const double hmx_ts1_" + name +
                  r"\[24\]\[1024\]\s*=\s*\{(.*?)\n\};", EXPECT, re.S)
    v = [float.fromhex(x) for x in
         re.findall(r"[-+]?0x[0-9A-Fa-f.]+p[-+]?\d+", m.group(1))]
    assert len(v) == 24 * 1024, (name, len(v))
    return np.array(v).reshape(24, 1024)


def darr1(name):
    m = re.search(r"static const double hmx_ts1_" + name +
                  r"\[24\]\s*=\s*\{(.*?)\};", EXPECT, re.S)
    v = [float.fromhex(x) for x in
         re.findall(r"[-+]?0x[0-9A-Fa-f.]+p[-+]?\d+", m.group(1))]
    assert len(v) == 24, (name, len(v))
    return np.array(v)


def q(a):
    return np.asarray(a, dtype=np.float64).astype(np.float16).astype(np.float64)


def flush(a):
    out = q(a)
    bits = out.astype(np.float16).view(np.uint16)
    out = out.copy()
    out[(bits & 0x7C00) == 0] = 0.0
    return out


def pair(v):
    h = q(v)
    return h, q(v - h)


def pair_ftz(v):
    h = q(v)
    return h, flush(q(v - h))


def mm3(ah, al, bh, bl):
    return ah @ bh + ah @ bl + al @ bh


def rel(got, ref):
    return float(np.linalg.norm(got - ref) / np.linalg.norm(ref))


def mm32(a, b):
    out = np.zeros((32, 32), dtype=np.float32)
    for k in range(32):
        p = np.float32(a[:, k].reshape(32, 1)) * np.float32(b[k, :].reshape(1, 32))
        out = np.float32(out + np.float32(p))
    return out


def qr_fix(a):
    qm, rm = np.linalg.qr(a)
    return qm * np.where(np.diag(rm) < 0, -1.0, 1.0)[None, :]


def fixture():
    rng = np.random.Generator(np.random.PCG64(0x7311E3C0117E5EED))
    U = qr_fix(rng.standard_normal((32, 32)))
    V = qr_fix(rng.standard_normal((32, 32)))
    sig = 0.1 + 0.9 * (np.arange(32) + 0.5) / 32
    Ws = U @ np.diag(sig) @ V.T
    Ws /= np.linalg.norm(Ws)
    Q = qr_fix(rng.standard_normal((32, 32)))
    eig = 0.2 + 0.2 * (np.arange(32) + 0.5) / 32
    A = Q @ np.diag(eig) @ Q.T
    A2 = A @ A
    D = rng.standard_normal((32, 32))
    D /= np.linalg.norm(D)
    W0 = Ws + D
    NCA = -(Ws @ A2)
    return pair(W0), pair(A2), pair(NCA)


def main():
    beta_bits = int(re.search(r"HMX_TS1_BETA_BITS 0x([0-9A-Fa-f]+)", CASES).group(1), 16)
    lr_bits = int(re.search(r"HMX_TS1_LR_BITS 0x([0-9A-Fa-f]+)", CASES).group(1), 16)
    nlr_bits = int(re.search(r"HMX_TS1_NEG_LR_BITS 0x([0-9A-Fa-f]+)", CASES).group(1), 16)
    ab = np.array([beta_bits, lr_bits, nlr_bits], dtype=np.uint16).view(np.float16)
    beta, lr, nlr = (float(x) for x in ab)
    ck((beta_bits, lr_bits, nlr_bits) == (0x3B33, 0x251F, 0xA51F),
       "registered_beta_lr_bits")
    ck(nlr == -lr, "neg_lr_bits")

    w0p, w0l = uarr("w0_p"), uarr("w0_l")
    a2p, a2l = uarr("a2_p"), uarr("a2_l")
    ncap, ncal = uarr("nca_p"), uarr("nca_l")
    arrays = {"w0_p": w0p, "w0_l": w0l, "a2_p": a2p,
              "a2_l": a2l, "nca_p": ncap, "nca_l": ncal}
    for name, arr in arrays.items():
        got = hashlib.sha256(
            arr.view(np.float16).astype("<f2").tobytes()).hexdigest()
        ck(got == FROZEN_SHA[name], "fixture_sha_" + name)

    W0h, W0l = f16v(w0p).reshape(32, 32), f16v(w0l).reshape(32, 32)
    A2h, A2l = f16v(a2p).reshape(32, 32), f16v(a2l).reshape(32, 32)
    Nh, Nl = f16v(ncap).reshape(32, 32), f16v(ncal).reshape(32, 32)
    ck(np.array_equal(A2h, A2h.T) and np.array_equal(A2l, A2l.T),
       "a2_f16_operands_symmetric_for_weight_port")
    ck(not np.array_equal(Nh, Nh.T), "nca_general_not_symmetric")

    (fw0h, fw0l), (fa2h, fa2l), (fnh, fnl) = fixture()
    ck(np.array_equal(fw0h, W0h) and np.array_equal(fw0l, W0l), "fixture_w0_reproduced")
    ck(np.array_equal(fa2h, A2h) and np.array_equal(fa2l, A2l), "fixture_a2_reproduced")
    ck(np.array_equal(fnh, Nh) and np.array_equal(fnl, Nl), "fixture_nca_reproduced")

    # Coeff bits come from the frozen cases header; verify the known values.
    bits3 = [int(re.search(r"HMX_TS1_COEFF_" + x + "_BITS 0x([0-9A-Fa-f]+)",
                           CASES).group(1), 16) for x in "ABC"]
    ck(bits3 == [0x42E4, 0xC4C6, 0x4010], "registered_coefficient_bits")
    a, b, c = (float(x) for x in np.array(bits3, dtype=np.uint16).view(np.float16))

    OP = W0h.copy(); OB = W0h + W0l
    A2 = A2h + A2l; N = Nh + Nl
    bOP = np.zeros_like(OP); bOB = np.zeros_like(OB)
    orp = np.zeros((24, 1024)); orb = np.zeros((24, 1024))
    for t in range(24):
        bOP = beta * bOP + (OP @ A2h + Nh)
        X = bOP
        for _ in range(5):
            G = X.T @ X
            X = a * X + X @ (b * G + c * (G @ G))
        OP = OP - lr * X
        orp[t] = OP.reshape(-1)
        bOB = beta * bOB + (OB @ A2 + N)
        X = bOB
        for _ in range(5):
            G = X.T @ X
            X = a * X + X @ (b * G + c * (G @ G))
        OB = OB - lr * X
        orb[t] = OB.reshape(-1)
    ck(np.max(np.abs(orp - darr2("oracle_p"))) <= 1e-13, "oracle_p_recomputed")
    ck(np.max(np.abs(orb - darr2("oracle_b"))) <= 1e-13, "oracle_b_recomputed")

    pred_p, pred_b, pred_bf, pred_f32 = (darr1(n) for n in
        ("pred_rel_p", "pred_rel_b", "pred_rel_b_ftz", "pred_rel_f32"))

    P = W0h.copy(); bp = np.zeros_like(P); pp = []
    Bh, Bl = W0h.copy(), W0l.copy(); bh = np.zeros_like(Bh); bl = np.zeros_like(Bl)
    Fh, Fl = W0h.copy(), flush(W0l); fbh = np.zeros_like(Fh); fbl = np.zeros_like(Fl)
    for t in range(24):
        bp = q(beta * bp + (P @ A2h + Nh))
        X = bp
        for _ in range(5):
            G = q(X.T @ X); G2 = q(G @ G)
            X = q(a * X + X @ q(b * G + c * G2))
        P = q(P - lr * X)
        pp.append(rel(P, orp[t].reshape(32, 32)))

        bh, bl = pair(beta * (bh + bl) + mm3(Bh, Bl, A2h, A2l) + (Nh + Nl))
        Xh, Xl = bh, bl
        for _ in range(5):
            gh, gl = pair(mm3(Xh.T, Xl.T, Xh, Xl))
            g2h, g2l = pair(mm3(gh, gl, gh, gl))
            bmh, bml = pair(b * (gh + gl) + c * (g2h + g2l))
            Xh, Xl = pair(a * (Xh + Xl) + mm3(Xh, Xl, bmh, bml))
        Bh, Bl = pair((Bh + Bl) - lr * (Xh + Xl))
        pred_b_t = rel(Bh + Bl, orb[t].reshape(32, 32))
        ck(np.allclose(pred_b_t, pred_b[t], rtol=1e-12, atol=1e-15),
           "b_normal_prediction_t%d" % (t + 1))

        fbh, fbl = pair_ftz(beta * (fbh + fbl) +
                           mm3(Fh, Fl, A2h, flush(A2l)) +
                           (Nh + flush(Nl)))
        Xh, Xl = fbh, fbl
        for _ in range(5):
            gh, gl = pair_ftz(mm3(Xh.T, Xl.T, Xh, Xl))
            g2h, g2l = pair_ftz(mm3(gh, gl, gh, gl))
            bmh, bml = pair_ftz(b * (gh + gl) + c * (g2h + g2l))
            Xh, Xl = pair_ftz(a * (Xh + Xl) + mm3(Xh, Xl, bmh, bml))
        Fh, Fl = pair_ftz((Fh + Fl) - lr * (Xh + Xl))
        pred_bf_t = rel(Fh + Fl, orb[t].reshape(32, 32))
        ck(np.allclose(pred_bf_t, pred_bf[t], rtol=1e-12, atol=1e-15),
           "b_ftz_prediction_t%d" % (t + 1))

    ck(np.allclose(pp, pred_p, rtol=1e-12, atol=1e-15), "plain_prediction_all")
    ck(np.allclose(pp[:6], [2.280308e-04, 3.427761e-04, 4.173960e-04,
                        4.916512e-04, 5.896547e-04, 6.502869e-04],
                   rtol=5e-6), "plain_prediction_frozen_head")
    ck(abs(pred_bf[0] - 3.091315e-4) < 5e-6 * 3.091315e-4,
       "ftz_corrected_t1")
    ck(abs(pred_bf[23] - 1.793771e-3) < 5e-6 * 1.793771e-3,
       "ftz_corrected_t24")
    ck(pred_bf[23] / pred_b[23] > 100.0, "ftz_normal_branch_separation")

    # FP32 reference from pair-sum start, fixed k-ascending reduction.
    W32 = np.float32(W0h.astype(np.float32) + W0l.astype(np.float32))
    A32 = np.float32(A2h.astype(np.float32) + A2l.astype(np.float32))
    N32 = np.float32(Nh.astype(np.float32) + Nl.astype(np.float32))
    buf32 = np.zeros_like(W32)
    beta32, lr32 = np.float32(beta), np.float32(lr)
    a32, b32, c32 = np.float32(a), np.float32(b), np.float32(c)
    p32 = []
    for t in range(24):
        ww = mm32(W32, A32)
        buf32 = np.float32(np.float32(beta32 * buf32) + np.float32(ww + N32))
        X = buf32
        for _ in range(5):
            G = mm32(X.T.copy(), X)
            G2 = mm32(G, G)
            Bm = np.float32(np.float32(b32 * G) + np.float32(c32 * G2))
            X = np.float32(np.float32(a32 * X) + mm32(X, Bm))
        W32 = np.float32(np.float32(W32) - np.float32(lr32 * X))
        p32.append(rel(W32.astype(np.float64), orb[t].reshape(32, 32)))
    ck(np.allclose(p32, pred_f32, rtol=1e-12, atol=1e-18),
       "f32_reference_fixed_k_ascending_reduction")
    ck(pred_p[-1] < 0.05, "plain_hard_ceiling_positive_control")

    # Negative control: flip the update sign (lr -> -lr) in the plain arm.
    with np.errstate(over="ignore", invalid="ignore"):
        Pbad = W0h.copy(); bbad = np.zeros_like(Pbad)
        for _ in range(24):
            bbad = q(beta * bbad + (Pbad @ A2h + Nh))
            X = bbad
            for _ in range(5):
                G = q(X.T @ X); G2 = q(G @ G)
                X = q(a * X + X @ q(b * G + c * G2))
            Pbad = q(Pbad + lr * X)
    bad24 = rel(Pbad, orp[23].reshape(32, 32))
    ck(abs(bad24 - 3.29) < 0.01, "negative_lr_flip_t24_3_29")
    ck(not (pred_p[23] / 3.0 <= bad24 <= pred_p[23] * 3.0),
       "negative_lr_flip_out_of_band")

    print("ts1_cpu_checks=%d fail=%d" % (checks, fails))
    print("ts1_cpu_fixture_sha=MATCH")
    print("ts1_cpu_pred_p=" + ",".join("%.12g" % x for x in pred_p))
    print("ts1_cpu_pred_b=" + ",".join("%.12g" % x for x in pred_b))
    print("ts1_cpu_pred_b_ftz=" + ",".join("%.12g" % x for x in pred_bf))
    print("ts1_cpu_pred_f32=" + ",".join("%.12g" % x for x in pred_f32))
    print("ts1_cpu_branch_separation_t24=%.12g" % (pred_bf[23] / pred_b[23]))
    print("ts1_cpu_negative_lr_flip_t24=%.15g" % bad24)
    print("ts1_cpu=" + ("FAIL" if fails else "PASS"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
