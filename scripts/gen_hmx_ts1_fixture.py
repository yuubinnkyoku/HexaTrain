#!/usr/bin/env python3
"""Generate the ts-1 frozen fixture, oracle, CPU predictions and census.

Fixture: PCG64 seed 0x7311E3C0117E5EED, exact recipe in ts-1 Phase A
instructions section 3.4.  The six '<f2' byte SHA-256 digests are
asserted against Vibe's independently computed frozen values.
"""
import hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "host_tests" / "hmx_acc_residual_rpc"
EVID = ROOT / "docs" / "evidence" / "ts1-body-0x0C2A6011"
SEED = 0x7311E3C0117E5EED
N = 32
CELLS = N * N
STEPS = 24

EXPECTED_DIGESTS = {
    "w0_p": "cd91472881b0017a873e3b7b13473ccea73211742abcd07682de7a8cf397ac1e",
    "w0_l": "a1b57e350a7d44901b0f05a1f0c4b40f784cf80226d1849cb631d4da234c7020",
    "a2_p": "dbf43f6ed92224349078ffef583e33b8102b98772413c2122f18e2c9e26b97bf",
    "a2_l": "b4ab2b9026dbc3a0346059a6fe820ece5a0e50fb0f5cd7f3dbba469590384a0e",
    "nca_p": "f0b9dffdc625d106b1a303ee3d9db51f00a96143f9b4e1472dc97ef2cde9f291",
    "nca_l": "d6a0622d5b1d21226e00e06e31174e87ec01b3b4c83d70ce73d9841ce4d1e191",
}

# The frozen 24-step table, rounded to the digits printed in the task.
GIVEN_P = [2.280308e-04, 3.427761e-04, 4.173960e-04, 4.916512e-04,
           5.896547e-04, 6.502869e-04, 7.207778e-04, 7.745491e-04,
           8.121109e-04, 8.910470e-04, 9.836149e-04, 1.066869e-03,
           1.123724e-03, 1.190904e-03, 1.228634e-03, 1.271685e-03,
           1.250871e-03, 1.339401e-03, 1.422052e-03, 1.479328e-03,
           1.571213e-03, 1.627591e-03, 1.612061e-03, 1.630806e-03]
GIVEN_B = [8.693196e-07, 1.308273e-06, 1.699922e-06, 2.302101e-06,
           2.614772e-06, 2.731428e-06, 2.904478e-06, 3.096441e-06,
           3.370736e-06, 3.680917e-06, 4.315170e-06, 4.932733e-06,
           5.370089e-06, 5.619550e-06, 5.795626e-06, 6.256641e-06,
           6.525584e-06, 7.107284e-06, 7.661753e-06, 7.810094e-06,
           8.324494e-06, 8.842323e-06, 9.299437e-06, 9.556245e-06]
GIVEN_F32 = [4.993709e-08, 7.590622e-08, 9.729625e-08, 1.190492e-07,
             1.468058e-07, 1.700747e-07, 1.777361e-07, 1.905463e-07,
             2.159783e-07, 2.288253e-07, 2.551448e-07, 2.602057e-07,
             2.893100e-07, 3.007027e-07, 3.124719e-07, 3.284350e-07,
             3.237159e-07, 3.373569e-07, 3.624754e-07, 3.906122e-07,
             3.821125e-07, 3.900007e-07, 4.145819e-07, 4.213033e-07]


def q(a):
    return np.asarray(a, dtype=np.float64).astype(np.float16).astype(np.float64)


def pair(v):
    h = q(v)
    return h, q(np.asarray(v, dtype=np.float64) - h)


def flush(a):
    out = q(a).copy()
    b = out.astype(np.float16).view(np.uint16)
    out[(b & 0x7C00) == 0] = 0.0
    return out


def pair_ftz(v):
    h = q(v)
    return h, flush(q(np.asarray(v, dtype=np.float64) - h))


def qr_fix(a):
    qm, rm = np.linalg.qr(a)
    return qm * np.where(np.diag(rm) < 0, -1.0, 1.0)[None, :]


def mm3(ah, al, bh, bl):
    return ah @ bh + ah @ bl + al @ bh


def rel(got, ref):
    return float(np.linalg.norm(got - ref) / np.linalg.norm(ref))


def mm32(a, b):
    """Fixed k-ascending float32 matmul (a @ b)."""
    out = np.zeros((N, N), dtype=np.float32)
    for k in range(N):
        p = np.float32(a[:, k].reshape(N, 1)) * np.float32(b[k, :].reshape(1, N))
        out = np.float32(out + np.float32(p))
    return out


def u16bits(a):
    return np.asarray(a, dtype=np.float16).view(np.uint16).reshape(-1).tolist()


def sha(a):
    return hashlib.sha256(np.asarray(a, dtype="<f2").tobytes()).hexdigest()


def emit_u16(name, arr, out):
    v = u16bits(arr)
    assert len(v) == CELLS
    out.append("static const uint16_t hmx_ts1_%s[%d] = {" % (name, CELLS))
    for i in range(0, CELLS, 16):
        out.append("  " + ", ".join("0x%04Xu" % x for x in v[i:i + 16]) + ",")
    out.append("};")


def emit_double2d(name, arr, out):
    assert arr.shape == (STEPS, CELLS)
    out.append("static const double hmx_ts1_%s[%d][%d] = {" % (name, STEPS, CELLS))
    for t in range(STEPS):
        out.append("  {")
        for i in range(0, CELLS, 8):
            out.append("    " + ", ".join(float(x).hex() for x in arr[t, i:i + 8]) + ",")
        out.append("  },")
    out.append("};")


def emit_double1(name, arr, out):
    out.append("static const double hmx_ts1_%s[%d] = {" % (name, len(arr)))
    out.append("  " + ", ".join(float(x).hex() for x in arr) + ",")
    out.append("};")


def local_lo_stats(a):
    bits = np.asarray(a, dtype=np.float16).view(np.uint16)
    z = int(((bits & 0x7FFF) == 0).sum())
    s = int((((bits & 0x7C00) == 0) & ((bits & 0x7FFF) != 0)).sum())
    return z, s


def main():
    rng = np.random.Generator(np.random.PCG64(SEED))
    U = qr_fix(rng.standard_normal((N, N)))
    V = qr_fix(rng.standard_normal((N, N)))
    sigma = 0.1 + 0.9 * (np.arange(N) + 0.5) / N
    Wstar = U @ np.diag(sigma) @ V.T
    Wstar = Wstar / np.linalg.norm(Wstar)
    eig = 0.2 + 0.2 * (np.arange(N) + 0.5) / N
    Q = qr_fix(rng.standard_normal((N, N)))
    A = Q @ np.diag(eig) @ Q.T
    A2 = A @ A
    D = rng.standard_normal((N, N))
    D = D / np.linalg.norm(D)
    W0 = Wstar + D
    NCA = -(Wstar @ A2)

    # single = pair high; six distinct delivered arrays
    w0_h, w0_l = pair(W0)
    a2_h, a2_l = pair(A2)
    nca_h, nca_l = pair(NCA)
    w0_p, a2_p, nca_p = w0_h, a2_h, nca_h
    for name, arr in (("w0_p", w0_p), ("w0_l", w0_l), ("a2_p", a2_p),
                      ("a2_l", a2_l), ("nca_p", nca_p), ("nca_l", nca_l)):
        h = sha(arr)
        assert h == EXPECTED_DIGESTS[name], (name, h)

    beta16 = np.float16(0.9)
    lr16 = np.float16(0.02)
    beta = float(beta16)
    lr = float(lr16)
    a16 = np.float16(3.4445)
    b16 = np.float16(-4.7750)
    c16 = np.float16(2.0315)
    a, b, c = float(a16), float(b16), float(c16)
    assert u16bits(a16)[0] == 0x42E4 and u16bits(b16)[0] == 0xC4C6
    assert u16bits(c16)[0] == 0x4010

    # Full double oracles from each arm's delivered bits.
    OP = w0_p.copy()
    OB = w0_h + w0_l
    bOP = np.zeros_like(OP)
    bOB = np.zeros_like(OB)
    oracle_p = np.zeros((STEPS, CELLS))
    oracle_b = np.zeros((STEPS, CELLS))

    # Plain model.
    P = w0_p.copy()
    bp = np.zeros_like(P)
    # Normal B and FTZ candidate.
    Bh, Bl = w0_h.copy(), w0_l.copy()
    bbh = np.zeros_like(Bh)
    bbl = np.zeros_like(Bl)
    Fh, Fl = w0_h.copy(), flush(w0_l.copy())
    fbh = np.zeros_like(Fh)
    fbl = np.zeros_like(Fl)
    # FP32 reference starts from the pair-sum fixture.
    W32 = np.float32(w0_h.astype(np.float32) + w0_l.astype(np.float32))
    A2_32 = np.float32(a2_h.astype(np.float32) + a2_l.astype(np.float32))
    NCA_32 = np.float32(nca_h.astype(np.float32) + nca_l.astype(np.float32))
    buf32 = np.zeros_like(W32)
    beta32 = np.float32(beta)
    lr32 = np.float32(lr)
    a32 = np.float32(a)
    b32 = np.float32(b)
    c32 = np.float32(c)

    pred_p, pred_b, pred_b_ftz, pred_f32 = [], [], [], []
    census = []
    for t in range(STEPS):
        # Full-double oracle for P.
        bOP = beta * bOP + (OP @ a2_p + nca_p)
        X = bOP
        for _ in range(5):
            G = X.T @ X
            G2 = G @ G
            X = a * X + X @ (b * G + c * G2)
        OP = OP - lr * X
        oracle_p[t] = OP.reshape(-1)

        # Full-double oracle for B.
        bOB = beta * bOB + (OB @ (a2_h + a2_l) + (nca_h + nca_l))
        X = bOB
        for _ in range(5):
            G = X.T @ X
            G2 = G @ G
            X = a * X + X @ (b * G + c * G2)
        OB = OB - lr * X
        oracle_b[t] = OB.reshape(-1)

        # Plain model: every stored intermediate RN16.
        bp = q(beta * bp + (P @ a2_p + nca_p))
        X = bp
        for _ in range(5):
            G = q(X.T @ X)
            G2 = q(G @ G)
            Bm = q(b * G + c * G2)
            X = q(a * X + X @ Bm)
        P = q(P - lr * X)
        pred_p.append(rel(P, OP))

        # Normal B3 model with all low parts preserved.
        bval = beta * (bbh + bbl) + mm3(Bh, Bl, a2_h, a2_l) + (nca_h + nca_l)
        bbh, bbl = pair(bval)
        oh, ol = bbh, bbl
        xh, xl = oh, ol
        ns_stats = []
        for _ in range(5):
            Gv = mm3(xh.T, xl.T, xh, xl)
            gh, gl = pair(Gv)
            G2v = mm3(gh, gl, gh, gl)
            g2h, g2l = pair(G2v)
            Bv = b * (gh + gl) + c * (g2h + g2l)
            bh, bl = pair(Bv)
            Xv = a * (xh + xl) + mm3(xh, xl, bh, bl)
            xh, xl = pair(Xv)
            ns_stats += [local_lo_stats(gl), local_lo_stats(g2l),
                         local_lo_stats(bl), local_lo_stats(xl)]
            oh, ol = xh, xl
        Wv = (Bh + Bl) - lr * (oh + ol)
        Bh, Bl = pair(Wv)
        pred_b.append(rel(Bh + Bl, OB))
        wz, ws = local_lo_stats(Bl)
        bz, bs = local_lo_stats(bbl)
        nz = sum(x[0] for x in ns_stats)
        nss = sum(x[1] for x in ns_stats)
        census.append((t + 1, bz, bs, nz, nss, wz, ws))

        # FTZ candidate: initial fixture lows + all pair-split lows only.
        fval = beta * (fbh + fbl) + mm3(Fh, Fl, a2_h, flush(a2_l)) + (nca_h + flush(nca_l))
        fbh, fbl = pair_ftz(fval)
        xh, xl = fbh, fbl
        for _ in range(5):
            Gv = mm3(xh.T, xl.T, xh, xl)
            gh, gl = pair_ftz(Gv)
            G2v = mm3(gh, gl, gh, gl)
            g2h, g2l = pair_ftz(G2v)
            Bv = b * (gh + gl) + c * (g2h + g2l)
            bh, bl = pair_ftz(Bv)
            Xv = a * (xh + xl) + mm3(xh, xl, bh, bl)
            xh, xl = pair_ftz(Xv)
        fW = (Fh + Fl) - lr * (xh + xl)
        Fh, Fl = pair_ftz(fW)
        pred_b_ftz.append(rel(Fh + Fl, OB))

        # FP32 reference: fixed k-ascending reduction.
        ww = mm32(W32, A2_32)
        buf32 = np.float32(np.float32(beta32 * buf32) + np.float32(ww + NCA_32))
        X = buf32
        for _ in range(5):
            G = mm32(X.T.copy(), X)
            G2 = mm32(G, G)
            Bm = np.float32(np.float32(b32 * G) + np.float32(c32 * G2))
            X = np.float32(np.float32(a32 * X) + mm32(X, Bm))
        W32 = np.float32(np.float32(W32) - np.float32(lr32 * X))
        pred_f32.append(rel(W32.astype(np.float64), OB))

    # The frozen normal/f32 tables are declared at 7 significant digits.
    for got, given, tag in ((pred_p, GIVEN_P, "P"), (pred_b, GIVEN_B, "B"),
                            (pred_f32, GIVEN_F32, "F32")):
        bad = [(i + 1, got[i], given[i]) for i in range(STEPS)
               if abs(got[i] - given[i]) > 5e-6 * abs(given[i])]
        assert not bad, (tag, bad[:3])
    assert abs(pred_b_ftz[0] - 3.091315e-4) < 5e-6 * 3.091315e-4, pred_b_ftz[0]
    assert abs(pred_b_ftz[-1] - 1.793771e-3) < 5e-6 * 1.793771e-3, pred_b_ftz[-1]

    out = [
        "/* Generated by scripts/gen_hmx_ts1_fixture.py — do not hand edit. */",
        "#ifndef HEXATRAIN_HMX_TS1_CASES_H",
        "#define HEXATRAIN_HMX_TS1_CASES_H",
        "#include <stdint.h>",
        "#define HMX_TS1_CELLS 1024",
        "#define HMX_TS1_STEPS 24",
        "#define HMX_TS1_SEED 0x%016XULL" % SEED,
        "#define HMX_TS1_BETA_BITS 0x%04Xu" % u16bits(beta16)[0],
        "#define HMX_TS1_LR_BITS 0x%04Xu" % u16bits(lr16)[0],
        "#define HMX_TS1_NEG_LR_BITS 0x%04Xu" % (u16bits(lr16)[0] ^ 0x8000),
        "#define HMX_TS1_COEFF_A_BITS 0x%04Xu" % u16bits(a16)[0],
        "#define HMX_TS1_COEFF_B_BITS 0x%04Xu" % u16bits(b16)[0],
        "#define HMX_TS1_COEFF_C_BITS 0x%04Xu" % u16bits(c16)[0],
        "",
    ]
    # six delivered arrays (single and high are the same bits)
    emit_u16("w0_p", w0_p, out)
    emit_u16("w0_l", w0_l, out)
    emit_u16("a2_p", a2_p, out)
    emit_u16("a2_l", a2_l, out)
    emit_u16("nca_p", nca_p, out)
    emit_u16("nca_l", nca_l, out)
    out += ["", "#endif", ""]
    (DEST / "hmx_ts1_cases.h").write_text("\n".join(out), encoding="utf-8")

    out = [
        "/* Generated by scripts/gen_hmx_ts1_fixture.py — do not hand edit. */",
        "#ifndef HEXATRAIN_HMX_TS1_EXPECTED_H",
        "#define HEXATRAIN_HMX_TS1_EXPECTED_H",
        "#include \"hmx_ts1_cases.h\"",
        "",
    ]
    emit_double2d("oracle_p", oracle_p, out)
    emit_double2d("oracle_b", oracle_b, out)
    out.append("")
    emit_double1("pred_rel_p", pred_p, out)
    emit_double1("pred_rel_b", pred_b, out)
    emit_double1("pred_rel_b_ftz", pred_b_ftz, out)
    emit_double1("pred_rel_f32", pred_f32, out)
    out += ["#endif", ""]
    (DEST / "hmx_ts1_expected.h").write_text("\n".join(out), encoding="utf-8")

    EVID.mkdir(parents=True, exist_ok=True)
    with (EVID / "low-census.csv").open("w", newline="\n") as f:
        f.write("step,buf_lo_zero,buf_lo_subnormal,ns_lo_zero,ns_lo_subnormal,"
                "w_lo_zero,w_lo_subnormal\n")
        for row in census:
            f.write(",".join(str(x) for x in row) + "\n")
    with (EVID / "pred-table.csv").open("w", newline="\n") as f:
        f.write("step,pred_p,pred_b,pred_b_ftz,pred_f32_oracle_rel\n")
        for t in range(STEPS):
            f.write("%d,%.17g,%.17g,%.17g,%.17g\n" %
                    (t + 1, pred_p[t], pred_b[t], pred_b_ftz[t], pred_f32[t]))
    assets = {
        "w0_p": w0_p, "w0_l": w0_l, "a2_p": a2_p,
        "a2_l": a2_l, "nca_p": nca_p, "nca_l": nca_l,
        "hmx_ts1_cases.h": (DEST / "hmx_ts1_cases.h").read_bytes(),
        "hmx_ts1_expected.h": (DEST / "hmx_ts1_expected.h").read_bytes(),
    }
    with (EVID / "fixture-digests.csv").open("w", newline="\n") as f:
        f.write("asset,bytes,sha256\n")
        for name, arr in list(assets.items())[:6]:
            f.write("%s,2048,%s\n" % (name, sha(arr)))
        for name in ("hmx_ts1_cases.h", "hmx_ts1_expected.h"):
            b = assets[name]
            f.write("%s,%d,%s\n" % (name, len(b),
                                     hashlib.sha256(b).hexdigest()))

    print("ts1_fixture_sha w0_p=%s" % sha(w0_p))
    print("ts1_fixture_sha w0_l=%s" % sha(w0_l))
    print("ts1_fixture_sha a2_p=%s" % sha(a2_p))
    print("ts1_fixture_sha a2_l=%s" % sha(a2_l))
    print("ts1_fixture_sha nca_p=%s" % sha(nca_p))
    print("ts1_fixture_sha nca_l=%s" % sha(nca_l))
    print("ts1_beta_bits=0x%04x lr_bits=0x%04x neg_lr_bits=0x%04x" %
          (u16bits(beta16)[0], u16bits(lr16)[0], u16bits(lr16)[0] ^ 0x8000))
    print("ts1_pred_rel_p=" + ",".join("%.12g" % x for x in pred_p))
    print("ts1_pred_rel_b=" + ",".join("%.12g" % x for x in pred_b))
    print("ts1_pred_rel_b_ftz=" + ",".join("%.12g" % x for x in pred_b_ftz))
    print("ts1_pred_rel_f32=" + ",".join("%.12g" % x for x in pred_f32))
    print("ts1_low_census_first=" + str(census[0]))
    print("ts1_low_census_last=" + str(census[-1]))


if __name__ == "__main__":
    main()
