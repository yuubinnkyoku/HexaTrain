#!/usr/bin/env python3
"""Generate ns-1's frozen 32x32 Newton-Schulz fixture, oracle and CPU models.

Deterministic construction:
  default_rng(PCG64(0xE3C0117E5EEDF00D)) -> two 32x32 standard normal
  matrices -> QR with positive diagonal R (column signs fixed) -> U,V.
  sigma_i=0.1+0.9*(i+0.5)/32; X0=U diag(sigma) V^T; X0/=||X0||_F.

Both arms start from the delivered bits:
  P0 = RN16(X0); B0 = h0+l0 with h0=RN16(X0), l0=RN16(X0-h0).
The double oracle starts from P0 (arm P) or B0 (arm B), and uses the
RN16-rounded a,b,c constants.
"""
import hashlib
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "host_tests" / "hmx_acc_residual_rpc"
SEED = 0xE3C0117E5EEDF00D
N = 32
CELLS = N * N
STEPS = 5


def q(a):
    return np.asarray(a, dtype=np.float64).astype(np.float16).astype(np.float64)


def bits(a):
    return np.asarray(a, dtype=np.float16).view(np.uint16).reshape(-1).tolist()


def fhex(x):
    return float(x).hex()


def emit_u16(name, arr, out):
    v = bits(arr)
    assert len(v) == CELLS
    out.append("static const uint16_t hmx_ns1_%s[%d] = {" % (name, CELLS))
    for i in range(0, CELLS, 16):
        out.append("  " + ", ".join("0x%04Xu" % x for x in v[i:i + 16]) + ",")
    out.append("};")


def emit_double2d(name, arr, out):
    assert arr.shape == (STEPS, CELLS)
    out.append("static const double hmx_ns1_%s[%d][%d] = {" % (name, STEPS, CELLS))
    for k in range(STEPS):
        out.append("  {")
        for i in range(0, CELLS, 8):
            out.append("    " + ", ".join(fhex(x) for x in arr[k, i:i + 8]) + ",")
        out.append("  },")
    out.append("};")


def emit_double1(name, arr, out):
    out.append("static const double hmx_ns1_%s[%d] = {" % (name, len(arr)))
    out.append("  " + ", ".join(fhex(x) for x in arr) + ",")
    out.append("};")


def mm3(ah, al, bh, bl):
    """Exact double sum of the registered B3 three product terms.

    Primitive orientation is C = A @ B^T; callers pass B already in the
    orientation appropriate to their formula (G is symmetric).
    """
    return ah @ bh + ah @ bl + al @ bh


def pair(v):
    h = q(v)
    l = q(np.asarray(v, dtype=np.float64) - h)
    return h, l


def flush_subnormal(a):
    """Hardware FTZ candidate: set f16 subnormal results to zero."""
    out = np.asarray(a, dtype=np.float64).copy()
    bits = out.astype(np.float16).view(np.uint16)
    out[(bits & 0x7C00) == 0] = 0.0
    return out


def pair_ftz(v):
    h = q(v)
    l = q(np.asarray(v, dtype=np.float64) - h)
    return h, flush_subnormal(l)


def rel_l2(got, ref):
    return float(np.linalg.norm(got - ref) / np.linalg.norm(ref))


def main():
    rng = np.random.Generator(np.random.PCG64(SEED))
    au = rng.standard_normal((N, N))
    av = rng.standard_normal((N, N))
    U, ru = np.linalg.qr(au)
    V, rv = np.linalg.qr(av)
    U = U * np.where(np.diag(ru) < 0, -1.0, 1.0)[None, :]
    V = V * np.where(np.diag(rv) < 0, -1.0, 1.0)[None, :]
    sing = 0.1 + 0.9 * (np.arange(N) + 0.5) / N
    X = U @ np.diag(sing) @ V.T
    X = X / np.linalg.norm(X)
    if abs(np.linalg.norm(X) - 1.0) > 1e-14:
        raise SystemExit("X0 Frobenius normalization failed")

    a16 = np.float16(3.4445)
    b16 = np.float16(-4.7750)
    c16 = np.float16(2.0315)
    a, b, c = (float(x) for x in (a16, b16, c16))
    for v in (a, b, c):
        if not math.isfinite(v):
            raise SystemExit("non-finite coefficient")

    h0 = q(X)
    l0 = q(X - h0)
    p0 = h0.copy()
    b0 = h0 + l0

    op = p0.copy()
    ob = b0.copy()
    oracle_p = np.zeros((STEPS, CELLS))
    oracle_b = np.zeros((STEPS, CELLS))
    # Plain CPU model: exact matmuls, f16 storage at every intermediate.
    pp = p0.copy()
    pred_p = []
    # B3 pair CPU model: B3 three-term matmul, then hi/lo pair at every
    # intermediate. Internal ACC rounding is not modeled (bounded in prereg).
    bh, bl = h0, l0
    pred_b = []
    bfh, bfl = h0, flush_subnormal(l0)
    pred_b_ftz = []
    xlo_bits_by_k = [np.asarray(l0).astype(np.float16).view(np.uint16).reshape(-1).copy()]
    for k in range(1, STEPS + 1):
        # double oracle trajectories from the delivered start bits
        G = op.T @ op
        op = a * op + op @ (b * G + c * (G @ G))
        G = ob.T @ ob
        ob = a * ob + ob @ (b * G + c * (G @ G))
        oracle_p[k - 1] = op.reshape(-1)
        oracle_b[k - 1] = ob.reshape(-1)

        Gp = q(pp.T @ pp)
        Gp2 = q(Gp @ Gp)
        Bp = q(b * Gp + c * Gp2)
        pp = q(a * pp + pp @ Bp)
        pred_p.append(rel_l2(pp, op))

        Gv = mm3(bh.T, bl.T, bh, bl)
        gh, gl = pair(Gv)
        G2v = mm3(gh, gl, gh, gl)
        g2h, g2l = pair(G2v)
        Bv = b * (gh + gl) + c * (g2h + g2l)
        bh_new, bl_new = pair(Bv)
        Xv = a * (bh + bl) + mm3(bh, bl, bh_new, bl_new)
        bh, bl = pair(Xv)
        xlo_bits_by_k.append(
            np.asarray(bl).astype(np.float16).view(np.uint16).reshape(-1).copy())
        pred_b.append(rel_l2(bh + bl, ob))

        Gv = mm3(bfh.T, bfl.T, bfh, bfl)
        gh, gl = pair_ftz(Gv)
        G2v = mm3(gh, gl, gh, gl)
        g2h, g2l = pair_ftz(G2v)
        Bv = b * (gh + gl) + c * (g2h + g2l)
        bh_new, bl_new = pair_ftz(Bv)
        Xv = a * (bfh + bfl) + mm3(bfh, bfl, bh_new, bl_new)
        bfh, bfl = pair_ftz(Xv)
        pred_b_ftz.append(rel_l2(bfh + bfl,
                                   oracle_b[k - 1].reshape(N, N)))

    # sanity: frozen coefficient bit patterns and delivered start
    assert bits(a16)[0] == 0x42E4 and bits(b16)[0] == 0xC4C6
    assert bits(c16)[0] == 0x4010
    assert abs(np.linalg.norm(p0) - 1.0) < 1e-2

    out = [
        "/* Generated by scripts/gen_hmx_ns1_fixture.py — do not hand edit. */",
        "#ifndef HEXATRAIN_HMX_NS1_CASES_H",
        "#define HEXATRAIN_HMX_NS1_CASES_H",
        "#include <stdint.h>",
        "#define HMX_NS1_CELLS 1024",
        "#define HMX_NS1_ITERS 5",
        "#define HMX_NS1_X0_SEED 0x%016XULL" % SEED,
        "#define HMX_NS1_COEFF_A_BITS 0x%04Xu" % bits(a16)[0],
        "#define HMX_NS1_COEFF_B_BITS 0x%04Xu" % bits(b16)[0],
        "#define HMX_NS1_COEFF_C_BITS 0x%04Xu" % bits(c16)[0],
        "",
    ]
    emit_u16("x0_p", p0, out)
    emit_u16("x0_b_hi", h0, out)
    emit_u16("x0_b_lo", l0, out)
    out += [
        "",
        "/* sha256 of x0_p||x0_b_lo (little-endian uint16 bytes). */",
        "/* %s */" % hashlib.sha256(
            (p0.astype("<f2").tobytes() + l0.astype("<f2").tobytes())
        ).hexdigest(),
        "#endif",
        "",
    ]
    (DEST / "hmx_ns1_cases.h").write_text("\n".join(out), encoding="utf-8")

    out = [
        "/* Generated by scripts/gen_hmx_ns1_fixture.py — do not hand edit. */",
        "#ifndef HEXATRAIN_HMX_NS1_EXPECTED_H",
        "#define HEXATRAIN_HMX_NS1_EXPECTED_H",
        "#include \"hmx_ns1_cases.h\"",
        "",
    ]
    emit_double2d("oracle_p", oracle_p, out)
    emit_double2d("oracle_b", oracle_b, out)
    out.append("")
    emit_double1("pred_rel_p", pred_p, out)
    emit_double1("pred_rel_b", pred_b, out)
    emit_double1("pred_rel_b_ftz", pred_b_ftz, out)
    out += ["#endif", ""]
    (DEST / "hmx_ns1_expected.h").write_text("\n".join(out), encoding="utf-8")

    ev = ROOT / "docs" / "evidence" / "ns1-body-0x0C2A600F"
    ev.mkdir(parents=True, exist_ok=True)
    cell_rows = ["k,row,col,cell,lo_bits,class"]
    stat_rows = ["k,zero,subnormal_zero_mantissa_nonzero,total"]
    for k, bs in enumerate(xlo_bits_by_k):
        z = s = 0
        for cell, bv in enumerate(bs.tolist()):
            if (bv & 0x7C00) == 0:
                cls = "zero" if (bv & 0x7FFF) == 0 else "subnormal"
                if cls == "zero":
                    z += 1
                else:
                    s += 1
                cell_rows.append("%d,%d,%d,%d,0x%04x,%s" %
                                 (k, cell // 32, cell % 32, cell, bv, cls))
        stat_rows.append("%d,%d,%d,%d" % (k, z, s, len(bs)))
    (ev / "low-subnormal-cells.csv").write_text(
        "\n".join(cell_rows) + "\n", encoding="utf-8")
    (ev / "low-stats.csv").write_text(
        "\n".join(stat_rows) + "\n", encoding="utf-8")
    assets = {
        "x0_p": p0.astype("<f2").tobytes(),
        "x0_b_lo": l0.astype("<f2").tobytes(),
        "hmx_ns1_cases.h": (DEST / "hmx_ns1_cases.h").read_bytes(),
        "hmx_ns1_expected.h": (DEST / "hmx_ns1_expected.h").read_bytes(),
    }
    (ev / "fixture-digests.csv").write_text(
        "asset,bytes,sha256\n" + "\n".join(
            "%s,%d,%s" % (n, len(blob), hashlib.sha256(blob).hexdigest())
            for n, blob in assets.items()) + "\n", encoding="utf-8")

    print("ns1_x0_seed=0x%016X" % SEED)
    print("ns1_x0_norm=%.17g" % np.linalg.norm(X))
    print("ns1_x0_fro=", np.linalg.norm(X))
    print("ns1_coeff a=%r b=%r c=%r" % (a, b, c))
    print("ns1_coeff_bits=0x%04x,0x%04x,0x%04x" % tuple(bits(z)[0] for z in (a16, b16, c16)))
    print("ns1_pred_rel_p=" + ",".join("%.12g" % x for x in pred_p))
    print("ns1_pred_rel_b=" + ",".join("%.12g" % x for x in pred_b))
    print("ns1_pred_rel_b_ftz=" + ",".join("%.12g" % x for x in pred_b_ftz))
    print("ns1_x0_f16_bytes=%d" % (2 * CELLS))
    print("ns1_x0_hash=sha256(p0||lo)=" +
          hashlib.sha256(p0.astype("<f2").tobytes() + l0.astype("<f2").tobytes()).hexdigest())


if __name__ == "__main__":
    main()
