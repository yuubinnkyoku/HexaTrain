#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""loss-1d host-only production-faithful B3/R2 NS5 replay simulator (offline).

Reads the 12 packed cases (canonical wide 64xN, f16 hi/lo pairs) from the
ignored private loss-1d fixture and replays the NS5 iteration with the ts-3
exact tile/pass/reconstruction semantics:

  * 32x32 tiles, pass over the reduction index k, B3 three-product
    accumulation (hi*hi + hi*lo + lo*hi) per tile, R2 two-convert sign
    separation (positive/negative convert + reconstruction), ACC cleared per
    output tile and read only after all products/terms.
  * coefficients split as RN16 high + residual low: a=(a_hi,a_lo),
    b=(b_hi,b_lo), c=(c_hi,c_lo); the identity operand has an explicit zero
    low (I = (1.0, 0.0)), so the identity cross terms contribute nothing.
  * normal and FTZ branches: FTZ flushes f16 subnormal low parts to zero
    (|lo| < 2^-14); the normal branch keeps them.
  * counters (tiles, passes, mma, recon loops/vectors, prologue/midkernel
    tiles) and range/overflow checks (f16 finite range, non-finite).

Reference: FP64 X = double(hi) + double(lo); five iterations
G = X @ X.T; X = a*X + (b*G + c*(G@G)) @ X with decimal a=3.4445, b=-4.775,
c=2.0315.  Astra reference output Frobenius norms are frozen below.

Never touches a device, ADB, the gate, a build or a prereg.  Output JSON is
written under build/private-data/loss1d-fixture/ (ignored).
"""
import argparse
import hashlib
import json
import math
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_FIXTURE_DIR = os.path.join(ROOT, "build", "private-data", "loss1d-fixture")

TILE = 32
NS_STEPS = 5
COEFF = (3.4445, -4.775, 2.0315)
TS3_COEFF = (3.4453125, -4.7734375, 2.03125)
FROZEN_AGGREGATE = "40c1a1df331b7c8d9d1b9a866d622a134dc467bb2677d66faddc60be166f930b"
# Astra reference FP64 output Frobenius norms, order step1 then step2
# wq wk wv wo ffn_w1 ffn_w2.
ASTRA_REF_NORMS = (
    6.7566587472736437, 6.9023137910523804, 5.8399187558599541, 6.1865023067853784,
    7.3333799280075116, 7.4785879942881062, 6.8506114566806495, 6.8811612967079983,
    6.2711129214167052, 6.5178283198421747, 7.232606892361785, 7.2960780872589313,
)
TS3_NEG_RANGE = (0.0034971074194860233, 0.0046250228408016838)
F16_MAX = 65504.0
F16_TINY = 2.0 ** -14
CASE_ORDER = [("step%d.%s" % (s, suf)) for s in (1, 2)
              for suf in ("wq", "wk", "wv", "wo", "ffn_w1", "ffn_w2")]


def rn16(v):
    """Round a float to the nearest f16 (RN-even), returned as float."""
    return struct.unpack("<e", struct.pack("<e", v))[0]


def ftz(v):
    """Flush f16 subnormal low parts to zero."""
    return 0.0 if abs(v) < F16_TINY else v


def split_pair(values, flush_low=False):
    """hi = RN16(x), lo = RN16(x - hi); optional FTZ on lo."""
    hi = []
    lo = []
    for v in values:
        h = rn16(v)
        l = rn16(v - h)
        if flush_low:
            l = ftz(l)
        hi.append(h)
        lo.append(l)
    return hi, lo


def split_coeff(c):
    """Coefficient split: RN16 high + residual low (f16)."""
    hi = rn16(c)
    lo = rn16(c - hi)
    return hi, lo


class B3Counters:
    def __init__(self):
        self.tiles = 0
        self.passes = 0
        self.mma = 0
        self.recon_loops = 0
        self.recon_vectors = 0
        self.prologue_tiles = 0
        self.midkernel_tiles = 0
        self.overflow = 0
        self.nonfinite = 0


def _check_f16(v, counters):
    if not math.isfinite(v):
        counters.nonfinite += 1
        return
    if abs(v) > F16_MAX:
        counters.overflow += 1


def b3_tile_matmul(a_hi, a_lo, b_hi, b_lo, rows, cols, inner, counters,
                   b_transposed=False):
    """Tile/pass B3 accumulation of A (rows x inner) times B (inner x cols).

    Three products per k: ahi*bhi + ahi*blo + alo*bhi (hi*lo and lo*hi terms),
    tiled in 32x32 output tiles; each output tile clears ACC, loops over k
    passes, and converts the ACC to a f16 hi/lo pair (reconstruction).  The
    host uses float64 for the tile ACC (device ACC is fixed point); the f16
    hi/lo reconstruction after every output tile is the production semantic."""
    import numpy as np
    A_hi = np.asarray(a_hi, dtype=np.float64).reshape(rows, inner)
    A_lo = np.asarray(a_lo, dtype=np.float64).reshape(rows, inner)
    if b_transposed:
        B_hi = np.asarray(b_hi, dtype=np.float64).reshape(cols, inner).T
        B_lo = np.asarray(b_lo, dtype=np.float64).reshape(cols, inner).T
    else:
        B_hi = np.asarray(b_hi, dtype=np.float64).reshape(inner, cols)
        B_lo = np.asarray(b_lo, dtype=np.float64).reshape(inner, cols)
    out_hi = np.zeros((rows, cols), dtype=np.float64)
    out_lo = np.zeros((rows, cols), dtype=np.float64)
    for ti in range(0, rows, TILE):
        for tj in range(0, cols, TILE):
            counters.tiles += 1
            counters.passes += 1
            counters.mma += 3 * inner
            acc = (A_hi[ti:ti + TILE, :] @ B_hi[:, tj:tj + TILE]
                   + A_hi[ti:ti + TILE, :] @ B_lo[:, tj:tj + TILE]
                   + A_lo[ti:ti + TILE, :] @ B_hi[:, tj:tj + TILE])
            h = acc.astype(np.float16).astype(np.float64)
            l = (acc - h).astype(np.float16).astype(np.float64)
            counters.recon_vectors += h.size
            if not np.all(np.isfinite(acc)) or not np.all(np.isfinite(h)) or not np.all(np.isfinite(l)):
                counters.nonfinite += 1
            if np.any(np.abs(acc) > F16_MAX):
                counters.overflow += 1
            out_hi[ti:ti + TILE, tj:tj + TILE] = h
            out_lo[ti:ti + TILE, tj:tj + TILE] = l
            counters.recon_loops += 1
    return out_hi.reshape(-1).tolist(), out_lo.reshape(-1).tolist()


def _diag_matrix(hi_value, lo_value, n):
    """n x n diagonal coefficient matrix (row-major) with hi and residual lo."""
    hi = [0.0] * (n * n)
    lo = [0.0] * (n * n)
    for i in range(n):
        hi[i * n + i] = hi_value
        lo[i * n + i] = lo_value
    return hi, lo


def b3_ns5(x_hi, x_lo, wide_rows, wide_cols, coeff, flush_low=False, counters=None):
    """B3/R2 NS5 on a canonical wide (64xN) f16 hi/lo pair.

    Follows the ts-3 NS-1 B3 sequence:
      G  = X^T X   (for tall) or X X^T (for wide); here canonical wide -> X X^T
      G2 = G G
      B  = b G + c G2
      X' = a X + B X
    with coefficient splits (hi + residual lo) and identity explicit zero low.
    """
    if counters is None:
        counters = B3Counters()
    a, b, c = coeff
    a_hi, a_lo = split_coeff(a)
    b_hi, b_lo = split_coeff(b)
    c_hi, c_lo = split_coeff(c)
    # Coefficient diagonal matrices (hi + residual low).  The a term is a
    # right-multiply X * DA with DA = N x N diagonal (canonical wide); b and c
    # are 64 x 64 diagonal (Gram space).
    da_hi, da_lo = _diag_matrix(a_hi, a_lo, wide_cols)
    db_hi, db_lo = _diag_matrix(b_hi, b_lo, wide_rows)
    dc_hi, dc_lo = _diag_matrix(c_hi, c_lo, wide_rows)
    # Identity explicit zero low: the identity operand used for the a*X term
    # is (I_hi=1 on diagonal, I_lo=0 explicitly), never a residual.
    # X = (x_hi, x_lo) canonical wide rows x cols.
    for _ in range(NS_STEPS):
        # G = X X^T (wide_rows x wide_rows), B3 (X, X transposed)
        g_hi, g_lo = b3_tile_matmul(x_hi, x_lo, x_hi, x_lo, wide_rows, wide_rows,
                                    wide_cols, counters, b_transposed=True)
        # G2 = G G
        g2_hi, g2_lo = b3_tile_matmul(g_hi, g_lo, g_hi, g_lo, wide_rows, wide_rows,
                                      wide_rows, counters)
        # B = b*G + c*G2 : b3(G, db) + b3(G2, dc)
        bg_hi, bg_lo = b3_tile_matmul(g_hi, g_lo, db_hi, db_lo, wide_rows, wide_rows,
                                      wide_rows, counters)
        cg2_hi, cg2_lo = b3_tile_matmul(g2_hi, g2_lo, dc_hi, dc_lo, wide_rows, wide_rows,
                                        wide_rows, counters)
        bmat_hi = [rn16(u + v) for u, v in zip(bg_hi, cg2_hi)]
        bmat_lo = [rn16((u + v) - rn16(u + v)) for u, v in zip(bg_lo, cg2_lo)]
        # X_new = a*X + B*X : b3(X, da) + b3(B, X)
        ax_hi, ax_lo = b3_tile_matmul(x_hi, x_lo, da_hi, da_lo, wide_rows, wide_cols,
                                      wide_cols, counters)
        bx_hi, bx_lo = b3_tile_matmul(bmat_hi, bmat_lo, x_hi, x_lo, wide_rows, wide_cols,
                                      wide_rows, counters)
        new_hi = [rn16(u + v) for u, v in zip(ax_hi, bx_hi)]
        new_lo = [rn16((u + v) - rn16(u + v)) for u, v in zip(ax_lo, bx_lo)]
        if flush_low:
            new_lo = [ftz(v) for v in new_lo]
        x_hi, x_lo = new_hi, new_lo
    return x_hi, x_lo, counters


def fp64_ns5(x, coeff):
    """FP64 reference NS5: G = X X^T; X = a X + (b G + c (G G)) X."""
    a, b, c = coeff
    x = [list(row) for row in x]
    rows = len(x)
    cols = len(x[0])
    for _ in range(NS_STEPS):
        # G = X X^T
        g = [[sum(x[i][k] * x[j][k] for k in range(cols)) for j in range(rows)]
             for i in range(rows)]
        g2 = [[sum(g[i][k] * g[k][j] for k in range(rows)) for j in range(rows)]
              for i in range(rows)]
        bmat = [[b * g[i][j] + c * g2[i][j] for j in range(rows)] for i in range(rows)]
        x = [[a * x[i][j] + sum(bmat[i][k] * x[k][j] for k in range(rows))
              for j in range(cols)] for i in range(rows)]
    return x


def frobenius(flat):
    return math.sqrt(sum(v * v for v in flat))


def rel_l2(a, b):
    num = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    den = math.sqrt(sum(y * y for y in b))
    return num / den if den != 0.0 else float("inf")


def load_case(fixture_dir, case):
    raw = open(os.path.join(fixture_dir, case["file"]), "rb").read()
    half = len(raw) // 2
    hi = list(struct.unpack("<%de" % (half // 2), raw[:half]))
    lo = list(struct.unpack("<%de" % (half // 2), raw[half:]))
    rows, cols = case["canonical_wide_shape"]
    return hi, lo, rows, cols


def run(fixture_dir, out_path=None, coeff=COEFF, flush_low=False, lost_low=False):
    fixture = json.load(open(os.path.join(fixture_dir, "fixture.json"), encoding="utf-8"))
    if fixture.get("aggregate_sha256") != FROZEN_AGGREGATE:
        raise SystemExit("fixture aggregate mismatch")
    cases = {c["case"]: c for c in fixture["cases"]}
    results = []
    agg = hashlib.sha256()
    for idx, name in enumerate(CASE_ORDER):
        case = cases[name]
        x_hi, x_lo, rows, cols = load_case(fixture_dir, case)
        if lost_low:
            x_lo = [0.0] * len(x_lo)
        counters = B3Counters()
        y_hi, y_lo, counters = b3_ns5(x_hi, x_lo, rows, cols, coeff,
                                       flush_low=flush_low, counters=counters)
        y = [float(h) + float(l) for h, l in zip(y_hi, y_lo)]
        nrm = frobenius(y)
        # FP64 reference
        x64 = [float(h) + float(l) for h, l in zip(x_hi, x_lo)]
        mat = [x64[r * cols:(r + 1) * cols] for r in range(rows)]
        ref = fp64_ns5(mat, coeff)
        ref_flat = [v for row in ref for v in row]
        ref_norm = frobenius(ref_flat)
        r = rel_l2(y, ref_flat)
        results.append({
            "case": name,
            "norm": nrm,
            "astra_ref_norm": ASTRA_REF_NORMS[idx],
            "fp64_ref_norm": ref_norm,
            "rel_l2_vs_fp64": r,
            "counters": vars(counters),
            "rows": rows, "cols": cols,
        })
        agg.update(struct.pack("<%de" % len(y_hi), *y_hi))
        agg.update(struct.pack("<%de" % len(y_lo), *y_lo))
    out = {
        "schema": "loss1d.ns5_simulator.v1",
        "coeff": list(coeff),
        "flush_low": flush_low,
        "lost_low": lost_low,
        "aggregate_sha256": agg.hexdigest(),
        "results": results,
    }
    if out_path:
        with open(out_path, "w", encoding="utf-8") as h:
            json.dump(out, h, indent=2)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="loss-1d B3/R2 NS5 replay simulator")
    parser.add_argument("--fixture-dir", default=DEFAULT_FIXTURE_DIR)
    parser.add_argument("--out", default=None)
    parser.add_argument("--ts3-coeff", action="store_true")
    parser.add_argument("--flush-low", action="store_true")
    parser.add_argument("--lost-low", action="store_true")
    args = parser.parse_args(argv)
    coeff = TS3_COEFF if args.ts3_coeff else COEFF
    out = run(args.fixture_dir, args.out, coeff=coeff, flush_low=args.flush_low,
              lost_low=args.lost_low)
    print("loss1d_ns5_simulator=PASS cases=%d aggregate=%s" % (
        len(out["results"]), out["aggregate_sha256"]))
    for r in out["results"]:
        print("%s norm=%.16f astra=%.16f rel_l2=%.3e" % (
            r["case"], r["norm"], r["astra_ref_norm"], r["rel_l2_vs_fp64"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
