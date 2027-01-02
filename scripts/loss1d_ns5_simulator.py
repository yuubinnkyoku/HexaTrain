#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""loss-1d host-only production-faithful B3/R2 NS5 replay simulator (offline).

Reads the 12 packed cases (canonical wide 64xN, f16 hi/lo pairs) from the
ignored private loss-1d fixture and replays the NS5 iteration with the ts-3
exact tile/pass/reconstruction semantics (hmx_mode54_ts3.h L74-116, L200-205,
hmx_ns1_read_pair):

  * four chains per iteration, each accumulating its terms into the SAME ACC
    and doing ONE read_pair (split) per output tile:
      G    = split( B3(X, X^T) )
      G2   = split( B3(G, G) )
      poly = split( sc(G, b) + sc(G2, c) )      # two terms, same ACC
      next = split( sc(X, a) + B3(poly, X) )    # two terms, same ACC
    where B3(A,B) = Ah@Bh + Ah@Bl + Al@Bh (raw B3, no lo*lo) and
    sc(A,d) = Ah*dh + Ah*dl + Al*dh (coefficient split diagonal; the low
    diagonal is applied ONLY on matching tiles; the identity low is zero).
  * 32x32 output tiles; every term counts its physical 32x32 K slices
    (including zero diagonal tiles); one read_pair per output tile.
  * normal and FTZ branches: FTZ flushes f16 subnormal low parts to zero at
    every declared split boundary.
  * modeled vs actual counters are kept separate.

Reference (nominal, original input): FP64 X = double(hi) + double(lo); five
iterations G = X @ X.T; X = a*X + (b*G + c*(G@G)) @ X with decimal a=3.4445,
b=-4.775, c=2.0315.  All variants compare against this SAME nominal FP64
reference on the original input (never an altered input or coefficient).

Never touches a device, ADB, the gate, a build or a prereg.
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
# Astra independent normal-branch relL2 (order step1 then step2 wq wk wv wo
# ffn_w1 ffn_w2).
ASTRA_NORMAL_REL_L2 = (
    7.837482898e-6, 7.131909109e-6, 1.597770158e-5, 1.377146819e-5, 6.16419683e-6, 7.14077228e-6,
    5.875462955e-6, 6.450189582e-6, 1.224901922e-5, 1.067835194e-5, 6.118385516e-6, 6.069585443e-6,
)
TS3_NEG_RANGE = (0.0034971074194860233, 0.0046250228408016838)
F16_MAX = 65504.0
F16_TINY = 2.0 ** -14
# Scaled converter (hmx_ns1_read_pair): two convert_and_read with /64 RN16 and
# a plain -high*identity MMA between: R(t) = RN16(RN16(64*t)/64).
SCALE = 64.0
ASTRA_SCALED_REL_L2 = (
    7.8804970486241486e-06, 7.7086417630786667e-06, 1.5842013548067648e-05, 1.3712187967370093e-05,
    6.2809716271773282e-06, 7.2390146652336894e-06, 6.2049883552543548e-06, 6.2751256217514545e-06,
    1.2083312808915161e-05, 1.0705580909886559e-05, 6.026846090646296e-06, 6.1112065968555361e-06,
)
# Exact DSP EXPECT counters derived from hmx_mode54_ts3.h / hmx_mode51_ns.h /
# hmx_mode50_rs.h (per case, 5 iterations):
#   square (64x64): 240 K slices, 80 pairs, 80 plain subtraction MMA, 160
#   convert_and_read; wide (64x128): 440 K slices, 100 pairs, 100 plain MMA,
#   200 convert_and_read.
# Per output tile per chain: clear_acc (mx 1, sync 1); per term per K slice
# b3_add (prologue 5 tiles/80 vectors, midkernel 3 tiles/48 vectors, mma_b3 3,
# sync 6); read_pair = 2 convert_and_read (cvt 2, store 2, sync 2, recon_loops
# 1, recon_vectors 16 each) + plain_add (mma_plain 1, sync 2).
def dsp_expect(square):
    tiles_per_iter = 16 if square else 20
    slices_per_iter = 48 if square else 88
    iters = NS_STEPS
    tiles = tiles_per_iter * iters
    slices = slices_per_iter * iters
    pairs = tiles
    return {
        "actual_output_tiles": tiles,
        "actual_slices": slices,
        "actual_read_pairs": pairs,
        "plain_sub_mma": pairs,
        "convert_and_read": 2 * pairs,
        "mx": tiles,
        "mma_b3": 3 * slices,
        "mma_plain": pairs,
        "mma": 3 * slices + pairs,
        "prologue_tiles": 5 * slices,
        "prologue_vectors": 80 * slices,
        "midkernel_tiles": 3 * slices,
        "midkernel_vectors": 48 * slices,
        "cvt": 4 * pairs,
        "store": 4 * pairs,
        "recon_loops": 2 * pairs,
        "recon_vectors": 32 * pairs,
        "sync": tiles * 7 + slices * 6,
    }


CASE_ORDER = [("step%d.%s" % (s, suf)) for s in (1, 2)
              for suf in ("wq", "wk", "wv", "wo", "ffn_w1", "ffn_w2")]


def rn16(v):
    """Round a float to the nearest f16 (RN-even), returned as float."""
    return struct.unpack("<e", struct.pack("<e", v))[0]


def ftz(v):
    """Flush f16 subnormal low parts to zero."""
    return 0.0 if abs(v) < F16_TINY else v


def r_scaled(t):
    """Scaled converter R(t) = RN16(RN16(64*t)/64)."""
    return rn16(rn16(SCALE * t) / SCALE)


def split_pair_scaled(values, flush_low=False):
    """Scaled converter read_pair: high = R(acc), low = R(acc - high)."""
    hi = []
    lo = []
    for v in values:
        h = r_scaled(v)
        l = r_scaled(v - h)
        if flush_low:
            l = ftz(l)
        hi.append(h)
        lo.append(l)
    return hi, lo


def split_pair(values, flush_low=False):
    """hi = RN16(x), lo = RN16(x - hi); optional FTZ on lo at the boundary."""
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


class Counters:
    """Modeled (semantic) and actual (physical slice) counters."""

    def __init__(self):
        # actual physical 32x32 K slices, each term (incl. zero diagonal tiles)
        self.actual_slices = 0
        self.actual_b3_mma = 0        # 3 per B3 slice
        self.actual_sc_mma = 0        # 3 per sc slice (Ah*dh + Ah*dl + Al*dh)
        self.actual_read_pairs = 0    # one per output tile per chain
        self.actual_output_tiles = 0
        # DSP EXPECT counters (derived from the handler, see dsp_expect())
        self.mx = 0
        self.mma_b3 = 0
        self.mma_plain = 0
        self.mma = 0
        self.prologue_tiles = 0
        self.prologue_vectors = 0
        self.midkernel_tiles = 0
        self.midkernel_vectors = 0
        self.cvt = 0
        self.store = 0
        self.recon_loops = 0
        self.recon_vectors = 0
        self.sync = 0
        self.convert_and_read = 0
        self.plain_sub_mma = 0
        # modeled (semantic) counters
        self.modeled_chains = 0
        self.modeled_terms = 0
        self.modeled_tiles = 0
        self.overflow = 0
        self.nonfinite = 0


def _check_tile(acc, h, l, counters):
    import numpy as np
    if not np.all(np.isfinite(acc)) or not np.all(np.isfinite(h)) or not np.all(np.isfinite(l)):
        counters.nonfinite += 1
    if np.any(np.abs(acc) > F16_MAX):
        counters.overflow += 1


def _slice_tile(a_hi, a_lo, rows, inner, r0, k0, transpose):
    """Return a 32x32 (or remainder) tile of A (rows x inner), rows [r0,r0+32),
    inner [k0,k0+32).  transpose=True means A is stored as (inner x rows)."""
    import numpy as np
    if transpose:
        return a_hi[k0:k0 + TILE, r0:r0 + TILE].T, a_lo[k0:k0 + TILE, r0:r0 + TILE].T
    return a_hi[r0:r0 + TILE, k0:k0 + TILE], a_lo[r0:r0 + TILE, k0:k0 + TILE]


def b3_tile(A_hi, A_lo, B_hi, B_lo, transpose_a, transpose_b, counters, ftz_boundary=False,
            scaled=False):
    """Raw B3(A,B) = Ah@Bh + Ah@Bl + Al@Bh over 32x32 output tiles and K slices.

    Physical: for every output tile (r0,c0) and every K slice (k0) one 32x32
    tile product per B3 term (3 terms) is issued; ACC is cleared per output
    tile and split ONCE at the end (read_pair)."""
    import numpy as np
    rows, inner = A_hi.shape[0], (A_hi.shape[1] if not transpose_a else A_hi.shape[0])
    if transpose_b:
        cols = B_hi.shape[0]
    else:
        cols = B_hi.shape[1]
    out_hi = np.zeros((rows, cols), dtype=np.float64)
    out_lo = np.zeros((rows, cols), dtype=np.float64)
    for r0 in range(0, rows, TILE):
        for c0 in range(0, cols, TILE):
            acc = np.zeros((min(TILE, rows - r0), min(TILE, cols - c0)), dtype=np.float64)
            for k0 in range(0, inner, TILE):
                # one physical slice per K block; 3 B3 term products
                counters.actual_slices += 1
                counters.actual_b3_mma += 3
                counters.mma_b3 += 3
                counters.mma += 3
                counters.prologue_tiles += 5
                counters.prologue_vectors += 80
                counters.midkernel_tiles += 3
                counters.midkernel_vectors += 48
                counters.sync += 6
                ah, al = _slice_tile(A_hi, A_lo, rows, inner, r0, k0, transpose_a)
                if transpose_b:
                    # B stored as (cols x inner); B^T slice = B[c0:c0+32, k0:k0+32]^T
                    bh, bl = B_hi[c0:c0 + TILE, k0:k0 + TILE].T, B_lo[c0:c0 + TILE, k0:k0 + TILE].T
                else:
                    bh, bl = B_hi[k0:k0 + TILE, c0:c0 + TILE], B_lo[k0:k0 + TILE, c0:c0 + TILE]
                acc += ah @ bh + ah @ bl + al @ bh
            h, l = _finalize_acc(acc, counters, ftz_boundary, scaled)
            out_hi[r0:r0 + TILE, c0:c0 + TILE] = h
            out_lo[r0:r0 + TILE, c0:c0 + TILE] = l
    return out_hi, out_lo


def sc_diag_tile(A_hi, A_lo, rows, cols, d_hi, d_lo, counters, ftz_boundary=False,
                 accumulate_into=None):
    """sc(A, d) = Ah*dh + Ah*dl + Al*dh where d is a diagonal coefficient.

    The diagonal low is applied ONLY on matching tiles (k block == output
    column block); the identity low is zero.  Every physical 32x32 K slice is
    counted, including zero diagonal tiles.  If `accumulate_into` is given the
    result is added into that ACC (same-ACC chain term) and split once at the
    end by the caller; otherwise it splits per output tile (read_pair)."""
    import numpy as np
    out_hi = np.zeros((rows, cols), dtype=np.float64) if accumulate_into is None else None
    out_lo = np.zeros((rows, cols), dtype=np.float64) if accumulate_into is None else None
    for r0 in range(0, rows, TILE):
        for c0 in range(0, cols, TILE):
            if accumulate_into is not None:
                acc = accumulate_into[r0:r0 + TILE, c0:c0 + TILE]
            else:
                acc = np.zeros((min(TILE, rows - r0), min(TILE, cols - c0)), dtype=np.float64)
            for k0 in range(0, inner_count(cols), TILE):
                counters.actual_slices += 1
                counters.actual_sc_mma += 3
                ah = A_hi[r0:r0 + TILE, k0:k0 + TILE]
                al = A_lo[r0:r0 + TILE, k0:k0 + TILE]
                matching = (k0 == c0)
                if matching:
                    # diagonal block: d_hi and d_lo (residual) are the diagonal
                    # entries of the coefficient matrix; off-diagonal zeros.
                    n = min(TILE, cols - c0)
                    dh = np.zeros((n, n), dtype=np.float64)
                    dl = np.zeros((n, n), dtype=np.float64)
                    np.fill_diagonal(dh, d_hi)
                    np.fill_diagonal(dl, d_lo)
                    acc += ah @ dh + ah @ dl + al @ dh
                # non-matching diagonal tiles contribute zero (still counted)
            if accumulate_into is None:
                h = acc.astype(np.float16).astype(np.float64)
                l = (acc - h).astype(np.float16).astype(np.float64)
                if ftz_boundary:
                    l = np.where(np.abs(l) < F16_TINY, 0.0, l)
                _check_tile(acc, h, l, counters)
                counters.actual_output_tiles += 1
                counters.actual_read_pairs += 1
                out_hi[r0:r0 + TILE, c0:c0 + TILE] = h
                out_lo[r0:r0 + TILE, c0:c0 + TILE] = l
    if accumulate_into is not None:
        return accumulate_into
    return out_hi, out_lo


def inner_count(cols):
    return cols


def _conv_array(v):
    """Elementwise R(t) = RN16(RN16(64*t)/64) for a numpy array."""
    import numpy as np
    inner = (v * SCALE).astype(np.float16).astype(np.float64)
    return (inner / SCALE).astype(np.float16).astype(np.float64)


def _finalize_acc(acc, counters, ftz_boundary=False, scaled=False):
    import numpy as np
    if scaled:
        h = _conv_array(acc)
        l = _conv_array(acc - h)
    else:
        h = acc.astype(np.float16).astype(np.float64)
        l = (acc - h).astype(np.float16).astype(np.float64)
    if ftz_boundary:
        l = np.where(np.abs(l) < F16_TINY, 0.0, l)
    _check_tile(acc, h, l, counters)
    counters.actual_output_tiles += 1
    counters.actual_read_pairs += 1
    # clear_acc (mx 1, sync 1) + read_pair: 2 convert_and_read (cvt 2, store 2,
    # sync 2, recon_loops 1, recon_vectors 16 each) + plain_add (mma_plain 1,
    # sync 2)
    counters.mx += 1
    counters.sync += 1
    counters.convert_and_read += 2
    counters.cvt += 4
    counters.store += 4
    counters.recon_loops += 2
    counters.recon_vectors += 32
    counters.mma_plain += 1
    counters.mma += 1
    counters.plain_sub_mma += 1
    counters.sync += 6
    return h, l


def chain_two_terms(rows, cols, terms, counters, ftz_boundary=False, scaled=False):
    """One chain with two terms in the SAME ACC; split ONCE per output tile.

    terms: list of ("b3", A_hi, A_lo, B_hi, B_lo, transpose_a, transpose_b)
           or ("sc", A_hi, A_lo, d_hi, d_lo)
    The ACC is cleared per output tile; each term issues its physical 32x32
    K slices; one read_pair per output tile at the end."""
    import numpy as np
    out_hi = np.zeros((rows, cols), dtype=np.float64)
    out_lo = np.zeros((rows, cols), dtype=np.float64)
    counters.modeled_terms += len(terms)
    for r0 in range(0, rows, TILE):
        for c0 in range(0, cols, TILE):
            acc = np.zeros((min(TILE, rows - r0), min(TILE, cols - c0)), dtype=np.float64)
            for term in terms:
                if term[0] == "b3":
                    _, A_hi, A_lo, B_hi, B_lo, ta, tb = term
                    inner = A_hi.shape[1] if not ta else A_hi.shape[0]
                    for k0 in range(0, inner, TILE):
                        counters.actual_slices += 1
                        counters.actual_b3_mma += 3
                        counters.mma_b3 += 3
                        counters.mma += 3
                        counters.prologue_tiles += 5
                        counters.prologue_vectors += 80
                        counters.midkernel_tiles += 3
                        counters.midkernel_vectors += 48
                        counters.sync += 6
                        ah, al = _slice_tile(A_hi, A_lo, A_hi.shape[0], inner, r0, k0, ta)
                        if tb:
                            bh = B_hi[c0:c0 + TILE, k0:k0 + TILE].T
                            bl = B_lo[c0:c0 + TILE, k0:k0 + TILE].T
                        else:
                            bh = B_hi[k0:k0 + TILE, c0:c0 + TILE]
                            bl = B_lo[k0:k0 + TILE, c0:c0 + TILE]
                        acc += ah @ bh + ah @ bl + al @ bh
                else:
                    _, A_hi, A_lo, d_hi, d_lo = term
                    for k0 in range(0, cols, TILE):
                        counters.actual_slices += 1
                        counters.actual_sc_mma += 3
                        counters.mma_b3 += 3
                        counters.mma += 3
                        counters.prologue_tiles += 5
                        counters.prologue_vectors += 80
                        counters.midkernel_tiles += 3
                        counters.midkernel_vectors += 48
                        counters.sync += 6
                        ah = A_hi[r0:r0 + TILE, k0:k0 + TILE]
                        al = A_lo[r0:r0 + TILE, k0:k0 + TILE]
                        if k0 == c0:
                            n = min(TILE, cols - c0)
                            dh = np.zeros((n, n), dtype=np.float64)
                            dl = np.zeros((n, n), dtype=np.float64)
                            np.fill_diagonal(dh, d_hi)
                            np.fill_diagonal(dl, d_lo)
                            acc += ah @ dh + ah @ dl + al @ dh
            h, l = _finalize_acc(acc, counters, ftz_boundary, scaled)
            out_hi[r0:r0 + TILE, c0:c0 + TILE] = h
            out_lo[r0:r0 + TILE, c0:c0 + TILE] = l
    return out_hi, out_lo


def b3_ns5(x_hi, x_lo, wide_rows, wide_cols, coeff, flush_low=False, counters=None,
           scaled=False):
    """B3/R2 NS5 on a canonical wide (64xN) f16 hi/lo pair.

    Four chains per iteration (ts-3 mode54 L200-205):
      G    = split(B3(X, X^T))
      G2   = split(B3(G, G))
      poly = split(sc(G, b) + sc(G2, c))
      next = split(sc(X, a) + B3(poly, X))
    """
    import numpy as np
    if counters is None:
        counters = Counters()
    a, b, c = coeff
    a_hi, a_lo = split_coeff(a)
    b_hi, b_lo = split_coeff(b)
    c_hi, c_lo = split_coeff(c)
    X_hi = np.asarray(x_hi, dtype=np.float64).reshape(wide_rows, wide_cols)
    X_lo = np.asarray(x_lo, dtype=np.float64).reshape(wide_rows, wide_cols)
    for _ in range(NS_STEPS):
        counters.modeled_chains += 4
        counters.modeled_terms += 2  # G and G2 each have one semantic term
        # G = B3(X, X^T)  (X X^T, 64x64)
        G_hi, G_lo = b3_tile(X_hi, X_lo, X_hi, X_lo, False, True, counters, flush_low, scaled)
        # G2 = B3(G, G)
        G2_hi, G2_lo = b3_tile(G_hi, G_lo, G_hi, G_lo, False, False, counters, flush_low, scaled)
        # poly = sc(G, b) + sc(G2, c)  (same ACC, split once)
        poly_hi, poly_lo = chain_two_terms(wide_rows, wide_rows, [
            ("sc", G_hi, G_lo, b_hi, b_lo),
            ("sc", G2_hi, G2_lo, c_hi, c_lo),
        ], counters, flush_low, scaled)
        # next = sc(X, a) + B3(poly, X)  (same ACC, split once)
        nxt_hi, nxt_lo = chain_two_terms(wide_rows, wide_cols, [
            ("sc", X_hi, X_lo, a_hi, a_lo),
            ("b3", poly_hi, poly_lo, X_hi, X_lo, False, False),
        ], counters, flush_low, scaled)
        X_hi, X_lo = nxt_hi, nxt_lo
    return X_hi.reshape(-1).tolist(), X_lo.reshape(-1).tolist(), counters


def fp64_ns5(x, coeff):
    """FP64 reference NS5: G = X X^T; X = a X + (b G + c (G G)) X."""
    a, b, c = coeff
    x = [list(row) for row in x]
    rows = len(x)
    cols = len(x[0])
    for _ in range(NS_STEPS):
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


def nominal_fp64_ref(x_hi, x_lo, rows, cols):
    """Nominal FP64 reference on the ORIGINAL input x = double(hi)+double(lo)."""
    x64 = [float(h) + float(l) for h, l in zip(x_hi, x_lo)]
    mat = [x64[r * cols:(r + 1) * cols] for r in range(rows)]
    ref = fp64_ns5(mat, COEFF)
    return [v for row in ref for v in row]


def run(fixture_dir, out_path=None, coeff=COEFF, flush_low=False, lost_low=False,
        scaled=False):
    fixture = json.load(open(os.path.join(fixture_dir, "fixture.json"), encoding="utf-8"))
    if fixture.get("aggregate_sha256") != FROZEN_AGGREGATE:
        raise SystemExit("fixture aggregate mismatch")
    cases = {c["case"]: c for c in fixture["cases"]}
    results = []
    out_bytes = []
    agg = hashlib.sha256()
    for idx, name in enumerate(CASE_ORDER):
        case = cases[name]
        x_hi, x_lo, rows, cols = load_case(fixture_dir, case)
        counters = Counters()
        sim_hi = x_hi
        sim_lo = [0.0] * len(x_lo) if lost_low else x_lo
        y_hi, y_lo, counters = b3_ns5(sim_hi, sim_lo, rows, cols, coeff,
                                       flush_low=flush_low, counters=counters, scaled=scaled)
        y = [float(h) + float(l) for h, l in zip(y_hi, y_lo)]
        nrm = frobenius(y)
        # All variants compare the SAME nominal FP64 reference on the original
        # input (never an altered input or coefficient).
        ref_flat = nominal_fp64_ref(x_hi, x_lo, rows, cols)
        ref_norm = frobenius(ref_flat)
        r = rel_l2(y, ref_flat)
        results.append({
            "case": name,
            "norm": nrm,
            "astra_ref_norm": ASTRA_REF_NORMS[idx],
            "fp64_ref_norm": ref_norm,
            "rel_l2_vs_fp64": r,
            "astra_normal_rel_l2": ASTRA_NORMAL_REL_L2[idx],
            "astra_scaled_rel_l2": ASTRA_SCALED_REL_L2[idx],
            "counters": vars(counters),
            "rows": rows, "cols": cols,
        })
        agg.update(struct.pack("<%de" % len(y_hi), *y_hi))
        agg.update(struct.pack("<%de" % len(y_lo), *y_lo))
        # keep the per-case output hi/lo bytes for optional private export
        out_bytes.append((struct.pack("<%de" % len(y_hi), *y_hi),
                          struct.pack("<%de" % len(y_lo), *y_lo), rows, cols))
    out = {
        "schema": "loss1d.ns5_simulator.v1",
        "coeff": list(coeff),
        "flush_low": flush_low,
        "lost_low": lost_low,
        "scaled": scaled,
        "aggregate_sha256": agg.hexdigest(),
        "results": results,
    }
    if out_path:
        with open(out_path, "w", encoding="utf-8") as h:
            json.dump(out, h, indent=2)
        # Also write the raw output hi/lo bytes (12 cases, canonical wide) for
        # the host report test: <out_path>.hi_lo.bin (hi then lo per case, LE).
        with open(out_path + ".hi_lo.bin", "wb") as h:
            for hi_b, lo_b, _r, _c in out_bytes:
                h.write(hi_b); h.write(lo_b)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="loss-1d B3/R2 NS5 replay simulator")
    parser.add_argument("--fixture-dir", default=DEFAULT_FIXTURE_DIR)
    parser.add_argument("--out", default=None)
    parser.add_argument("--ts3-coeff", action="store_true")
    parser.add_argument("--flush-low", action="store_true")
    parser.add_argument("--lost-low", action="store_true")
    parser.add_argument("--scaled", action="store_true")
    args = parser.parse_args(argv)
    coeff = TS3_COEFF if args.ts3_coeff else COEFF
    out = run(args.fixture_dir, args.out, coeff=coeff, flush_low=args.flush_low,
              lost_low=args.lost_low, scaled=args.scaled)
    print("loss1d_ns5_simulator=PASS cases=%d aggregate=%s" % (
        len(out["results"]), out["aggregate_sha256"]))
    for r in out["results"]:
        print("%s norm=%.16f astra=%.16f rel_l2=%.9e astra_normal=%.9e astra_scaled=%.9e" % (
            r["case"], r["norm"], r["astra_ref_norm"], r["rel_l2_vs_fp64"],
            r["astra_normal_rel_l2"], r["astra_scaled_rel_l2"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
