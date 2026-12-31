#!/usr/bin/env python3
"""Recompute the ts-3 rectangular fixtures and trajectories (offline).

Shape 0 = ffn_w1 [64,128] (tall): G = X^T X, X <- aX + X Bmat.
Shape 1 = ffn_w2 [128,64] (wide): G = X X^T, X <- aX + Bmat X.
Each shape starts a fresh PCG64 stream from the same seed.  The first two
frozen entries are normative; entries 2..5 are design diagnostics only.
"""
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

RPC = Path(__file__).resolve().parent
FROZEN = RPC.parents[1] / "docs" / "evidence" / "ts3-body-0x0C2A6015" / "frozen.json"
SEED = 0x5EED2027C0DE7312
SHAPES = ((64, 128), (128, 64))
STEPS = 24
N = 64

BETA = np.float16(0.89990234375)
LR = np.float16(0.0200042724609375)
NEG_LR = np.float16(-0.0200042724609375)
COEFF = (np.float16(3.4453125), np.float16(-4.7734375), np.float16(2.03125))
CONSTANTS = {
    "BETA_BITS": 0x3B33, "LR_BITS": 0x251F, "NEG_LR_BITS": 0xA51F,
    "COEFF_A_BITS": 0x42E4, "COEFF_B_BITS": 0xC4C6, "COEFF_C_BITS": 0x4010,
}
FIXTURE_ARRAYS = ("w0_p", "w0_l", "a2_p", "a2_l", "nca_p", "nca_l")


def r16(x):
    return x.astype(np.float16).astype(np.float64)


def ftz(low):
    return np.where(np.abs(low) < np.finfo(np.float16).tiny, 0.0, low)


def split(x, flush_low=False):
    hi = r16(x)
    lo = r16(x - hi)
    return hi, ftz(lo) if flush_low else lo


def qr_signed(x):
    q, r = np.linalg.qr(x)
    return q * np.where(np.diag(r) < 0, -1.0, 1.0)


def fixture_for(seed, m, n):
    """Frozen recipe for one shape (m x n); fresh PCG64 stream per shape."""
    rng = np.random.Generator(np.random.PCG64(seed))
    u = qr_signed(rng.standard_normal((m, N)))
    v = qr_signed(rng.standard_normal((n, N)))
    idx64 = (np.arange(N) + 0.5) / N
    target = u @ np.diag(0.1 + 0.9 * idx64) @ v.T
    target /= np.linalg.norm(target)
    q = qr_signed(rng.standard_normal((n, n)))
    idxn = (np.arange(n) + 0.5) / n
    a = q @ np.diag(0.2 + 0.2 * idxn) @ q.T
    a2 = a @ a
    delta = rng.standard_normal((m, n))
    delta /= np.linalg.norm(delta)
    return split(target + delta), split(a2), split(-(target @ a2))


def matmul32(a, b):
    """Round every multiply and add to FP32, in ascending k order."""
    out = np.zeros((a.shape[0], b.shape[1]), dtype=np.float32)
    for k in range(a.shape[1]):
        out = np.float32(out + np.float32(a[:, k:k + 1] * b[k:k + 1, :]))
    return out


def trajectory(w, a2, nca, beta, lr, coeff, *, matmul=np.matmul, store=lambda x: x):
    a, b, c = coeff
    tall = w.shape[0] > w.shape[1]
    buf = np.zeros_like(w)
    result = []
    for _ in range(STEPS):
        buf = store(beta * buf + (matmul(w, a2) + nca))
        x = buf
        for _ in range(5):
            gram = store(matmul(x.T, x) if tall else matmul(x, x.T))
            gram2 = store(matmul(gram, gram))
            poly = store(b * gram + c * gram2)
            x = store(a * x + (matmul(x, poly) if tall else matmul(poly, x)))
        w = store(w - lr * x)
        result.append(w)
    return np.stack(result).astype(np.float64)


def matmul3(x, y):
    xh, xl = x
    yh, yl = y
    return xh @ yh + xh @ yl + xl @ yh


def paired_trajectory(w, a2, nca, beta, lr, coeff, *, flush_low=False, raw_pair=False):
    a, b, c = coeff
    tall = w[0].shape[0] > w[0].shape[1]
    if flush_low:
        w, a2, nca = ((hi, ftz(lo)) for hi, lo in (w, a2, nca))
    buf = (np.zeros_like(w[0]), np.zeros_like(w[0]))
    shift = nca[0] + nca[1]
    result = []
    for _ in range(STEPS):
        buf = split(beta * (buf[0] + buf[1]) + matmul3(w, a2) + shift, flush_low)
        x = buf
        for _ in range(5):
            if tall:
                gram = split(matmul3((x[0].T, x[1].T), x), flush_low)
            else:
                gram = split(matmul3(x, (x[0].T, x[1].T)), flush_low)
            gram2 = split(matmul3(gram, gram), flush_low)
            poly = split(b * (gram[0] + gram[1]) + c * (gram2[0] + gram2[1]), flush_low)
            if tall:
                upd = matmul3(x, poly)
            else:
                upd = matmul3(poly, x)
            x = split(a * (x[0] + x[1]) + upd, flush_low)
        w = split((w[0] + w[1]) - lr * (x[0] + x[1]), flush_low)
        result.append(w if raw_pair else w[0] + w[1])
    return np.stack(result)


def rel_l2_vec(got, ref):
    """Per-step relative Frobenius error for trajectories."""
    return np.linalg.norm(got - ref, axis=(1, 2)) / np.linalg.norm(ref, axis=(1, 2))


def rel_l2(got, ref):
    return np.linalg.norm(got - ref, axis=(1, 2)) / np.linalg.norm(ref, axis=(1, 2))


def read_array(header, name, ctype, shape, pattern, parse, dtype):
    extents = "".join(rf"\[{n}\]" for n in shape)
    declaration = rf"static const {ctype} hmx_ts3_{name}{extents}\s*=\s*\{{(.*?)\}};"
    match = re.search(declaration, header, re.S)
    if match is None:
        raise ValueError(f"missing {name} with shape {shape}")
    tokens = re.split(r"[\s{},]+", match[1].strip(" \t\r\n{},"))
    if len(tokens) != np.prod(shape) or any(re.fullmatch(pattern, t) is None for t in tokens):
        raise ValueError(f"invalid elements in {name} with shape {shape}")
    return np.array([parse(token) for token in tokens], dtype=dtype).reshape(shape)


def read_double(header, name, shape):
    return read_array(header, name, "double", shape, r"[-+]?0x[0-9a-f.]+p[-+]?\d+",
                      float.fromhex, np.float64)


def main():
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    cases = (RPC / "hmx_ts3_cases.h").read_text(encoding="utf-8")
    expected = (RPC / "hmx_ts3_expected.h").read_text(encoding="utf-8")
    checks, failures = 0, []

    def check(ok, detail):
        nonlocal checks
        checks += 1
        if not ok:
            failures.append(detail)
            print(f"FAIL {detail}", file=sys.stderr)

    for name, value in {"SEED": SEED, "STEPS": STEPS, **CONSTANTS}.items():
        match = re.search(rf"^#define\s+HMX_TS3_{name}\s+(0x[\da-fA-F]+|\d+)", cases, re.M)
        check(match is not None and int(match[1], 0) == value, f"registered_{name.lower()}")
    for s, (m, n) in enumerate(SHAPES):
        for name, value in ((f"SHAPE{s}_M", m), (f"SHAPE{s}_N", n)):
            match = re.search(rf"^#define\s+HMX_TS3_{name}\s+(\d+)", cases, re.M)
            check(match is not None and int(match[1]) == value, f"registered_{name.lower()}")

    summary = []
    for s, (m, n) in enumerate(SHAPES):
        cells = m * n
        entry = frozen[s]
        check(tuple(entry["shape"]) == (m, n), f"frozen_shape_{s}")
        regenerated = [x for pair in fixture_for(SEED, m, n) for x in pair]
        for name, matrix in zip(FIXTURE_ARRAYS, regenerated):
            actual = read_array(cases, f"s{s}_{name}", "uint16_t", (matrix.size,),
                                r"0x[\da-fA-F]{4}u", lambda t: int(t[:-1], 16), "<u2")
            generated = matrix.astype("<f2").tobytes()
            actual_sha = hashlib.sha256(actual.tobytes()).hexdigest()
            check(actual_sha == entry["sha256"][name],
                  f"fixture_sha_s{s}_{name} got={actual_sha}")
            check(generated == actual.tobytes(), f"fixture_recomputed_bits_s{s}_{name}")
        w, a2, nca = (tuple(regenerated[i:i + 2]) for i in range(0, 6, 2))
        check(a2[0].shape == (n, n), f"a2_shape_s{s}")
        check(np.allclose(a2[0] + a2[1], a2[0] + a2[1].T, atol=1e-12), f"a2_symmetric_s{s}")
        hi = (w[0], a2[0], nca[0])
        summed = tuple(h + l for h, l in (w, a2, nca))
        oracles = (trajectory(*hi, BETA, LR, COEFF),
                   trajectory(*summed, BETA, LR, COEFF))
        for arm, oracle in zip(("P", "B"), oracles):
            emitted = read_double(expected, f"s{s}_oracle_{arm.lower()}", (STEPS, cells))
            check(np.array_equal(oracle.reshape(STEPS, cells), emitted),
                  f"oracle_s{s}_{arm}_generated_full")
        plain = trajectory(*hi, BETA, LR, COEFF, store=r16)
        normal = paired_trajectory(w, a2, nca, BETA, LR, COEFF)
        flushed = paired_trajectory(w, a2, nca, BETA, LR, COEFF, flush_low=True)
        f32 = rel_l2_vec(trajectory(*(x.astype(np.float32) for x in summed), np.float32(BETA),
                         np.float32(LR), np.asarray(COEFF, dtype=np.float32),
                         matmul=matmul32), oracles[1])
        preds = {"P": rel_l2(plain, oracles[0]), "B": rel_l2(normal, oracles[1]),
                 "F": rel_l2(flushed, oracles[1])}
        for arm, drift in preds.items():
            emitted = read_double(expected, f"s{s}_pred_rel_{arm.lower()}", (STEPS,))
            for step, (value, anchor) in enumerate(zip(drift, entry["drift"][arm]), start=1):
                check(f"{value:.6e}" == f"{anchor:.6e}",
                      f"s{s}_pred_{arm}_frozen_t{step} got={value:.6e} expected={anchor:.6e}")
                check(np.isclose(value, emitted[step - 1], rtol=1e-10, atol=1e-15),
                      f"s{s}_pred_{arm}_generated_t{step}")
        check(preds["P"][-1] < 0.05, f"s{s}_plain_ceiling")
        check(preds["F"][-1] > 9 * preds["B"][-1], f"s{s}_ftz_normal_separation")
        reverse = rel_l2(paired_trajectory(w, a2, nca, BETA, NEG_LR, COEFF),
                         oracles[1])
        check(np.isfinite(reverse).all(), f"s{s}_reverse_finite")
        for value, anchor in zip(reverse, entry["reverse_B_drift"]):
            check(f"{value:.6e}" == f"{anchor:.6e}", f"s{s}_reverse_frozen got={value:.6e}")
        summary.append((s, m, n, preds, reverse, f32))
    print(f"ts3_cpu_checks={checks} fail={len(failures)}")
    for s, m, n, preds, reverse, f32 in summary:
        print(f"ts3_cpu_shape{s} {m}x{n} P_t24={preds['P'][-1]:.12g} "
              f"B_t24={preds['B'][-1]:.12g} F_t24={preds['F'][-1]:.12g} "
              f"reverse_B_t24={reverse[-1]:.12g} f32_t24={f32[-1]:.12g}")
    print("ts3_cpu=" + ("FAIL" if failures else "PASS"))
    return int(bool(failures))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, KeyError, ValueError) as exc:
        print(f"ts3_cpu=FAIL ({exc})", file=sys.stderr)
        sys.exit(1)