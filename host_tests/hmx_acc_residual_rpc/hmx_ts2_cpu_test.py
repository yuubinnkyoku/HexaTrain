#!/usr/bin/env python3
"""Recompute the ts-2 fixture and trajectories against the frozen evidence."""
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np


N = 64
CELLS = N * N
STEPS = 24
SEED = 0x5EED2027C0DE7311
RPC = Path(__file__).resolve().parent
FROZEN = RPC.parents[1] / "docs" / "evidence" / "ts2-body-0x0C2A6012" / "vibe.json"

FIXTURE_ARRAYS = {
    "w0_h": "w0_p", "w0_l": "w0_l",
    "a2_h": "a2_p", "a2_l": "a2_l",
    "nca_h": "nca_p", "nca_l": "nca_l",
}
CONSTANTS = {
    "BETA_BITS": 0x3B33, "LR_BITS": 0x251F, "NEG_LR_BITS": 0xA51F,
    "COEFF_A_BITS": 0x42E4, "COEFF_B_BITS": 0xC4C6, "COEFF_C_BITS": 0x4010,
}
PREDICTIONS = ("pred_rel_p", "pred_rel_b", "pred_rel_b_ftz", "pred_rel_f32")


def read_array(header, name, ctype, shape, pattern, parse, dtype):
    extents = "".join(rf"\[{n}\]" for n in shape)
    declaration = rf"static const {ctype} hmx_ts2_{name}{extents}\s*=\s*\{{(.*?)\}};"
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


def fixture():
    rng = np.random.Generator(np.random.PCG64(SEED))
    u = qr_signed(rng.standard_normal((N, N)))
    v = qr_signed(rng.standard_normal((N, N)))
    index = (np.arange(N) + 0.5) / N
    target = u @ np.diag(0.1 + 0.9 * index) @ v.T
    target /= np.linalg.norm(target)
    q = qr_signed(rng.standard_normal((N, N)))
    a = q @ np.diag(0.2 + 0.2 * index) @ q.T
    a2 = a @ a
    delta = rng.standard_normal((N, N))
    delta /= np.linalg.norm(delta)
    return split(target + delta), split(a2), split(-(target @ a2))


def matmul32(a, b):
    """Round every multiply and add to FP32, in ascending k order."""
    out = np.zeros((N, N), dtype=np.float32)
    for k in range(N):
        product = a[:, k:k + 1] * b[k:k + 1, :]
        out += product
    return out


def trajectory(w, a2, nca, beta, lr, coeff, *, matmul=np.matmul, store=lambda x: x):
    """Single-component recurrence with configurable arithmetic and storage."""
    a, b, c = coeff
    buf = np.zeros_like(w)
    result = []
    for _ in range(STEPS):
        buf = store(beta * buf + (matmul(w, a2) + nca))
        x = buf
        for _ in range(5):
            gram = store(matmul(x.T, x))
            gram2 = store(matmul(gram, gram))
            polynomial = store(b * gram + c * gram2)
            x = store(a * x + matmul(x, polynomial))
        w = store(w - lr * x)
        result.append(w)
    return np.stack(result).astype(np.float64)


def matmul3(x, y):
    xh, xl = x
    yh, yl = y
    return xh @ yh + xh @ yl + xl @ yh


def paired_trajectory(w, a2, nca, beta, lr, coeff, *, flush_low=False, raw_pair=False):
    a, b, c = coeff
    if flush_low:
        w, a2, nca = ((hi, ftz(lo)) for hi, lo in (w, a2, nca))
    buf = np.zeros_like(w[0]), np.zeros_like(w[0])
    shift = nca[0] + nca[1]
    result = []
    for _ in range(STEPS):
        buf = split(beta * (buf[0] + buf[1]) + matmul3(w, a2) + shift, flush_low)
        x = buf
        for _ in range(5):
            gram = split(matmul3((x[0].T, x[1].T), x), flush_low)
            gram2 = split(matmul3(gram, gram), flush_low)
            polynomial = split(b * (gram[0] + gram[1]) + c * (gram2[0] + gram2[1]), flush_low)
            x = split(a * (x[0] + x[1]) + matmul3(x, polynomial), flush_low)
        w = split((w[0] + w[1]) - lr * (x[0] + x[1]), flush_low)
        result.append(w if raw_pair else w[0] + w[1])
    return np.stack(result)


def rel_l2(got, ref):
    return np.linalg.norm(got - ref, axis=(1, 2)) / np.linalg.norm(ref, axis=(1, 2))


def main():
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    cases = (RPC / "hmx_ts2_cases.h").read_text(encoding="utf-8")
    expected = (RPC / "hmx_ts2_expected.h").read_text(encoding="utf-8")
    checks, failures = 0, []

    def check(ok, detail):
        nonlocal checks
        checks += 1
        if not ok:
            failures.append(detail)
            print(f"FAIL {detail}", file=sys.stderr)

    for name, value in {"SEED": SEED, "N": N, "CELLS": CELLS, "STEPS": STEPS, **CONSTANTS}.items():
        match = re.search(rf"^#define\s+HMX_TS2_{name}\s+(0x[\da-fA-F]+|\d+)", cases, re.M)
        check(match is not None and int(match[1], 0) == value, f"registered_{name.lower()}")

    fixture_ok = True
    regenerated = [x for pair in fixture() for x in pair]
    for (key, name), matrix in zip(FIXTURE_ARRAYS.items(), regenerated):
        actual = read_array(cases, name, "uint16_t", (CELLS,), r"0x[\da-fA-F]{4}u",
                            lambda t: int(t[:-1], 16), "<u2")
        generated = matrix.astype("<f2").tobytes()
        actual_sha = hashlib.sha256(actual.tobytes()).hexdigest()
        expected_sha = frozen["digests"][key]
        check(actual_sha == expected_sha, f"fixture_sha_{name} got={actual_sha}")
        check(generated == actual.tobytes(), f"fixture_recomputed_bits_{name}")
        fixture_ok &= actual_sha == expected_sha and generated == actual.tobytes()
    w, a2, nca = (tuple(regenerated[i:i + 2]) for i in range(0, 6, 2))
    check(all(np.array_equal(x, x.T) for x in a2), "a2_operands_symmetric")
    check(not np.array_equal(nca[0], nca[0].T), "nca_high_general")

    beta, lr, neg_lr, *coeff = (np.array(list(CONSTANTS.values()), dtype=np.uint16)
                               .view(np.float16).astype(np.float64))
    check(neg_lr == -lr, "negative_lr_sign")
    hi = (w[0], a2[0], nca[0])
    summed = tuple(h + l for h, l in (w, a2, nca))
    oracles = (trajectory(*hi, beta, lr, coeff), trajectory(*summed, beta, lr, coeff))
    for name, oracle in zip(("P", "B"), oracles):
        emitted = read_double(expected, f"oracle_{name.lower()}", (STEPS, CELLS))
        flat = oracle[-1].reshape(-1)
        spots = np.array([float.fromhex(x) for x in frozen[f"oracle_{name}"]])
        check(np.array_equal(np.r_[flat[:4], flat[-4:]], spots),
              f"oracle_{name}_frozen_spots")
        check(np.array_equal(oracle.reshape(STEPS, CELLS), emitted),
              f"oracle_{name}_generated_full")

    plain = trajectory(*hi, beta, lr, coeff, store=r16)
    normal = paired_trajectory(w, a2, nca, beta, lr, coeff)
    flushed = paired_trajectory(w, a2, nca, beta, lr, coeff, flush_low=True)
    f32 = trajectory(*(m.astype(np.float32) for m in summed), np.float32(beta),
                     np.float32(lr), np.asarray(coeff, dtype=np.float32), matmul=matmul32)
    predictions = (rel_l2(plain, oracles[0]), rel_l2(normal, oracles[1]),
                   rel_l2(flushed, oracles[1]), rel_l2(f32, oracles[1]))

    frozen_drift = np.array(frozen["drift"])
    if frozen_drift.shape != (STEPS, len(PREDICTIONS)):
        raise ValueError(f"invalid frozen drift shape {frozen_drift.shape}")
    for column, (name, drift) in enumerate(zip(PREDICTIONS, predictions)):
        emitted = read_double(expected, name, (STEPS,))
        for step, (value, anchor) in enumerate(zip(drift, frozen_drift[:, column]), start=1):
            check(f"{value:.6e}" == f"{anchor:.6e}",
                  f"{name}_frozen_t{step} got={value:.6e} expected={anchor:.6e}")
            check(np.isclose(value, emitted[step - 1], rtol=1e-10, atol=1e-15),
                  f"{name}_generated_t{step}")

    p, b, b_ftz, _ = predictions
    check(p[-1] < 0.05, "plain_ceiling_positive_control")
    check(np.all(b_ftz > 9 * b), "separate_normal_and_ftz_bands")

    bad_p = rel_l2(trajectory(*hi, beta, neg_lr, coeff, store=r16), oracles[0])
    bad_b = rel_l2(paired_trajectory(w, a2, nca, beta, neg_lr, coeff), oracles[1])
    check(np.isfinite(bad_p).all() and bad_p[-1] > max(0.05, 3 * p[-1]),
          "negative_lr_plain_rejected")
    check(np.isfinite(bad_b).all() and bad_b[-1] > 3 * max(b[-1], b_ftz[-1]),
          "negative_lr_pair_rejected")
    check(f"{bad_p[-1]:.3f}" == "4.095", f"negative_lr_plain_frozen_t24 got={bad_p[-1]:.12g}")
    check(f"{bad_b[-1]:.3f}" == "4.095", f"negative_lr_pair_frozen_t24 got={bad_b[-1]:.12g}")
    print(f"ts2_cpu_checks={checks} fail={len(failures)}")
    print("ts2_cpu_fixture_sha=" + ("MATCH" if fixture_ok else "MISMATCH"))
    for name, drift in zip(PREDICTIONS, predictions):
        print(f"ts2_cpu_{name}=" + ",".join(f"{value:.12g}" for value in drift))
    print(f"ts2_cpu_negative_lr_plain_t24={bad_p[-1]:.15g}")
    print(f"ts2_cpu_negative_lr_pair_t24={bad_b[-1]:.15g}")
    print("ts2_cpu=" + ("FAIL" if failures else "PASS"))
    return int(bool(failures))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, KeyError, ValueError) as exc:
        print(f"ts2_cpu=FAIL ({exc})", file=sys.stderr)
        sys.exit(1)
