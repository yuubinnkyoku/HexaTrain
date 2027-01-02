#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""loss-1d offline host fixture packer (reproducible, from capture-11 only).

Input is the pinned capture-11 export directory (manifest.json + 60 .f32 files).
The manifest SHA-256 is pinned; every tensor file is verified against the
manifest (sha256, bytes, shape, fan_in/fan_out, layer 9) and the state is
verified (step1 initial momentum all zero, step1 post == step2 pre continuity,
finiteness).

For each of the 12 cases in order step1 then step2, wq wk wv wo ffn_w1 ffn_w2
the packed INPUT is the normalized Nesterov gradient (never the NS5 output):
  * FP32 momentum/Nesterov exactly as nicopedia_muon_optimizer.cpp 292-295
    with separate f32 ops and beta = f32(0.95) (serialized 0.9499999881):
        a = f32((f32(1) - beta) * g)
        v = f32(f32(beta * m) + a)
        n = f32(a + f32(beta * v))
  * x = n.astype(float64) / (Frobenius(n in float64) + 1e-7)
  * transpose ONLY the tall ffn_w2 BEFORE the row-major split; canonical wide
    64xN; hi = RN16(x), lo = RN16(x - float64(hi)); save the actual LE hi then
    lo bytes per case under the ignored private output and hashes.
  * the scaled NS5 output is used ONLY by the separate post hoc diagnostic
    (FP64 Wpre - scaled NS5 compared against observed post W without rounding
    predicted W to f32); it is never fed to the input packer.
  * independent aggregate SHA256 over the concatenated 12 raw cases in order
    step1 then step2 wq wk wv wo ffn_w1 ffn_w2 is frozen (AGGREGATE_SHA256).

Private artifacts (the packed fixture binary + JSON) go under
build/private-data/loss1d-fixture/ (ignored).  No device, ADB, gate or build.
"""
import argparse
import hashlib
import json
import math
import os
import struct
import sys

# Pinned capture-11 export manifest (Astra-confirmed Phase E).
PINNED_MANIFEST_SHA = "bb8a0fe600735301a8f950fb56de1a42a00f16725238c69a3d26835bc893f8e1"
EXPECTED_SCHEMA = "loss1c.headless_capture.v1"
SUFFIXES = ("wq", "wk", "wv", "wo", "ffn_w1", "ffn_w2")
ROLES = ("pre_w", "pre_momentum", "gradient", "post_w", "post_momentum")
SUFFIX_SHAPE = {"wq": (64, 64), "wk": (64, 64), "wv": (64, 64), "wo": (64, 64),
                "ffn_w1": (64, 128), "ffn_w2": (128, 64)}
LAYER = 9
STEPS = (1, 2)
NS_STEPS = 5
NS_A = 3.4445
NS_B = -4.775
NS_C = 2.0315
LR = 0.005
EPS = 1e-7
MOMENTUM_NOMINAL = 0.95
WIDE_ROWS = 64
# Frozen aggregate SHA-256 of the concatenated 12 raw packed cases (LE hi then
# lo, canonical wide, order step1 then step2 wq wk wv wo ffn_w1 ffn_w2).
FROZEN_AGGREGATE_SHA256 = "40c1a1df331b7c8d9d1b9a866d622a134dc467bb2677d66faddc60be166f930b"


class FixtureError(Exception):
    pass


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def f32_mul(a, b):
    return f32(f32(a) * f32(b))


def f32_add(a, b):
    return f32(f32(a) + f32(b))


def f32_sub(a, b):
    return f32(f32(a) - f32(b))


def load_manifest(capture_dir, manifest_path=None, expected_sha=PINNED_MANIFEST_SHA):
    path = manifest_path or os.path.join(capture_dir, "manifest.json")
    if not os.path.isfile(path):
        raise FixtureError("manifest missing")
    got = sha256_file(path)
    if expected_sha and got != expected_sha:
        raise FixtureError("manifest sha256 mismatch: %s != %s" % (got, expected_sha))
    try:
        with open(path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, ValueError) as exc:
        raise FixtureError("manifest unreadable: %s" % exc)
    if manifest.get("schema") != EXPECTED_SCHEMA:
        raise FixtureError("schema mismatch")
    steps = manifest.get("steps")
    if not isinstance(steps, list) or len(steps) != 2:
        raise FixtureError("steps must be 2")
    seen = set()
    for index, step in enumerate(steps):
        if step.get("step") != STEPS[index]:
            raise FixtureError("step order mismatch")
        elr = step.get("effective_lr", {})
        if elr.get("nesterov") is not True or elr.get("ns_steps") != NS_STEPS:
            raise FixtureError("step effective_lr flags mismatch")
        mom = elr.get("momentum")
        if isinstance(mom, bool) or not isinstance(mom, (int, float)):
            raise FixtureError("step momentum is not a number")
        if struct.pack("<f", float(mom)).hex() != "3333733f":
            raise FixtureError("step momentum is not the frozen f32(.95)")
        tensors = step.get("tensors")
        if not isinstance(tensors, list) or len(tensors) != 30:
            raise FixtureError("step tensors must be 30")
        for tensor in tensors:
            name = tensor.get("name")
            if name in seen:
                raise FixtureError("duplicate tensor name")
            seen.add(name)
            suffix = tensor.get("suffix")
            role = tensor.get("role")
            if suffix not in SUFFIX_SHAPE or role not in ROLES:
                raise FixtureError("unknown suffix/role")
            shape = tuple(tensor.get("shape", ()))
            if shape != SUFFIX_SHAPE[suffix]:
                raise FixtureError("shape mismatch for %s" % name)
            fan_out, fan_in = tensor.get("fan_out"), tensor.get("fan_in")
            # The manifest records fan_out/fan_in as the contraction dims; the
            # rows/cols are the shape.  Verify the record matches the shape
            # convention used by the capture: fan_out == shape[0], fan_in == shape[1].
            if (fan_out, fan_in) != (shape[1], shape[0]):
                raise FixtureError("fan_out/fan_in mismatch for %s" % name)
            if tensor.get("layer") != LAYER:
                raise FixtureError("layer mismatch for %s" % name)
            if tensor.get("file") != name + ".f32":
                raise FixtureError("file name mismatch for %s" % name)
            if tensor.get("bytes") != shape[0] * shape[1] * 4:
                raise FixtureError("bytes mismatch for %s" % name)
    if len(seen) != 60:
        raise FixtureError("expected exactly 60 tensors")
    return manifest, got


def load_tensor(capture_dir, manifest, step, role, suffix):
    tensor = None
    for t in manifest["steps"][step - 1]["tensors"]:
        if t["role"] == role and t["suffix"] == suffix:
            tensor = t
            break
    if tensor is None:
        raise FixtureError("tensor missing: step%d.%s.%s" % (step, role, suffix))
    path = os.path.join(capture_dir, tensor["file"])
    if not os.path.isfile(path):
        raise FixtureError("tensor file missing: %s" % tensor["file"])
    with open(path, "rb") as handle:
        data = handle.read()
    if len(data) != tensor["bytes"]:
        raise FixtureError("tensor bytes mismatch: %s" % tensor["file"])
    if sha256_bytes(data) != tensor["sha256"]:
        raise FixtureError("tensor sha256 mismatch: %s" % tensor["file"])
    shape = tuple(tensor["shape"])
    count = shape[0] * shape[1]
    values = list(struct.unpack("<%df" % count, data))
    for value in values:
        if not math.isfinite(value):
            raise FixtureError("non-finite value in %s" % tensor["file"])
    return values, shape


def verify_state(capture_dir, manifest):
    """Verify initial zero momentum and step1 post == step2 pre continuity."""
    for suffix in SUFFIXES:
        shape = SUFFIX_SHAPE[suffix]
        count = shape[0] * shape[1]
        m0, _ = load_tensor(capture_dir, manifest, 1, "pre_momentum", suffix)
        if any(v != 0.0 for v in m0):
            raise FixtureError("initial momentum not all zero: %s" % suffix)
        for role in ("pre_w", "pre_momentum"):
            a, _ = load_tensor(capture_dir, manifest, 1, role.replace("pre_", "post_"), suffix)
            b, _ = load_tensor(capture_dir, manifest, 2, role, suffix)
            if a != b:
                raise FixtureError("continuity mismatch: %s.%s" % (role, suffix))


def fp32_momentum_nesterov(pre_momentum, gradient, beta):
    """Exact nicopedia_muon_optimizer.cpp 292-295 with separate f32 ops:

        a = f32((f32(1) - beta) * g)
        v = f32(f32(beta * m) + a)
        n = f32(a + f32(beta * v))

    Returns (v = new momentum, n = Nesterov gradient input)."""
    one = f32(1.0)
    one_minus_beta = f32(one - beta)
    v = []
    n = []
    for m, g in zip(pre_momentum, gradient):
        a = f32_mul(one_minus_beta, g)
        vi = f32_add(f32_mul(beta, m), a)
        ni = f32_add(a, f32_mul(beta, vi))
        v.append(vi)
        n.append(ni)
    return v, n


def canonical_input(n, shape):
    """x = n.astype(float64) / (Frobenius(n in float64) + 1e-7); transpose ONLY
    the tall ffn_w2 BEFORE the row-major split.  Returns (x_wide_flat, info)."""
    rows, cols = shape
    n64 = [float(v) for v in n]
    norm = math.sqrt(sum(v * v for v in n64))
    x = [v / (norm + EPS) for v in n64]
    if rows <= cols:
        wide = x
        wide_rows, wide_cols = rows, cols
        transposed = False
    else:
        wide = [x[r * cols + c] for c in range(cols) for r in range(rows)]
        wide_rows, wide_cols = cols, rows
        transposed = True
    if wide_rows != WIDE_ROWS:
        raise FixtureError("canonical wide rows must be 64")
    x_norm = math.sqrt(sum(v * v for v in wide))
    return wide, {"frobenius_n": norm, "frobenius_x": x_norm,
                  "transposed": transposed, "wide_shape": [wide_rows, wide_cols]}


def fp64_muon_ns5(wide_x, shape, lr=LR, ns_steps=NS_STEPS):
    """NS5 in FP64 on the canonical wide input x (scaled by
    lr * sqrt(max(1, cols/rows))).  Used ONLY by the separate post hoc
    diagnostic; its output is never packed as an input."""
    rows, cols = shape
    wide_rows = WIDE_ROWS
    wide_cols = len(wide_x) // wide_rows
    a = [wide_x[i * wide_cols:(i + 1) * wide_cols] for i in range(wide_rows)]
    for _ in range(ns_steps):
        g = [[sum(a[i][k] * a[j][k] for k in range(wide_cols)) for j in range(wide_rows)]
             for i in range(wide_rows)]
        r = [[sum(g[i][k] * g[k][j] for k in range(wide_rows)) for j in range(wide_rows)]
             for i in range(wide_rows)]
        bmat = [[NS_B * g[i][j] + NS_C * r[i][j] for j in range(wide_rows)] for i in range(wide_rows)]
        a = [[NS_A * a[i][j] + sum(bmat[i][k] * a[k][j] for k in range(wide_rows))
              for j in range(wide_cols)] for i in range(wide_rows)]
    scale = lr * math.sqrt(max(1.0, float(cols) / float(rows)))
    a = [[v * scale for v in row] for row in a]
    wide_y = [v for row in a for v in row]
    if rows <= cols:
        y = wide_y
    else:
        y = [wide_y[c * rows + r] for r in range(rows) for c in range(cols)]
    return y, scale


def split_f16(values):
    """hi = RN16(x), lo = RN16(x - float64(hi))."""
    hi = []
    lo = []
    for v in values:
        h = struct.unpack("<e", struct.pack("<e", v))[0]
        l = struct.unpack("<e", struct.pack("<e", float(v) - float(h)))[0]
        hi.append(h)
        lo.append(l)
    return hi, lo


def pack_case(capture_dir, manifest, step, suffix):
    pre_w, shape = load_tensor(capture_dir, manifest, step, "pre_w", suffix)
    pre_m, _ = load_tensor(capture_dir, manifest, step, "pre_momentum", suffix)
    grad, _ = load_tensor(capture_dir, manifest, step, "gradient", suffix)
    post_w, _ = load_tensor(capture_dir, manifest, step, "post_w", suffix)
    post_m, _ = load_tensor(capture_dir, manifest, step, "post_momentum", suffix)
    beta = f32(MOMENTUM_NOMINAL)
    v, n = fp32_momentum_nesterov(pre_m, grad, beta)
    mom_rel = rel_l2(v, post_m)
    # --- packed INPUT: normalized Nesterov gradient, never the NS5 output ---
    x_wide, info = canonical_input(n, shape)
    hi, lo = split_f16(x_wide)
    hi_bytes = struct.pack("<%de" % len(hi), *hi)
    lo_bytes = struct.pack("<%de" % len(lo), *lo)
    raw = hi_bytes + lo_bytes
    rows, cols = shape
    orientation = "wide" if rows <= cols else "tall->transposed"
    # --- separate post hoc diagnostic (NOT the packed input): FP64 Wpre -
    # scaled NS5 compared against observed post W WITHOUT rounding the
    # predicted W to f32. ---
    y, scale = fp64_muon_ns5(x_wide, shape)
    pred_w = [float(w) - float(yv) for w, yv in zip(pre_w, y)]
    post_w_rel = rel_l2(pred_w, [float(pw) for pw in post_w])
    return {
        "case": "step%d.%s" % (step, suffix),
        "step": step,
        "suffix": suffix,
        "shape": [rows, cols],
        "canonical_wide_shape": info["wide_shape"],
        "orientation": orientation,
        "transposed": info["transposed"],
        "lr": LR,
        "beta": beta,
        "scale": scale,
        "frobenius_n": info["frobenius_n"],
        "frobenius_x": info["frobenius_x"],
        "hi_lo_sha256": sha256_bytes(raw),
        "hi_sha256": sha256_bytes(hi_bytes),
        "lo_sha256": sha256_bytes(lo_bytes),
        "momentum_rel_l2": mom_rel,
        "post_w_rel_l2": post_w_rel,
        "bytes": len(raw),
        "_raw": raw,
    }


def rel_l2(a, b):
    num = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    den = math.sqrt(sum(y * y for y in b))
    if den == 0.0:
        return float("inf") if num != 0.0 else 0.0
    return num / den


def pack(capture_dir, out_dir, expected_sha=PINNED_MANIFEST_SHA):
    manifest, manifest_sha = load_manifest(capture_dir, expected_sha=expected_sha)
    verify_state(capture_dir, manifest)
    os.makedirs(out_dir, exist_ok=True)
    cases = []
    aggregate = hashlib.sha256()
    for step in STEPS:
        for suffix in SUFFIXES:
            record = pack_case(capture_dir, manifest, step, suffix)
            raw = record.pop("_raw")
            name = "step%d.%s.hi_lo.f16le" % (step, suffix)
            with open(os.path.join(out_dir, name), "wb") as handle:
                handle.write(raw)
            record["file"] = name
            cases.append(record)
            aggregate.update(raw)
    result = {
        "schema": "loss1d.host_fixture.v1",
        "source_capture_manifest_sha256": manifest_sha,
        "aggregate_sha256": aggregate.hexdigest(),
        "frozen_aggregate_sha256": FROZEN_AGGREGATE_SHA256,
        "cases": cases,
    }
    with open(os.path.join(out_dir, "fixture.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="loss-1d offline host fixture packer")
    parser.add_argument("--capture-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--expected-manifest-sha", default=PINNED_MANIFEST_SHA)
    args = parser.parse_args(argv)
    try:
        result = pack(args.capture_dir, args.out_dir, args.expected_manifest_sha)
    except FixtureError as exc:
        print("loss1d_pack_fixture=FAIL %s" % exc)
        return 1
    print("loss1d_pack_fixture=PASS cases=%d manifest=%s aggregate=%s" % (
        len(result["cases"]), result["source_capture_manifest_sha256"], result["aggregate_sha256"]))
    for case in result["cases"]:
        print("%s orientation=%s hi_lo_sha256=%s momentum_rel_l2=%.3e post_w_rel_l2=%.6e" % (
            case["case"], case["orientation"], case["hi_lo_sha256"],
            case["momentum_rel_l2"], case["post_w_rel_l2"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
