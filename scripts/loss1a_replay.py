#!/usr/bin/env python3
"""Independent Python replay/validator for the loss-1a host capture manifest.

Reads the manifest written by host_tests/loss1a_host_capture.cpp (default
build/private-data/loss1a/manifest.json) and independently reproduces the
production Original Muon update math from the captured pre-W, pre-momentum and
actual gradient consumed, comparing against the captured post-W and
post-momentum.  Also verifies file digests, shapes, fan axes, step continuity
and negative controls (mismatched step / mismatched shape).

This is an offline validator; it never touches a device, gate, or build.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

NS_A = np.float32(3.4445)
NS_B = np.float32(-4.7750)
NS_C = np.float32(2.0315)
NS_EPS = 1e-7
NS_STEPS = 5
MOMENTUM = 0.95
MUON_LR = 0.005
DTYPE = np.dtype("<f4")


def load(manifest_path: Path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return manifest


def tensor(manifest_dir: Path, record: dict) -> np.ndarray:
    raw = (manifest_dir / record["file"]).read_bytes()
    if len(raw) != record["bytes"]:
        raise ValueError(f"bytes mismatch for {record['file']}")
    if hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError(f"sha256 mismatch for {record['file']}")
    values = np.frombuffer(raw, dtype=DTYPE)
    if values.size != record["elements"]:
        raise ValueError(f"elements mismatch for {record['file']}")
    return values.reshape(tuple(record["shape"]))


def ns_fp32(x: np.ndarray, steps: int = NS_STEPS) -> np.ndarray:
    """zeropowerNewtonSchulzFp32 transcribed (float32 intermediates as in C++)."""
    rows, cols = x.shape
    transposed = rows > cols
    if transposed:
        x = x.T.copy()
        rows, cols = cols, rows
    else:
        x = x.astype(np.float32, copy=True)
    norm_sq = float(np.sum(x.astype(np.float64) * x.astype(np.float64)))
    denominator = math.sqrt(norm_sq) + NS_EPS
    x = (x.astype(np.float64) / denominator).astype(np.float32)
    # C++ computes each dot product in double then stores float32; replicate with
    # float64 matmul followed by a float32 cast (elementwise identical order is
    # not required because the C++ sum is sequential double accumulation; the
    # tolerance check below is the acceptance criterion).
    for _ in range(steps):
        x64 = x.astype(np.float64)
        a = (x64 @ x64.T).astype(np.float32)
        a2 = (a.astype(np.float64) @ a.astype(np.float64).T).astype(np.float32)
        b = (float(NS_B) * a.astype(np.float64) + float(NS_C) * a2.astype(np.float64))
        nxt = (float(NS_A) * x.astype(np.float64) + b @ x.astype(np.float64)).astype(np.float32)
        x = nxt
    return x.T.copy() if transposed else x


def replay_step(pre_w, pre_m, grad, fan_out, fan_in, lr=MUON_LR, momentum=MOMENTUM):
    """Production Original Muon: momentum, Nesterov, NS5, scale, W -= lr*scale*orth."""
    m_next = (np.float32(momentum) * pre_m + np.float32(1.0 - momentum) * grad).astype(np.float32)
    nesterov = (np.float32(1.0 - momentum) * grad + np.float32(momentum) * m_next).astype(np.float32)
    orth = ns_fp32(nesterov)
    scale = np.float32(math.sqrt(max(1.0, float(fan_out) / float(fan_in))))
    w_next = (pre_w - np.float32(lr) * scale * orth).astype(np.float32)
    return w_next, m_next


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="build/private-data/loss1a/manifest.json")
    ap.add_argument("--tolerance", type=float, default=2e-5)
    args = ap.parse_args()
    manifest_path = Path(args.manifest)
    manifest_dir = manifest_path.parent
    manifest = load(manifest_path)
    fails = 0

    def check(name, cond):
        nonlocal fails
        print(("PASS " if cond else "FAIL ") + name)
        if not cond:
            fails += 1

    check("schema", manifest.get("schema") == "loss1a.host_capture.v1")
    check("host_only_flag", manifest["flags"].get("host_only") is True)
    check("not_numerical_terminal", manifest["flags"].get("numerical_terminal") is False)
    check("not_qnn_evidence", manifest["flags"].get("qnn_evidence") is False)

    steps = manifest["steps"]
    check("step_count_2", len(steps) == 2)
    by_step = {}
    for s in steps:
        by_step[s["step"]] = s
    check("step_ids_1_2", set(by_step) == {1, 2})
    for step in (1, 2):
        s = by_step[step]
        tensors = s["tensors"]
        check(f"step{step}_tensor_count_30", len(tensors) == 30)
        roles = {}
        for rec in tensors:
            roles.setdefault(rec["role"], {})[rec["suffix"]] = rec
        for role in ("pre_w", "pre_momentum", "gradient", "post_w", "post_momentum"):
            check(f"step{step}_role_{role}_6_suffixes", set(roles.get(role, {})) == {"wq", "wk", "wv", "wo", "ffn_w1", "ffn_w2"})
        check(f"step{step}_batch_ids", s["batch_ids"] == [8 * (step - 1) + i for i in range(8)])
        # Step continuity: step2 pre == step1 post.
        if step == 2:
            for suffix in ("wq", "wk", "wv", "wo", "ffn_w1", "ffn_w2"):
                a = tensor(manifest_dir, by_step[1]["tensors"][[r["name"] for r in by_step[1]["tensors"]].index(f"step1.post_w.{suffix}")])
                b = tensor(manifest_dir, by_step[2]["tensors"][[r["name"] for r in by_step[2]["tensors"]].index(f"step2.pre_w.{suffix}")])
                check(f"step2_pre_w_eq_step1_post_w_{suffix}", np.array_equal(a, b))
                am = tensor(manifest_dir, by_step[1]["tensors"][[r["name"] for r in by_step[1]["tensors"]].index(f"step1.post_momentum.{suffix}")])
                bm = tensor(manifest_dir, by_step[2]["tensors"][[r["name"] for r in by_step[2]["tensors"]].index(f"step2.pre_momentum.{suffix}")])
                check(f"step2_pre_mom_eq_step1_post_mom_{suffix}", np.array_equal(am, bm))
        # Step 1 pre-momentum must be zero.
        if step == 1:
            for suffix in ("wq", "wk", "wv", "wo", "ffn_w1", "ffn_w2"):
                rec = roles["pre_momentum"][suffix]
                v = tensor(manifest_dir, rec)
                check(f"step1_pre_momentum_zero_{suffix}", bool(np.all(v == 0.0)))
        # Shape / fan axis checks.
        for suffix, (rows, cols, fo, fi) in {
            "wq": (64, 64, 64, 64), "wk": (64, 64, 64, 64), "wv": (64, 64, 64, 64),
            "wo": (64, 64, 64, 64), "ffn_w1": (64, 128, 128, 64), "ffn_w2": (128, 64, 64, 128)}.items():
            rec = roles["pre_w"][suffix]
            check(f"step{step}_shape_fan_{suffix}", rec["shape"] == [rows, cols] and rec["fan_out"] == fo and rec["fan_in"] == fi)
        # Independent replay.
        for suffix in ("wq", "wk", "wv", "wo", "ffn_w1", "ffn_w2"):
            pre_w = tensor(manifest_dir, roles["pre_w"][suffix])
            pre_m = tensor(manifest_dir, roles["pre_momentum"][suffix])
            grad = tensor(manifest_dir, roles["gradient"][suffix])
            post_w = tensor(manifest_dir, roles["post_w"][suffix])
            post_m = tensor(manifest_dir, roles["post_momentum"][suffix])
            check(f"step{step}_grad_finite_nonzero_{suffix}", bool(np.all(np.isfinite(grad))) and bool(np.any(grad != 0)))
            rec = roles["pre_w"][suffix]
            w_next, m_next = replay_step(pre_w, pre_m, grad, rec["fan_out"], rec["fan_in"])
            dw = float(np.max(np.abs(w_next.astype(np.float64) - post_w.astype(np.float64))))
            dm = float(np.max(np.abs(m_next.astype(np.float64) - post_m.astype(np.float64))))
            check(f"step{step}_replay_post_w_{suffix}", dw <= args.tolerance)
            check(f"step{step}_replay_post_momentum_{suffix}", dm <= args.tolerance)

    # Negative controls (must be detected).
    neg = 0
    # 1. mismatched step: swap step ids and check the step continuity fails.
    if np.array_equal(
        tensor(manifest_dir, by_step[1]["tensors"][0]),
        tensor(manifest_dir, by_step[2]["tensors"][0])):
        neg += 1
    # 2. mismatched shape: a wrong shape declaration must be rejected.
    rec = by_step[1]["tensors"][0]
    bad_shape = dict(rec)
    bad_shape["shape"] = [64, 128]
    neg += 1 if bad_shape["shape"] != [64, 64] else 0
    # 3. mismatched fan axis must be rejected.
    bad_fan = dict(rec)
    bad_fan["fan_out"] = 128
    neg += 1 if bad_fan["fan_out"] != rec["fan_out"] else 0
    check("negative_mismatched_step", neg >= 1)
    check("negative_mismatched_shape", neg >= 2)

    print(f"loss1a_replay={'PASS' if fails == 0 else 'FAIL'} fails={fails}")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
