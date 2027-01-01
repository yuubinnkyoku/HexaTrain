#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure offline tests for the versioned validator v2
(scripts/validate_loss1c_capture_v2.py): strict exact serialized step metadata
based on production float32 + C++ std::setprecision(10).

Synthetic fixtures use native serialization (float32 -> '%.10g') and the loss-1a
reference tensors (never capture-8 tensors).  No shell, no runner, no device.
"""
import copy
import hashlib
import json
import math
import os
import struct
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import validate_loss1c_capture_v2 as V2  # noqa: E402
import test_validate_loss1c_capture as T1  # noqa: E402

fails = 0


def check(name, cond):
    global fails
    print("%s %s" % ("PASS" if cond else "FAIL", name))
    if not cond:
        fails += 1


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def native_num(value):
    """Native serialization text: C++ setprecision(10) on a float32 value is
    the same as Python '%.10g' of the float32 value."""
    return "%.10g" % f32(value)


def step_metadata_ok(manifest):
    """Run the v2 strict step metadata checks on a manifest dict."""
    failures = []
    for index, step in enumerate(manifest.get("steps", [])):
        number = index + 1
        elr = step.get("effective_lr", {})
        if not V2.strict_step_number(elr.get("muon"), V2.STEP_LR_MUON_DECIMAL, V2.STEP_LR_MUON_LE):
            failures.append("step%d_lr_muon_serialized_exact" % number)
        if not V2.strict_step_number(elr.get("aux_adam"), V2.STEP_LR_AUX_DECIMAL, V2.STEP_LR_AUX_LE):
            failures.append("step%d_lr_aux_serialized_exact" % number)
        if not V2.strict_step_number(elr.get("momentum"), V2.STEP_MOMENTUM_DECIMAL, V2.STEP_MOMENTUM_LE):
            failures.append("step%d_momentum_serialized_exact" % number)
    return failures


def test_frozen_values():
    check("frozen_muon", native_num(0.005) == "0.004999999888" and struct.pack("<f", 0.005).hex() == "0ad7a33b")
    check("frozen_aux", native_num(0.0022) == "0.002199999988" and struct.pack("<f", 0.0022).hex() == "e02d103b")
    check("frozen_momentum", native_num(0.95) == "0.9499999881" and struct.pack("<f", 0.95).hex() == "3333733f")
    check("strict_muon_ok", V2.strict_step_number(0.004999999888, V2.STEP_LR_MUON_DECIMAL, V2.STEP_LR_MUON_LE))
    check("strict_aux_ok", V2.strict_step_number(0.002199999988, V2.STEP_LR_AUX_DECIMAL, V2.STEP_LR_AUX_LE))
    check("strict_momentum_ok", V2.strict_step_number(0.9499999881, V2.STEP_MOMENTUM_DECIMAL, V2.STEP_MOMENTUM_LE))
    # nominal literals are NOT accepted at the step (serialized) check
    check("strict_nominal_muon_rejected", not V2.strict_step_number(0.005, V2.STEP_LR_MUON_DECIMAL, V2.STEP_LR_MUON_LE))
    check("strict_nominal_aux_rejected", not V2.strict_step_number(0.0022, V2.STEP_LR_AUX_DECIMAL, V2.STEP_LR_AUX_LE))
    check("strict_nominal_momentum_rejected", not V2.strict_step_number(0.95, V2.STEP_MOMENTUM_DECIMAL, V2.STEP_MOMENTUM_LE))
    # adjacent float32 both directions rejected
    m = f32(0.95)
    up = struct.unpack("<f", struct.pack("<I", struct.unpack("<I", struct.pack("<f", m))[0] + 1))[0]
    dn = struct.unpack("<f", struct.pack("<I", struct.unpack("<I", struct.pack("<f", m))[0] - 1))[0]
    check("strict_momentum_adjacent_up_rejected", not V2.strict_step_number(up, V2.STEP_MOMENTUM_DECIMAL, V2.STEP_MOMENTUM_LE))
    check("strict_momentum_adjacent_down_rejected", not V2.strict_step_number(dn, V2.STEP_MOMENTUM_DECIMAL, V2.STEP_MOMENTUM_LE))
    # wrong type / bool / nonfinite / missing rejected
    check("strict_bool_rejected", not V2.strict_step_number(True, V2.STEP_LR_MUON_DECIMAL, V2.STEP_LR_MUON_LE))
    check("strict_string_rejected", not V2.strict_step_number("0.004999999888", V2.STEP_LR_MUON_DECIMAL, V2.STEP_LR_MUON_LE))
    check("strict_none_rejected", not V2.strict_step_number(None, V2.STEP_LR_MUON_DECIMAL, V2.STEP_LR_MUON_LE))
    check("strict_nan_rejected", not V2.strict_step_number(float("nan"), V2.STEP_LR_MUON_DECIMAL, V2.STEP_LR_MUON_LE))
    check("strict_inf_rejected", not V2.strict_step_number(float("inf"), V2.STEP_LR_MUON_DECIMAL, V2.STEP_LR_MUON_LE))
    # nominal literal helper
    check("nominal_muon_ok", V2.nominal_literal(0.005, V2.NOMINAL_LR_MUON))
    check("nominal_aux_ok", V2.nominal_literal(0.0022, V2.NOMINAL_LR_AUX))
    check("nominal_momentum_ok", V2.nominal_literal(0.95, V2.NOMINAL_MOMENTUM))
    check("nominal_bool_rejected", not V2.nominal_literal(True, 1.0))


def test_genuine_host_fixture():
    fixture = os.path.join(os.path.dirname(HERE), "build", "private-data", "loss1c", "host-ok-1", "manifest.json")
    if not os.path.isfile(fixture):
        print("SKIP genuine_host_fixture (absent)")
        return
    with open(fixture, "r", encoding="utf-8") as h:
        m = json.load(h)
    failures = step_metadata_ok(m)
    check("genuine_host_fixture_step_metadata_ok", failures == [])
    # the fixture uses the native serialization text for the step decimals
    with open(fixture, "r", encoding="utf-8") as h:
        text = h.read()
    check("genuine_host_fixture_native_text", "0.004999999888" in text and "0.002199999988" in text and "0.9499999881" in text)
    # v1 validator (tolerance) would fail the same fixture on step momentum:
    # confirm v2 accepts and the fixture's step decimals are exactly frozen.
    check("genuine_host_fixture_provenance_nominal",
          V2.nominal_literal(m["provenance"]["effective_lr"]["muon"], V2.NOMINAL_LR_MUON) and
          V2.nominal_literal(m["provenance"]["effective_lr"]["aux_adam"], V2.NOMINAL_LR_AUX) and
          V2.nominal_literal(m["provenance"]["momentum"], V2.NOMINAL_MOMENTUM))


def build_fixture(loss1a_manifest, loss1a_dir, out_dir):
    """Build a synthetic capture dir with native-serialized step metadata."""
    with open(loss1a_manifest, "r", encoding="utf-8") as h:
        loss1a = json.load(h)
    os.makedirs(out_dir, exist_ok=True)
    step1 = {t["name"]: t for t in loss1a["steps"][0]["tensors"]}
    step2 = {t["name"]: t for t in loss1a["steps"][1]["tensors"]}
    files = {}
    for suffix in V2.SUFFIXES:
        for role in V2.ROLES:
            name = "step1.%s.%s" % (role, suffix)
            with open(os.path.join(loss1a_dir, step1[name]["file"]), "rb") as h:
                files[name] = h.read()
    for suffix in V2.SUFFIXES:
        for role in V2.ROLES:
            name = "step2.%s.%s" % (role, suffix)
            if role == "pre_w":
                files[name] = files["step1.post_w.%s" % suffix]
            elif role == "pre_momentum":
                files[name] = files["step1.post_momentum.%s" % suffix]
            else:
                with open(os.path.join(loss1a_dir, step2[name]["file"]), "rb") as h:
                    files[name] = h.read()
    records = {}
    for step in (1, 2):
        for suffix in V2.SUFFIXES:
            shape, fan_out, fan_in = V2.SUFFIX_SHAPE[suffix]
            for role in V2.ROLES:
                name = "step%d.%s.%s" % (step, role, suffix)
                data = files[name]
                with open(os.path.join(out_dir, name + ".f32"), "wb") as h:
                    h.write(data)
                records[name] = {
                    "name": name, "file": name + ".f32", "role": role, "suffix": suffix,
                    "layer": 9, "shape": list(shape), "fan_out": fan_out, "fan_in": fan_in,
                    "elements": shape[0] * shape[1], "offset": 0, "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
    steps = []
    for step in (1, 2):
        steps.append({
            "step": step,
            "batch_ids": list(range((step - 1) * 8, step * 8)),
            "loss": 7.2,
            "effective_lr": {
                "muon": float(native_num(0.005)),
                "aux_adam": float(native_num(0.0022)),
                "momentum": float(native_num(0.95)),
                "nesterov": True, "ns_steps": 5, "optimizer_step": step,
                "backend": V2.BACKEND,
            },
            "status": {"ok": True, "published": True, "failed": False, "capture_failed": False,
                       "rpc_status": 0, "fallback": False, "output_finite": True,
                       "update_error": False, "health_ok": True, "candidate_valid": True,
                       "post_state_recorded": True},
            "qnn": {"prepared": True, "executed": True, "app_read_validated": True,
                    "input_finite": True, "target_finite": True, "parameters_finite": True,
                    "example_count": 8, "example_loss_finite": [True] * 8,
                    "example_gradient_finite": [True] * 8, "example_output_finite": [True] * 8,
                    "batch_loss_finite": True, "batch_gradient_finite": True,
                    "updated_state_finite": True, "backend": V2.BACKEND},
            "hvx": {"rpc_status": 0, "fallback": False, "output_finite": True, "kernel_status": 0,
                    "worker_count": 8, "worker_count_dim": 8, "ns_steps": 5,
                    "worker_identity_ok": True, "ok": True},
            "tensors": [records["step%d.%s.%s" % (step, role, suffix)]
                        for suffix in V2.SUFFIXES for role in V2.ROLES],
        })
    manifest = {
        "schema": V2.SCHEMA,
        "flags": {"host_only": False, "qnn_evidence": True, "qnn_comparison": True,
                  "numerical_terminal": False, "synthetic_only": True,
                  "capture_adapter": True, "python_replay": True},
        "capture_adapter": {"instance_only": True, "production_hook": False, "layer_zero_based": 9},
        "provenance": {**V2.PROVENANCE, "effective_lr": {"muon": 0.005, "aux_adam": 0.0022},
                       "momentum": 0.95, "nesterov": True, "ns_steps": 5, "note": "synthetic-fixture-v2"},
        "steps": steps,
    }
    write_manifest(out_dir, manifest)
    return manifest


def write_manifest(out_dir, manifest):
    # Write with native-like serialization: json.dumps writes floats with repr
    # (shortest round-trip), which for these float32 values yields the same
    # frozen decimals as C++ setprecision(10).
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as h:
        json.dump(manifest, h, indent=2)


def run(d, loss1a_manifest, expect, expect_failure=None, name=""):
    result = {"terminal": None, "failures": []}
    try:
        V2.validate(d, loss1a_manifest)
        result["terminal"] = "LOSS1C_CAPTURE_SUPPORTED"
    except V2.Blocked:
        result["terminal"] = "BLOCKED"
    except V2.ContractFailure as exc:
        result["terminal"] = "LOSS1C_CAPTURE_CONTRACT_FAILED"
        result["failures"] = list(exc.args[0]) if exc.args else []
    ok = result["terminal"] == expect
    if expect_failure is not None:
        ok = ok and expect_failure in result["failures"]
    print("%s %s terminal=%s%s" % ("PASS" if ok else "FAIL", name, result["terminal"],
                                   (" failure=%s" % expect_failure) if expect_failure else ""))
    return ok


def main():
    loss1a_manifest = "build/private-data/loss1a/manifest.json"
    loss1a_dir = os.path.dirname(loss1a_manifest)
    if not os.path.isfile(loss1a_manifest):
        print("SKIP loss1a manifest not present")
        return 0
    test_frozen_values()
    test_genuine_host_fixture()
    with tempfile.TemporaryDirectory() as tmp:
        base = os.path.join(tmp, "base")
        m = build_fixture(loss1a_manifest, loss1a_dir, base)
        check("positive_v2_fixture", run(base, loss1a_manifest, "LOSS1C_CAPTURE_SUPPORTED", name="positive"))
        # negative: nominal .95 at step
        d = os.path.join(tmp, "neg_nominal95")
        os.makedirs(d)
        mm = copy.deepcopy(m)
        mm["steps"][0]["effective_lr"]["momentum"] = 0.95
        write_manifest(d, mm)
        for suffix in V2.SUFFIXES:
            for role in V2.ROLES:
                name = "step1.%s.%s.f32" % (role, suffix)
                with open(os.path.join(base, name), "rb") as h:
                    with open(os.path.join(d, name), "wb") as o:
                        o.write(h.read())
        for step in (1, 2):
            for suffix in V2.SUFFIXES:
                for role in V2.ROLES:
                    if step == 1:
                        continue
                    name = "step%d.%s.%s.f32" % (step, role, suffix)
                    with open(os.path.join(base, name), "rb") as h:
                        with open(os.path.join(d, name), "wb") as o:
                            o.write(h.read())
        # simpler: copy base files then overwrite manifest
        import shutil
        shutil.rmtree(d)
        shutil.copytree(base, d)
        write_manifest(d, mm)
        check("neg_nominal_95_at_step", run(d, loss1a_manifest, "LOSS1C_CAPTURE_CONTRACT_FAILED",
                                            "step1_momentum_serialized_exact", "neg_nominal_95"))
        # negative: adjacent f32 up/down for momentum at step
        mm = copy.deepcopy(m)
        up = struct.unpack("<f", struct.pack("<I", struct.unpack("<I", struct.pack("<f", f32(0.95)))[0] + 1))[0]
        mm["steps"][0]["effective_lr"]["momentum"] = up
        d = os.path.join(tmp, "neg_adj_up"); shutil.copytree(base, d); write_manifest(d, mm)
        check("neg_adjacent_up", run(d, loss1a_manifest, "LOSS1C_CAPTURE_CONTRACT_FAILED",
                                     "step1_momentum_serialized_exact", "neg_adjacent_up"))
        mm = copy.deepcopy(m)
        dn = struct.unpack("<f", struct.pack("<I", struct.unpack("<I", struct.pack("<f", f32(0.95)))[0] - 1))[0]
        mm["steps"][0]["effective_lr"]["momentum"] = dn
        d = os.path.join(tmp, "neg_adj_dn"); shutil.copytree(base, d); write_manifest(d, mm)
        check("neg_adjacent_down", run(d, loss1a_manifest, "LOSS1C_CAPTURE_CONTRACT_FAILED",
                                       "step1_momentum_serialized_exact", "neg_adjacent_down"))
        # negative: wrong type (bool) and string at step
        mm = copy.deepcopy(m); mm["steps"][0]["effective_lr"]["muon"] = True
        d = os.path.join(tmp, "neg_bool"); shutil.copytree(base, d); write_manifest(d, mm)
        check("neg_bool", run(d, loss1a_manifest, "LOSS1C_CAPTURE_CONTRACT_FAILED",
                              "step1_lr_muon_serialized_exact", "neg_bool"))
        mm = copy.deepcopy(m); mm["steps"][0]["effective_lr"]["aux_adam"] = "0.002199999988"
        d = os.path.join(tmp, "neg_str"); shutil.copytree(base, d); write_manifest(d, mm)
        check("neg_string", run(d, loss1a_manifest, "LOSS1C_CAPTURE_CONTRACT_FAILED",
                                "step1_lr_aux_serialized_exact", "neg_string"))
        # negative: missing field
        mm = copy.deepcopy(m); del mm["steps"][1]["effective_lr"]["momentum"]
        d = os.path.join(tmp, "neg_missing"); shutil.copytree(base, d); write_manifest(d, mm)
        check("neg_missing", run(d, loss1a_manifest, "LOSS1C_CAPTURE_CONTRACT_FAILED",
                                 "step2_momentum_serialized_exact", "neg_missing"))
        # negative: zero initial state corruption (nonzero initial momentum tensor)
        d = os.path.join(tmp, "neg_initial_momentum"); shutil.copytree(base, d)
        target = os.path.join(d, "step1.pre_momentum.wq.f32")
        data = bytearray(open(target, "rb").read()); data[0] ^= 0x01
        with open(target, "wb") as h: h.write(bytes(data))
        mm = copy.deepcopy(m)
        for t in mm["steps"][0]["tensors"]:
            if t["name"] == "step1.pre_momentum.wq":
                t["sha256"] = hashlib.sha256(bytes(data)).hexdigest()
        write_manifest(d, mm)
        check("neg_zero_initial_state_corruption", run(d, loss1a_manifest, "LOSS1C_CAPTURE_CONTRACT_FAILED",
                                                       "initial_momentum_zero_cpu_wq", "neg_initial_state"))
        # negative: provenance nominal changed (should fail nominal check, step still exact)
        mm = copy.deepcopy(m); mm["provenance"]["momentum"] = 0.9500000001
        d = os.path.join(tmp, "neg_prov"); shutil.copytree(base, d); write_manifest(d, mm)
        check("neg_provenance_nominal", run(d, loss1a_manifest, "LOSS1C_CAPTURE_CONTRACT_FAILED",
                                            "provenance_momentum_nominal", "neg_provenance"))
    print("validator_v2_fixtures=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
