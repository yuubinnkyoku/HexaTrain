#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Isolated synthetic fixtures and negative cases for validate_loss1c_capture.py.

Offline only: builds synthetic capture directories from the loss-1a manifest and
tensors (the loss-1a capture is the CPU reference for the initial W and zero
momentum), mutates them for negative cases, and invokes the validator in-process.
It never runs the runner, ADB, the device, or any build.
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import validate_loss1c_capture as V  # noqa: E402

SUFFIXES = V.SUFFIXES
ROLES = V.ROLES


def write_bytes(path, data):
    with open(path, "wb") as handle:
        handle.write(data)


def build_synthetic(loss1a_manifest_path, loss1a_dir, out_dir):
    with open(loss1a_manifest_path, "r", encoding="utf-8") as handle:
        loss1a = json.load(handle)
    os.makedirs(out_dir, exist_ok=True)
    step1 = {t["name"]: t for t in loss1a["steps"][0]["tensors"]}
    step2 = {t["name"]: t for t in loss1a["steps"][1]["tensors"]}
    files = {}
    # step1: use loss-1a tensors directly (pre_w/pre_momentum/gradient/post_w/post_momentum).
    for suffix in SUFFIXES:
        for role in ROLES:
            name = "step1.%s.%s" % (role, suffix)
            src = os.path.join(loss1a_dir, step1[name]["file"])
            with open(src, "rb") as handle:
                files[name] = handle.read()
    # step2: pre_w/pre_momentum = step1 post (continuity), gradient = loss-1a step2
    # gradient, post_w/post_momentum = loss-1a step2 post.
    for suffix in SUFFIXES:
        for role in ROLES:
            name = "step2.%s.%s" % (role, suffix)
            if role == "pre_w":
                files[name] = files["step1.post_w.%s" % suffix]
            elif role == "pre_momentum":
                files[name] = files["step1.post_momentum.%s" % suffix]
            else:
                src = os.path.join(loss1a_dir, step2[name]["file"])
                with open(src, "rb") as handle:
                    files[name] = handle.read()
    records = {}
    for step in (1, 2):
        for suffix in SUFFIXES:
            shape, fan_out, fan_in = V.SUFFIX_SHAPE[suffix]
            for role in ROLES:
                name = "step%d.%s.%s" % (step, role, suffix)
                data = files[name]
                file_name = name + ".f32"
                write_bytes(os.path.join(out_dir, file_name), data)
                records[name] = {
                    "name": name,
                    "file": file_name,
                    "role": role,
                    "suffix": suffix,
                    "layer": 9,
                    "shape": list(shape),
                    "fan_out": fan_out,
                    "fan_in": fan_in,
                    "elements": shape[0] * shape[1],
                    "offset": 0,
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
    steps = []
    for step in (1, 2):
        steps.append({
            "step": step,
            "batch_ids": list(range((step - 1) * 8, step * 8)),
            "loss": 7.2,
            "effective_lr": {
                "muon": V.LR_MUON,
                "aux_adam": V.LR_AUX,
                "momentum": V.MOMENTUM,
                "nesterov": True,
                "ns_steps": V.NS_STEPS,
                "optimizer_step": step,
                "backend": V.BACKEND,
            },
            "status": {
                "ok": True, "published": True, "failed": False, "capture_failed": False,
                "rpc_status": 0, "fallback": False, "output_finite": True,
                "update_error": False, "health_ok": True, "candidate_valid": True,
                "post_state_recorded": True,
            },
            "qnn": {
                "prepared": True, "executed": True, "app_read_validated": True,
                "input_finite": True, "target_finite": True, "parameters_finite": True,
                "example_count": 8,
                "example_loss_finite": [True] * 8,
                "example_gradient_finite": [True] * 8,
                "example_output_finite": [True] * 8,
                "batch_loss_finite": True, "batch_gradient_finite": True,
                "updated_state_finite": True, "backend": V.BACKEND,
            },
            "hvx": {
                "rpc_status": 0, "fallback": False, "output_finite": True,
                "kernel_status": 0, "worker_count": 8, "worker_count_dim": 8,
                "ns_steps": V.NS_STEPS, "worker_identity_ok": True, "ok": True,
            },
            "tensors": [records["step%d.%s.%s" % (step, role, suffix)]
                        for suffix in SUFFIXES for role in ROLES],
        })
    manifest = {
        "schema": V.SCHEMA,
        "flags": {
            "host_only": False, "qnn_evidence": True, "qnn_comparison": True,
            "numerical_terminal": False, "synthetic_only": True,
            "capture_adapter": True, "python_replay": True,
        },
        "capture_adapter": {
            "instance_only": True, "production_hook": False, "layer_zero_based": 9,
        },
        "provenance": {
            **V.PROVENANCE,
            "effective_lr": {"muon": V.LR_MUON, "aux_adam": V.LR_AUX},
            "momentum": V.MOMENTUM, "nesterov": True, "ns_steps": V.NS_STEPS,
            "note": "synthetic-fixture",
        },
        "steps": steps,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return manifest


def run(capture_dir, loss1a_manifest_path, expect_terminal, expect_failure=None, name=""):
    result = {"ok": False, "terminal": None, "failures": []}
    try:
        V.validate(capture_dir, loss1a_manifest_path)
        result["terminal"] = "LOSS1C_CAPTURE_SUPPORTED"
    except V.Blocked as exc:
        result["terminal"] = "BLOCKED"
        result["blocked"] = str(exc)
    except V.ContractFailure as exc:
        result["terminal"] = "LOSS1C_CAPTURE_CONTRACT_FAILED"
        result["failures"] = list(exc.args[0]) if exc.args else []
    ok = result["terminal"] == expect_terminal
    if expect_failure is not None:
        ok = ok and (expect_failure in result["failures"])
    print("%s %s terminal=%s%s" % ("PASS" if ok else "FAIL", name, result["terminal"],
                                   (" failure=%s" % expect_failure) if expect_failure else ""))
    return ok


def mutate(manifest, fn):
    fn(manifest)


def main():
    loss1a_manifest = sys.argv[1] if len(sys.argv) > 1 else "build/private-data/loss1a/manifest.json"
    loss1a_dir = os.path.dirname(loss1a_manifest)
    if not os.path.isfile(loss1a_manifest):
        print("SKIP loss1a manifest not present: %s" % loss1a_manifest)
        return 0
    fails = 0
    with tempfile.TemporaryDirectory() as tmp:
        base = os.path.join(tmp, "base")
        build_synthetic(loss1a_manifest, loss1a_dir, base)
        fails += not run(base, loss1a_manifest, "LOSS1C_CAPTURE_SUPPORTED", name="positive")

        # Negative: wrong schema.
        d = os.path.join(tmp, "neg_schema")
        shutil.copytree(base, d)
        with open(os.path.join(d, "manifest.json"), "r", encoding="utf-8") as h:
            m = json.load(h)
        m["schema"] = "loss1a.host_capture.v1"
        with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as h:
            json.dump(m, h)
        fails += not run(d, loss1a_manifest, "LOSS1C_CAPTURE_CONTRACT_FAILED", "schema", "neg_schema")

        # Negative: host_only true / qnn_evidence false (host fake flags).
        d = os.path.join(tmp, "neg_flags")
        shutil.copytree(base, d)
        with open(os.path.join(d, "manifest.json"), "r", encoding="utf-8") as h:
            m = json.load(h)
        m["flags"]["host_only"] = True
        m["flags"]["qnn_evidence"] = False
        with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as h:
            json.dump(m, h)
        fails += not run(d, loss1a_manifest, "LOSS1C_CAPTURE_CONTRACT_FAILED",
                         "flag_host_only_false", "neg_flags_host_only")

        # Negative: one bad example of 8.
        d = os.path.join(tmp, "neg_example")
        shutil.copytree(base, d)
        with open(os.path.join(d, "manifest.json"), "r", encoding="utf-8") as h:
            m = json.load(h)
        m["steps"][1]["qnn"]["example_gradient_finite"][3] = False
        with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as h:
            json.dump(m, h)
        fails += not run(d, loss1a_manifest, "LOSS1C_CAPTURE_CONTRACT_FAILED",
                         "step2_qnn_example_gradient_finite_8_true", "neg_bad_example")

        # Negative: HVX fallback true / worker count 7.
        d = os.path.join(tmp, "neg_hvx")
        shutil.copytree(base, d)
        with open(os.path.join(d, "manifest.json"), "r", encoding="utf-8") as h:
            m = json.load(h)
        m["steps"][0]["hvx"]["fallback"] = True
        m["steps"][0]["hvx"]["worker_count"] = 7
        with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as h:
            json.dump(m, h)
        fails += not run(d, loss1a_manifest, "LOSS1C_CAPTURE_CONTRACT_FAILED",
                         "step1_hvx_fallback", "neg_hvx_fallback")

        # Negative: sha256 mismatch (tampered tensor file).
        d = os.path.join(tmp, "neg_sha")
        shutil.copytree(base, d)
        target = os.path.join(d, "step1.gradient.wq.f32")
        with open(target, "r+b") as h:
            data = bytearray(h.read())
            data[0] ^= 0xFF
            h.seek(0)
            h.write(data)
        fails += not run(d, loss1a_manifest, "LOSS1C_CAPTURE_CONTRACT_FAILED",
                         "step1.gradient.wq_sha256", "neg_sha256")

        # Negative: non-finite tensor (NaN) with updated sha256.
        d = os.path.join(tmp, "neg_nan")
        shutil.copytree(base, d)
        target = os.path.join(d, "step1.post_w.wq.f32")
        data = bytearray(open(target, "rb").read())
        data[0:4] = b"\x00\x00\xc0\x7f"  # NaN
        write_bytes(target, bytes(data))
        new_sha = hashlib.sha256(bytes(data)).hexdigest()
        with open(os.path.join(d, "manifest.json"), "r", encoding="utf-8") as h:
            m = json.load(h)
        for t in m["steps"][0]["tensors"]:
            if t["name"] == "step1.post_w.wq":
                t["sha256"] = new_sha
        with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as h:
            json.dump(m, h)
        fails += not run(d, loss1a_manifest, "LOSS1C_CAPTURE_CONTRACT_FAILED",
                         "step1.post_w.wq_finite", "neg_nan")

        # Negative: zero gradient.
        d = os.path.join(tmp, "neg_zero_grad")
        shutil.copytree(base, d)
        target = os.path.join(d, "step2.gradient.ffn_w2.f32")
        data = bytes(len(open(target, "rb").read()))
        write_bytes(target, data)
        with open(os.path.join(d, "manifest.json"), "r", encoding="utf-8") as h:
            m = json.load(h)
        for t in m["steps"][1]["tensors"]:
            if t["name"] == "step2.gradient.ffn_w2":
                t["sha256"] = hashlib.sha256(data).hexdigest()
        with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as h:
            json.dump(m, h)
        fails += not run(d, loss1a_manifest, "LOSS1C_CAPTURE_CONTRACT_FAILED",
                         "step2.gradient.ffn_w2_nonzero_gradient", "neg_zero_gradient")

        # Negative: step continuity broken (step2 pre_w file differs from step1
        # post_w; manifest sha updated so only continuity fails).
        d = os.path.join(tmp, "neg_continuity")
        shutil.copytree(base, d)
        target = os.path.join(d, "step2.pre_w.wq.f32")
        data = bytearray(open(target, "rb").read())
        data[0] ^= 0x01
        write_bytes(target, bytes(data))
        with open(os.path.join(d, "manifest.json"), "r", encoding="utf-8") as h:
            m = json.load(h)
        for t in m["steps"][1]["tensors"]:
            if t["name"] == "step2.pre_w.wq":
                t["sha256"] = hashlib.sha256(bytes(data)).hexdigest()
        with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as h:
            json.dump(m, h)
        fails += not run(d, loss1a_manifest, "LOSS1C_CAPTURE_CONTRACT_FAILED",
                         "continuity_step2_pre_w_wq", "neg_continuity")

        # Negative: initial W differs from CPU (loss-1a) digest (file bytes
        # differ; manifest sha updated so only initial_w_matches_cpu fails).
        d = os.path.join(tmp, "neg_initial_w")
        shutil.copytree(base, d)
        target = os.path.join(d, "step1.pre_w.ffn_w1.f32")
        data = bytearray(open(target, "rb").read())
        data[0] ^= 0x02
        write_bytes(target, bytes(data))
        with open(os.path.join(d, "manifest.json"), "r", encoding="utf-8") as h:
            m = json.load(h)
        for t in m["steps"][0]["tensors"]:
            if t["name"] == "step1.pre_w.ffn_w1":
                t["sha256"] = hashlib.sha256(bytes(data)).hexdigest()
        with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as h:
            json.dump(m, h)
        fails += not run(d, loss1a_manifest, "LOSS1C_CAPTURE_CONTRACT_FAILED",
                         "initial_w_matches_cpu_ffn_w1", "neg_initial_w")

        # Negative: unsafe file name in manifest record.
        d = os.path.join(tmp, "neg_unsafe")
        shutil.copytree(base, d)
        with open(os.path.join(d, "manifest.json"), "r", encoding="utf-8") as h:
            m = json.load(h)
        m["steps"][0]["tensors"][0]["file"] = "../escape.f32"
        with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as h:
            json.dump(m, h)
        fails += not run(d, loss1a_manifest, "LOSS1C_CAPTURE_CONTRACT_FAILED",
                         "step1.pre_w.wq_file_unsafe", "neg_unsafe_path")

        # Negative: missing tensor count (drop one record).
        d = os.path.join(tmp, "neg_count")
        shutil.copytree(base, d)
        with open(os.path.join(d, "manifest.json"), "r", encoding="utf-8") as h:
            m = json.load(h)
        m["steps"][1]["tensors"] = m["steps"][1]["tensors"][:-1]
        with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as h:
            json.dump(m, h)
        fails += not run(d, loss1a_manifest, "LOSS1C_CAPTURE_CONTRACT_FAILED",
                         "tensor_count_60", "neg_tensor_count")

        # Negative: one failed step (not published).
        d = os.path.join(tmp, "neg_failed_step")
        shutil.copytree(base, d)
        with open(os.path.join(d, "manifest.json"), "r", encoding="utf-8") as h:
            m = json.load(h)
        m["steps"][1]["status"]["failed"] = True
        m["steps"][1]["status"]["published"] = False
        with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as h:
            json.dump(m, h)
        fails += not run(d, loss1a_manifest, "LOSS1C_CAPTURE_CONTRACT_FAILED",
                         "step2_status_published", "neg_failed_step")

        # Infrastructure: missing capture dir -> BLOCKED.
        fails += not run(os.path.join(tmp, "does-not-exist"), loss1a_manifest,
                         "BLOCKED", name="blocked_missing_dir")

        # Infrastructure: missing loss-1a manifest -> BLOCKED.
        fails += not run(base, os.path.join(tmp, "no-loss1a.json"), "BLOCKED",
                         name="blocked_missing_loss1a")

        # Infrastructure: malformed manifest JSON -> BLOCKED.
        d = os.path.join(tmp, "blocked_json")
        shutil.copytree(base, d)
        with open(os.path.join(d, "manifest.json"), "w", encoding="utf-8") as h:
            h.write("{not json")
        fails += not run(d, loss1a_manifest, "BLOCKED", name="blocked_bad_json")

    print("validator_fixtures=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
