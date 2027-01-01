#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline contract validator v2 for the loss-1c headless capture (capture-9).

Version 2 replaces the capture-1 tolerance helper on the serialized step
`effective_lr` metadata with STRICT exact equality to the frozen production
float32 decimals and their binary32 little-endian representations.  No
tolerance increase is allowed.

  step effective_lr.muon     : JSON numeric exactly 0.004999999888 (f32 0ad7a33b)
  step effective_lr.aux_adam : JSON numeric exactly 0.002199999988 (f32 e02d103b)
  step effective_lr.momentum : JSON numeric exactly 0.9499999881   (f32 3333733f)

Nominal provenance literals (`provenance.effective_lr.muon` 0.005, `aux_adam`
0.0022, `momentum` 0.95) are checked separately as exact literal values.
Booleans, non-finite values, wrong types and missing fields are rejected.

This is a CONTRACT-ONLY validator: it never runs the runner, ADB, the device
or any build, and it makes NO accuracy claim and applies NO numeric acceptance
band.  Independent replay of the captured tensors happens after capture.

Terminal classes:
  LOSS1C_CAPTURE_SUPPORTED        every contract check passed
  LOSS1C_CAPTURE_CONTRACT_FAILED  capture exported but a contract check failed
  BLOCKED                         infrastructure problem (missing/unreadable
                                  capture or reference manifest)

Usage:
  python scripts/validate_loss1c_capture.py \
      --capture-dir build/private-data/loss1c-device/<run-uuid> \
      --loss1a-manifest build/private-data/loss1a/manifest.json \
      [--report build/private-data/loss1c-device/validation.json]
"""
import argparse
import hashlib
import json
import math
import os
import struct
import sys

SCHEMA = "loss1c.headless_capture.v1"
BACKEND = "QNN_HTP+HVX_W8"
SUFFIX_SHAPE = {
    "wq": ((64, 64), 64, 64),
    "wk": ((64, 64), 64, 64),
    "wv": ((64, 64), 64, 64),
    "wo": ((64, 64), 64, 64),
    "ffn_w1": ((64, 128), 128, 64),
    "ffn_w2": ((128, 64), 64, 128),
}
ROLES = ("pre_w", "pre_momentum", "gradient", "post_w", "post_momentum")
SUFFIXES = ("wq", "wk", "wv", "wo", "ffn_w1", "ffn_w2")
PROVENANCE = {
    "model": "headwise_g1_sigmoid",
    "seed": 1,
    "initializer": "tiny_lm::initialParameters",
    "stream": "LCG x0=20270102 x=(1664525x+1013904223) mod 2^32 token=x>>22",
    "batches": 2,
    "batch_size": 8,
    "tokens": 32,
}
# Nominal provenance literal values (separate from the serialized step values).
NOMINAL_LR_MUON = 0.005
NOMINAL_LR_AUX = 0.0022
NOMINAL_MOMENTUM = 0.95
NS_STEPS = 5

# Frozen production float32 values serialized by C++ std::setprecision(10) and
# their binary32 little-endian bytes.  Exact JSON numeric equality is required.
STEP_LR_MUON_DECIMAL = "0.004999999888"
STEP_LR_AUX_DECIMAL = "0.002199999988"
STEP_MOMENTUM_DECIMAL = "0.9499999881"
STEP_LR_MUON_LE = "0ad7a33b"
STEP_LR_AUX_LE = "e02d103b"
STEP_MOMENTUM_LE = "3333733f"


class Blocked(Exception):
    pass


class ContractFailure(Exception):
    pass


def load_json(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError) as exc:
        raise Blocked("cannot read/parse %s: %s" % (path, exc))


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def finite_float32s(data):
    if len(data) % 4 != 0:
        return False
    count = len(data) // 4
    if count == 0:
        return True
    values = struct.unpack("<%df" % count, data)
    for value in values:
        if not math.isfinite(value):
            return False
    return True


def nonzero_float32s(data):
    count = len(data) // 4
    if count == 0:
        return False
    values = struct.unpack("<%df" % count, data)
    return any(value != 0.0 for value in values)


def safe_name(name):
    return (
        isinstance(name, str)
        and name != ""
        and "/" not in name
        and "\\" not in name
        and ".." not in name
        and name not in (".", "..")
    )


def strict_step_number(value, decimal_text, le_hex):
    """True iff `value` is a JSON number (not bool), finite, exactly equal to
    the frozen decimal value, and its binary32 LE bytes equal `le_hex`."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if not math.isfinite(float(value)):
        return False
    frozen = float(decimal_text)
    if float(value) != frozen:
        return False
    try:
        packed = struct.pack("<f", float(value)).hex()
    except (OverflowError, struct.error):
        return False
    return packed == le_hex


def nominal_literal(value, target):
    """Exact nominal provenance literal (not bool, finite, equal)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if not math.isfinite(float(value)):
        return False
    return float(value) == float(target)


def check(condition, failures, name):
    if not condition:
        failures.append(name)


def expected_tensors():
    for step in (1, 2):
        for suffix in SUFFIXES:
            shape, fan_out, fan_in = SUFFIX_SHAPE[suffix]
            for role in ROLES:
                name = "step%d.%s.%s" % (step, role, suffix)
                yield {
                    "step": step,
                    "role": role,
                    "suffix": suffix,
                    "name": name,
                    "file": name + ".f32",
                    "shape": list(shape),
                    "fan_out": fan_out,
                    "fan_in": fan_in,
                    "elements": shape[0] * shape[1],
                }


def validate(capture_dir, loss1a_manifest):
    failures = []
    if not os.path.isdir(capture_dir):
        raise Blocked("capture dir missing: %s" % capture_dir)
    manifest_path = os.path.join(capture_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        raise Blocked("manifest.json missing in %s" % capture_dir)
    manifest = load_json(manifest_path)
    loss1a = load_json(loss1a_manifest)

    check(manifest.get("schema") == SCHEMA, failures, "schema")
    flags = manifest.get("flags")
    if not isinstance(flags, dict):
        failures.append("flags_missing")
        flags = {}
    check(flags.get("host_only") is False, failures, "flag_host_only_false")
    check(flags.get("qnn_evidence") is True, failures, "flag_qnn_evidence_true")
    check(flags.get("qnn_comparison") is True, failures, "flag_qnn_comparison_true")
    check(flags.get("synthetic_only") is True, failures, "flag_synthetic_only_true")
    check(flags.get("numerical_terminal") is False, failures, "flag_numerical_terminal_false")
    check(flags.get("capture_adapter") is True, failures, "flag_capture_adapter_true")
    adapter = manifest.get("capture_adapter")
    if not isinstance(adapter, dict):
        failures.append("capture_adapter_missing")
        adapter = {}
    check(adapter.get("instance_only") is True, failures, "adapter_instance_only")
    check(adapter.get("production_hook") is False, failures, "adapter_no_production_hook")
    check(adapter.get("layer_zero_based") == 9, failures, "adapter_layer9")

    prov = manifest.get("provenance")
    if not isinstance(prov, dict):
        failures.append("provenance_missing")
        prov = {}
    for key, expected in PROVENANCE.items():
        check(prov.get(key) == expected, failures, "provenance_%s" % key)
    check(prov.get("seed") == 1, failures, "provenance_seed")
    lr = prov.get("effective_lr")
    if not isinstance(lr, dict):
        failures.append("provenance_effective_lr_missing")
        lr = {}
    check(nominal_literal(lr.get("muon"), NOMINAL_LR_MUON), failures, "provenance_lr_muon_nominal")
    check(nominal_literal(lr.get("aux_adam"), NOMINAL_LR_AUX), failures, "provenance_lr_aux_nominal")
    check(nominal_literal(prov.get("momentum"), NOMINAL_MOMENTUM), failures, "provenance_momentum_nominal")
    check(prov.get("nesterov") is True, failures, "provenance_nesterov")
    check(prov.get("ns_steps") == NS_STEPS, failures, "provenance_ns_steps")

    steps = manifest.get("steps")
    if not isinstance(steps, list) or len(steps) != 2:
        failures.append("steps_exactly_2")
        raise ContractFailure(failures)
    tensors_by_name = {}
    for index, step in enumerate(steps):
        number = index + 1
        if not isinstance(step, dict):
            failures.append("step%d_not_object" % number)
            continue
        check(step.get("step") == number, failures, "step%d_number" % number)
        check(step.get("batch_ids") == list(range((number - 1) * 8, number * 8)),
              failures, "step%d_batch_ids" % number)
        loss = step.get("loss")
        check(isinstance(loss, (int, float)) and math.isfinite(float(loss)),
              failures, "step%d_loss_finite" % number)
        elr = step.get("effective_lr")
        if not isinstance(elr, dict):
            failures.append("step%d_effective_lr_missing" % number)
            elr = {}
        check(strict_step_number(elr.get("muon"), STEP_LR_MUON_DECIMAL, STEP_LR_MUON_LE),
              failures, "step%d_lr_muon_serialized_exact" % number)
        check(strict_step_number(elr.get("aux_adam"), STEP_LR_AUX_DECIMAL, STEP_LR_AUX_LE),
              failures, "step%d_lr_aux_serialized_exact" % number)
        check(strict_step_number(elr.get("momentum"), STEP_MOMENTUM_DECIMAL, STEP_MOMENTUM_LE),
              failures, "step%d_momentum_serialized_exact" % number)
        check(elr.get("nesterov") is True, failures, "step%d_nesterov" % number)
        check(elr.get("ns_steps") == NS_STEPS, failures, "step%d_ns_steps" % number)
        check(elr.get("optimizer_step") == number, failures, "step%d_optimizer_step" % number)
        check(elr.get("backend") == BACKEND, failures, "step%d_backend" % number)

        status = step.get("status")
        if not isinstance(status, dict):
            failures.append("step%d_status_missing" % number)
            status = {}
        check(status.get("ok") is True, failures, "step%d_status_ok" % number)
        check(status.get("published") is True, failures, "step%d_status_published" % number)
        check(status.get("failed") is False, failures, "step%d_status_failed" % number)
        check(status.get("capture_failed") is False, failures, "step%d_status_capture_failed" % number)
        check(status.get("rpc_status") == 0, failures, "step%d_status_rpc_status" % number)
        check(status.get("fallback") is False, failures, "step%d_status_fallback" % number)
        check(status.get("output_finite") is True, failures, "step%d_status_output_finite" % number)
        check(status.get("update_error") is False, failures, "step%d_status_update_error" % number)
        check(status.get("health_ok") is True, failures, "step%d_status_health_ok" % number)
        check(status.get("candidate_valid") is True, failures, "step%d_status_candidate_valid" % number)
        check(status.get("post_state_recorded") is True, failures, "step%d_status_post_state_recorded" % number)

        qnn = step.get("qnn")
        if not isinstance(qnn, dict):
            failures.append("step%d_qnn_missing" % number)
            qnn = {}
        for key in ("prepared", "executed", "app_read_validated", "input_finite",
                    "target_finite", "parameters_finite", "batch_loss_finite",
                    "batch_gradient_finite", "updated_state_finite"):
            check(qnn.get(key) is True, failures, "step%d_qnn_%s" % (number, key))
        check(qnn.get("example_count") == 8, failures, "step%d_qnn_example_count" % number)
        for key in ("example_loss_finite", "example_gradient_finite", "example_output_finite"):
            arr = qnn.get(key)
            check(isinstance(arr, list) and len(arr) == 8 and all(v is True for v in arr),
                  failures, "step%d_qnn_%s_8_true" % (number, key))
        check(qnn.get("backend") == BACKEND, failures, "step%d_qnn_backend" % number)

        hvx = step.get("hvx")
        if not isinstance(hvx, dict):
            failures.append("step%d_hvx_missing" % number)
            hvx = {}
        check(hvx.get("rpc_status") == 0, failures, "step%d_hvx_rpc_status" % number)
        check(hvx.get("fallback") is False, failures, "step%d_hvx_fallback" % number)
        check(hvx.get("output_finite") is True, failures, "step%d_hvx_output_finite" % number)
        check(hvx.get("kernel_status") == 0, failures, "step%d_hvx_kernel_status" % number)
        check(hvx.get("worker_count") == 8, failures, "step%d_hvx_worker_count" % number)
        check(hvx.get("worker_count_dim") == 8, failures, "step%d_hvx_worker_count_dim" % number)
        check(hvx.get("ns_steps") == NS_STEPS, failures, "step%d_hvx_ns_steps" % number)
        check(hvx.get("worker_identity_ok") is True, failures, "step%d_hvx_worker_identity_ok" % number)
        check(hvx.get("ok") is True, failures, "step%d_hvx_ok" % number)

        records = step.get("tensors")
        if not isinstance(records, list):
            failures.append("step%d_tensors_missing" % number)
            records = []
        for record in records:
            if not isinstance(record, dict) or not safe_name(record.get("name")):
                failures.append("step%d_tensor_record_unsafe" % number)
                continue
            name = record["name"]
            if name in tensors_by_name:
                failures.append("duplicate_tensor_%s" % name)
            tensors_by_name[name] = record

    expected = list(expected_tensors())
    expected_names = {item["name"] for item in expected}
    check(len(tensors_by_name) == 60, failures, "tensor_count_60")
    check(set(tensors_by_name.keys()) == expected_names, failures, "tensor_names_exact_60")

    digests = {}
    for item in expected:
        record = tensors_by_name.get(item["name"])
        if record is None:
            failures.append("missing_tensor_%s" % item["name"])
            continue
        check(record.get("file") == item["file"], failures, "%s_file" % item["name"])
        check(record.get("role") == item["role"], failures, "%s_role" % item["name"])
        check(record.get("suffix") == item["suffix"], failures, "%s_suffix" % item["name"])
        check(record.get("layer") == 9, failures, "%s_layer" % item["name"])
        check(record.get("shape") == item["shape"], failures, "%s_shape" % item["name"])
        check(record.get("fan_out") == item["fan_out"], failures, "%s_fan_out" % item["name"])
        check(record.get("fan_in") == item["fan_in"], failures, "%s_fan_in" % item["name"])
        check(record.get("elements") == item["elements"], failures, "%s_elements" % item["name"])
        check(record.get("bytes") == item["elements"] * 4, failures, "%s_bytes" % item["name"])
        file_name = record.get("file")
        if not safe_name(file_name):
            failures.append("%s_file_unsafe" % item["name"])
            continue
        path = os.path.join(capture_dir, file_name)
        if not os.path.isfile(path) or os.path.islink(path):
            failures.append("%s_file_missing_or_link" % item["name"])
            continue
        try:
            with open(path, "rb") as handle:
                data = handle.read()
        except OSError:
            failures.append("%s_file_unreadable" % item["name"])
            continue
        if len(data) != item["elements"] * 4:
            failures.append("%s_file_size" % item["name"])
        digest = hashlib.sha256(data).hexdigest()
        digests[item["name"]] = digest
        check(digest == record.get("sha256"), failures, "%s_sha256" % item["name"])
        check(finite_float32s(data), failures, "%s_finite" % item["name"])
        if item["role"] == "gradient":
            check(nonzero_float32s(data), failures, "%s_nonzero_gradient" % item["name"])

    # Step continuity: step2 pre == step1 post for W and momentum.
    for suffix in SUFFIXES:
        for pre_role, post_role in (("pre_w", "post_w"), ("pre_momentum", "post_momentum")):
            a = digests.get("step2.%s.%s" % (pre_role, suffix))
            b = digests.get("step1.%s.%s" % (post_role, suffix))
            check(a is not None and a == b, failures,
                  "continuity_step2_%s_%s" % (pre_role, suffix))

    # Initial W matches CPU initializer (loss-1a step 1 pre_w) and zero initial
    # momentum (all-zero bytes and loss-1a step 1 pre_momentum digest).
    loss1a_tensors = {}
    for step in loss1a.get("steps", []):
        if isinstance(step, dict) and step.get("step") == 1:
            for record in step.get("tensors", []):
                if isinstance(record, dict) and isinstance(record.get("name"), str):
                    loss1a_tensors[record["name"]] = record
    for suffix in SUFFIXES:
        name_w = "step1.pre_w.%s" % suffix
        cpu_w = loss1a_tensors.get(name_w, {}).get("sha256")
        check(cpu_w is not None and digests.get(name_w) == cpu_w, failures,
              "initial_w_matches_cpu_%s" % suffix)
        name_m = "step1.pre_momentum.%s" % suffix
        cpu_m = loss1a_tensors.get(name_m, {}).get("sha256")
        check(cpu_m is not None and digests.get(name_m) == cpu_m, failures,
              "initial_momentum_zero_cpu_%s" % suffix)
        m_path = os.path.join(capture_dir, "step1.pre_momentum.%s.f32" % suffix)
        if os.path.isfile(m_path):
            try:
                with open(m_path, "rb") as handle:
                    m_data = handle.read()
                check(len(m_data) > 0 and all(b == 0 for b in m_data), failures,
                      "initial_momentum_all_zero_%s" % suffix)
            except OSError:
                failures.append("initial_momentum_unreadable_%s" % suffix)
        else:
            failures.append("initial_momentum_missing_%s" % suffix)

    if failures:
        raise ContractFailure(failures)
    return {
        "terminal": "LOSS1C_CAPTURE_SUPPORTED",
        "tensors": len(tensors_by_name),
        "steps": len(steps),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="loss-1c capture-1 offline contract validator")
    parser.add_argument("--capture-dir", required=True)
    parser.add_argument("--loss1a-manifest", required=True)
    parser.add_argument("--report", default="")
    args = parser.parse_args(argv)
    result = {"terminal": "BLOCKED", "failures": []}
    code = 2
    try:
        summary = validate(args.capture_dir, args.loss1a_manifest)
        result.update(summary)
        code = 0
    except Blocked as exc:
        result["blocked"] = str(exc)
        code = 2
    except ContractFailure as exc:
        result["terminal"] = "LOSS1C_CAPTURE_CONTRACT_FAILED"
        result["failures"] = list(exc.args[0]) if exc.args else []
        code = 1
    if args.report:
        with open(args.report, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
            handle.write("\n")
    print("terminal=%s" % result["terminal"])
    for failure in result.get("failures", []):
        print("failure=%s" % failure)
    if result.get("blocked"):
        print("blocked=%s" % result["blocked"])
    return code


if __name__ == "__main__":
    sys.exit(main())
