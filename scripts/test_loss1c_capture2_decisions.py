#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure host-only decision fixture tests for the loss-1c capture-2 runner.

No shell, no ADB, no runner execution (not even preflight), no mocks that
invoke a shell.  Every function below re-implements the same decision rule as
the bash runner and is exercised on synthetic inputs, including unreadable
status/list outputs.  Also checks that the validator CLI arguments used by the
runner match the validator's argparse and that the validator accepts the
actual host-generated loss-1c manifest fixture shape.
"""
import json
import os
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import validate_loss1c_capture as V  # noqa: E402

UUID_RE = re.compile(r"^run-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
TEST_CLASS = "com.yuubinnkyoku.phonelm.Loss1cHeadlessCaptureTest"
TEST_METHOD = "fixedSyntheticQnnHtpBackwardToHvx8WorkerCapture"

fails = 0


def check(name, cond):
    global fails
    print("%s %s" % ("PASS" if cond else "FAIL", name))
    if not cond:
        fails += 1


# --- status JSON classifier (mirrors the runner's inline python) -------------
def classify_status(text):
    try:
        d = json.loads(text)
    except Exception:
        return "INVALID_JSON"
    if not isinstance(d, dict):
        return "INVALID_JSON"
    s = d.get("status")
    if s in ("STARTING", "RUNNING"):
        return "ACTIVE"
    if s in ("PASSED", "FAILED"):
        return "TERMINAL"
    return "UNKNOWN"


def test_status():
    check("status_active_starting", classify_status('{"status":"STARTING"}') == "ACTIVE")
    check("status_active_running", classify_status('{"status":"RUNNING"}') == "ACTIVE")
    check("status_terminal_passed", classify_status('{"status":"PASSED"}') == "TERMINAL")
    check("status_terminal_failed", classify_status('{"status":"FAILED"}') == "TERMINAL")
    check("status_unknown_value", classify_status('{"status":"WEIRD"}') == "UNKNOWN")
    check("status_missing_field", classify_status('{"other":1}') == "UNKNOWN")
    check("status_invalid_json", classify_status('{not json') == "INVALID_JSON")
    check("status_non_object", classify_status('[1,2]') == "INVALID_JSON")
    check("status_empty_output", classify_status('') == "INVALID_JSON")


# --- status shell-output classification --------------------------------------
def classify_status_shell(out, runas_rc):
    """Runner rule: runas rc 0 -> parse; rc 1 + 'No such file or directory' ->
    missing file (inactive); anything else -> error (unknown)."""
    if runas_rc == "1" and ("No such file or directory" in out or "not found" in out):
        return "MISSING_FILE"
    if runas_rc == "0":
        return classify_status(out)
    return "ERROR"


def test_status_shell():
    check("shell_missing_file", classify_status_shell("cat: files/headless/status.json: No such file or directory", "1") == "MISSING_FILE")
    check("shell_valid_active", classify_status_shell('{"status":"RUNNING"}', "0") == "ACTIVE")
    check("shell_valid_terminal", classify_status_shell('{"status":"PASSED"}', "0") == "TERMINAL")
    check("shell_invalid_json", classify_status_shell("garbage", "0") == "INVALID_JSON")
    check("shell_runas_error", classify_status_shell("run-as: package not debuggable", "2") == "ERROR")
    check("shell_runas_rc1_other", classify_status_shell("something else", "1") == "ERROR")
    check("shell_transport_error_empty", classify_status_shell("", "255") == "ERROR")


# --- pidof result classification ---------------------------------------------
def classify_pidof(rc, pids):
    if rc == "0" and pids.strip():
        return "ACTIVE"
    if rc == "1" and not pids.strip():
        return "ABSENT"
    return "UNKNOWN"


def test_pidof():
    check("pidof_active", classify_pidof("0", "12345") == "ACTIVE")
    check("pidof_absent_rc1", classify_pidof("1", "") == "ABSENT")
    check("pidof_rc0_empty_unknown", classify_pidof("0", "") == "UNKNOWN")
    check("pidof_other_rc_unknown", classify_pidof("2", "") == "UNKNOWN")
    check("pidof_rc1_with_pid_unknown", classify_pidof("1", "12345") == "UNKNOWN")


# --- listing / sentinel / diff rules -----------------------------------------
def parse_pre_listing(rc, body):
    """Returns (kind, entries): OK / MISSING_ROOT / ERROR."""
    if rc == "0":
        return "OK", [x for x in body.splitlines() if x]
    if "No such file or directory" in body:
        return "MISSING_ROOT", []
    return "ERROR", []


def parse_post_listing(rc, body):
    if rc != "0":
        return "ERROR", []
    return "OK", [x for x in body.splitlines() if x]


def validate_listing(entries):
    if len(entries) != len(set(entries)):
        return "DUPLICATE"
    for e in entries:
        if not UUID_RE.match(e):
            return "UNSAFE"
    return "OK"


def diff_lists(pre, pre_missing_root, post, symlink):
    if symlink:
        return "SYMLINK"
    for lst in (pre, post):
        if validate_listing(lst) != "OK":
            return validate_listing(lst)
    if not pre_missing_root:
        if not set(pre).issubset(set(post)):
            return "PREVIOUS_NOT_PRESERVED"
    new = sorted(set(post) - set(pre))
    if len(new) != 1:
        return "NEW_COUNT_%d" % len(new)
    return "OK"


def test_listing():
    u1 = "run-11111111-1111-1111-1111-111111111111"
    u2 = "run-22222222-2222-2222-2222-222222222222"
    check("pre_ok", parse_pre_listing("0", u1 + "\n") == ("OK", [u1]))
    check("pre_missing_root", parse_pre_listing("1", "ls: no_backup/loss1c: No such file or directory") == ("MISSING_ROOT", []))
    check("pre_error_unreadable", parse_pre_listing("1", "run-as: unknown package")[0] == "ERROR")
    check("pre_error_transport", parse_pre_listing("255", "")[0] == "ERROR")
    check("post_ok", parse_post_listing("0", u1 + "\n" + u2 + "\n") == ("OK", [u1, u2]))
    check("post_error", parse_post_listing("1", "No such file or directory")[0] == "ERROR")
    check("listing_unsafe_entry", validate_listing(["../escape"]) == "UNSAFE")
    check("listing_duplicate_entry", validate_listing([u1, u1]) == "DUPLICATE")
    check("diff_one_new_ok", diff_lists([u1], False, [u1, u2], False) == "OK")
    check("diff_missing_root_one_new", diff_lists([], True, [u1], False) == "OK")
    check("diff_two_new", diff_lists([u1], False, [u1, u2, "run-33333333-3333-3333-3333-333333333333"], False) == "NEW_COUNT_2")
    check("diff_zero_new", diff_lists([u1], False, [u1], False) == "NEW_COUNT_0")
    check("diff_previous_not_preserved", diff_lists([u1, u2], False, [u2, "run-44444444-4444-4444-4444-444444444444"], False) == "PREVIOUS_NOT_PRESERVED")
    check("diff_symlink_rejected", diff_lists([], True, [u1], True) == "SYMLINK")


# --- identity rules ----------------------------------------------------------
def identity_ok(ser, boot, qemu, abi, sdk, owner_sha):
    import hashlib
    if not ser or not boot or qemu:
        return False
    if hashlib.sha256(ser.encode()).hexdigest() != owner_sha:
        return False
    if hashlib.sha256(boot.encode()).hexdigest() != owner_sha:
        return False
    if abi != "arm64-v8a":
        return False
    if not sdk.isdigit() or int(sdk) < 26:
        return False
    return True


def test_identity():
    owner = "a" * 64
    import hashlib
    ser_sha = hashlib.sha256(b"owner-serial").hexdigest()
    # identity_ok takes the owner sha; craft inputs matching it
    def ok(ser, boot, qemu, abi, sdk):
        if not ser or not boot or qemu:
            return False
        if hashlib.sha256(ser.encode()).hexdigest() != ser_sha:
            return False
        if hashlib.sha256(boot.encode()).hexdigest() != ser_sha:
            return False
        if abi != "arm64-v8a" or not sdk.isdigit() or int(sdk) < 26:
            return False
        return True
    check("identity_ok", ok("owner-serial", "owner-serial", "", "arm64-v8a", "34"))
    check("identity_wrong_serial", not ok("other", "owner-serial", "", "arm64-v8a", "34"))
    check("identity_wrong_boot", not ok("owner-serial", "other", "", "arm64-v8a", "34"))
    check("identity_emulator_rejected", not ok("owner-serial", "owner-serial", "1", "arm64-v8a", "34"))
    check("identity_wrong_abi", not ok("owner-serial", "owner-serial", "", "x86_64", "34"))
    check("identity_sdk_too_low", not ok("owner-serial", "owner-serial", "", "arm64-v8a", "25"))
    check("identity_empty_serial", not ok("", "owner-serial", "", "arm64-v8a", "34"))


# --- instrumentation completion matcher (anchored, CRLF normalized) ----------
def instr_ok(text, rc):
    norm = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = norm.split("\n")
    cls = [l for l in lines if l == "INSTRUMENTATION_STATUS: class=" + TEST_CLASS]
    cls_other = [l for l in lines if "INSTRUMENTATION_STATUS: class=" in l]
    mth = [l for l in lines if l == "INSTRUMENTATION_STATUS: test=" + TEST_METHOD]
    mth_other = [l for l in lines if "INSTRUMENTATION_STATUS: test=" in l]
    start = [l for l in lines if l == "INSTRUMENTATION_STATUS_CODE: 1"]
    passed = [l for l in lines if l == "INSTRUMENTATION_STATUS_CODE: 0"]
    failst = [l for l in lines if l == "INSTRUMENTATION_STATUS_CODE: -2"]
    okline = [l for l in lines if l == "OK (1 test)"]
    failures = [l for l in lines if l.startswith("FAILURES!!!")]
    failed = [l for l in lines if l.startswith("INSTRUMENTATION_FAILED")]
    code = [l for l in lines if l == "INSTRUMENTATION_CODE: -1"]
    return (rc == 0 and len(cls) >= 1 and len(cls) == len(cls_other) and
            len(mth) >= 1 and len(mth) == len(mth_other) and
            len(start) == 1 and len(passed) == 1 and len(failst) == 0 and
            len(okline) == 1 and len(failures) == 0 and len(failed) == 0 and
            len(code) == 1)


def sample_instr(crlf=False):
    lines = [
        "INSTRUMENTATION_STATUS: class=" + TEST_CLASS,
        "INSTRUMENTATION_STATUS: test=" + TEST_METHOD,
        "INSTRUMENTATION_STATUS_CODE: 1",
        "INSTRUMENTATION_STATUS: class=" + TEST_CLASS,
        "INSTRUMENTATION_STATUS: test=" + TEST_METHOD,
        "INSTRUMENTATION_STATUS_CODE: 0",
        "INSTRUMENTATION_RESULT: stream=",
        "Time: 1.2",
        "OK (1 test)",
        "INSTRUMENTATION_CODE: -1",
    ]
    sep = "\r\n" if crlf else "\n"
    return sep.join(lines) + sep


def test_instrumentation():
    check("instr_ok_lf", instr_ok(sample_instr(False), 0))
    check("instr_ok_crlf", instr_ok(sample_instr(True), 0))
    check("instr_rc_nonzero", not instr_ok(sample_instr(False), 1))
    check("instr_two_tests", not instr_ok(sample_instr(False) + sample_instr(False), 0))
    check("instr_wrong_method", not instr_ok(sample_instr(False).replace(TEST_METHOD, "otherTest"), 0))
    check("instr_failed_line", not instr_ok(sample_instr(False).replace("OK (1 test)", "FAILURES!!!"), 0))
    check("instr_missing_ok_line", not instr_ok(sample_instr(False).replace("OK (1 test)\n", ""), 0))
    check("instr_missing_code", not instr_ok(sample_instr(False).replace("INSTRUMENTATION_CODE: -1\n", ""), 0))
    check("instr_unanchored_class", not instr_ok(sample_instr(False).replace(
        "INSTRUMENTATION_STATUS: class=" + TEST_CLASS,
        "xx INSTRUMENTATION_STATUS: class=" + TEST_CLASS, 1), 0))


# --- validator CLI args and host fixture compatibility -----------------------
def test_validator_contract():
    import inspect
    src = inspect.getsource(V.main)
    for arg in ("--capture-dir", "--loss1a-manifest", "--report"):
        check("validator_arg_%s" % arg.strip("-"), arg in src)
    runner = os.path.join(HERE, "run_loss1c_capture2.sh")
    with open(runner, encoding="utf-8") as h:
        text = h.read()
    check("runner_uses_capture_dir", "--capture-dir \"$EXPORT_DIR\"" in text)
    check("runner_uses_loss1a_manifest", "--loss1a-manifest \"$LOSS1A_MANIFEST\"" in text)
    check("runner_uses_report", "--report \"$PRIVATE_DIR/validation.json\"" in text)
    # Host-generated manifest fixture: validator accepts its shape when built
    # into a synthetic capture (flags are host-fake so validator would report
    # contract failure on flags, but schema/provenance/steps keys must match).
    fixture = os.path.join(os.path.dirname(HERE), "build", "private-data", "loss1c", "host-ok-1", "manifest.json")
    if os.path.isfile(fixture):
        with open(fixture, encoding="utf-8") as h:
            m = json.load(h)
        check("fixture_schema", m.get("schema") == V.SCHEMA)
        check("fixture_has_steps", isinstance(m.get("steps"), list) and len(m["steps"]) == 2)
        check("fixture_provenance_keys", all(k in m.get("provenance", {}) for k in V.PROVENANCE))
        check("fixture_lr_keys", "muon" in m.get("provenance", {}).get("effective_lr", {}) and
              "aux_adam" in m.get("provenance", {}).get("effective_lr", {}))
        check("fixture_steps_have_status_qnn_hvx",
              all(all(k in s for k in ("status", "qnn", "hvx", "tensors")) for s in m["steps"]))
        check("fixture_tensor_fields",
              all(all(k in t for k in ("name", "file", "role", "suffix", "layer", "shape",
                                       "fan_out", "fan_in", "elements", "bytes", "sha256"))
                  for t in m["steps"][0]["tensors"]))
        # Expected tensor names in the validator must equal the fixture names.
        expected = {item["name"] for item in V.expected_tensors()}
        actual = {t["name"] for s in m["steps"] for t in s["tensors"]}
        check("fixture_tensor_names_match_validator", expected == actual)
    else:
        print("SKIP fixture_manifest (host fixture absent)")


def main():
    test_status()
    test_status_shell()
    test_pidof()
    test_listing()
    test_identity()
    test_instrumentation()
    test_validator_contract()
    print("decision_fixtures=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
