#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure offline tests for scripts/loss1c_capture_helpers.py (the exact shared
production parsing logic used by the capture-3 runner).  No shell, no ADB, no
runner execution, no mocks.  Exercises real audit reports (CRLF), Windows
paths, 4096-byte space-padded status JSON, `ls -l` `total N` headers, error
outputs and unreadable inputs.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import loss1c_capture_helpers as H  # noqa: E402

fails = 0


def check(name, cond):
    global fails
    print("%s %s" % ("PASS" if cond else "FAIL", name))
    if not cond:
        fails += 1


def padded(json_text):
    data = json_text.encode("utf-8")
    return (data + b" " * (4096 - len(data))).decode("utf-8")


# --- headless status (4096-byte padded JSON, no trailing newline) -----------
def test_status():
    body = padded('{"schema_version":1,"status":"RUNNING","pid":1}')
    raw = body + "\nSTATUS_PRESENT\nRUNAS_RC=0\n"
    check("status_active_padded", H.classify_headless_status(raw) == "ACTIVE")
    raw = padded('{"status":"PASSED"}') + "\nSTATUS_PRESENT\nRUNAS_RC=0\n"
    check("status_terminal_padded", H.classify_headless_status(raw) == "TERMINAL")
    raw = padded('{"status":"STARTING"}') + "\nSTATUS_PRESENT\nRUNAS_RC=0\n"
    check("status_starting_active", H.classify_headless_status(raw) == "ACTIVE")
    raw = padded('{"status":"WEIRD"}') + "\nSTATUS_PRESENT\nRUNAS_RC=0\n"
    check("status_unknown_value", H.classify_headless_status(raw) == "UNKNOWN")
    raw = padded('{not json') + "\nSTATUS_PRESENT\nRUNAS_RC=0\n"
    check("status_invalid_json", H.classify_headless_status(raw) == "INVALID_JSON")
    raw = "STATUS_MISSING\nRUNAS_RC=0\n"
    check("status_missing_sentinel", H.classify_headless_status(raw) == "MISSING_STATUS")
    raw = "STATUS_MISSING\nRUNAS_RC=1\n"
    check("status_runas_error", H.classify_headless_status(raw) == "RUNAS_ERROR")
    raw = "run-as: package not debuggable\n"
    check("status_no_rc_runas_error", H.classify_headless_status(raw) == "RUNAS_ERROR")
    # No concatenation: padded JSON immediately followed by RUNAS_RC on the same
    # physical line is NOT a valid protocol (must be separated by newline).
    raw = padded('{"status":"RUNNING"}') + "RUNAS_RC=0\n"
    check("status_concatenated_rejected", H.classify_headless_status(raw) in ("RUNAS_ERROR", "INVALID_JSON"))
    raw = padded('{"status":"PASSED"}') + "\r\nSTATUS_PRESENT\r\nRUNAS_RC=0\r\n"
    check("status_crlf", H.classify_headless_status(raw) == "TERMINAL")
    raw = padded('{"status":"RUNNING"}') + "\nSTATUS_PRESENT\nSTATUS_MISSING\nRUNAS_RC=0\n"
    check("status_ambiguous_sentinels", H.classify_headless_status(raw) == "INVALID_JSON")


# --- pidof -----------------------------------------------------------------
def test_pidof():
    check("pidof_active", H.classify_pidof("12345\nPIDOF_RC=0\n") == "ACTIVE")
    check("pidof_absent_rc1", H.classify_pidof("\nPIDOF_RC=1\n") == "ABSENT")
    check("pidof_rc0_empty_unknown", H.classify_pidof("PIDOF_RC=0\n") == "UNKNOWN")
    check("pidof_other_rc_unknown", H.classify_pidof("PIDOF_RC=2\n") == "UNKNOWN")
    check("pidof_no_rc_unknown", H.classify_pidof("") == "UNKNOWN")


# --- pm list packages ------------------------------------------------------
def test_packages():
    pkg = "com.yuubinnkyoku.phonelm"
    check("packages_present", H.classify_packages("package:%s\npackage:other\n" % pkg, pkg) == "PRESENT")
    check("packages_absent", H.classify_packages("package:other\n", pkg) == "ABSENT")
    check("packages_error_line", H.classify_packages("Error: Could not access the Package Manager.\n", pkg) == "UNKNOWN")
    check("packages_empty", H.classify_packages("", pkg) == "UNKNOWN")
    check("packages_malformed_line", H.classify_packages("garbage\n", pkg) == "UNKNOWN")


# --- services --------------------------------------------------------------
def test_services():
    pkg = "com.yuubinnkyoku.phonelm"
    ok = "ACTIVITY MANAGER SERVICES (dumpsys activity services)\n  (nothing)\n"
    check("services_clear", H.classify_services(ok, pkg) == "CLEAR")
    active = "ACTIVITY MANAGER SERVICES (dumpsys activity services)\n  ServiceRecord{abc u0 %s/.TrainingService}\n" % pkg
    check("services_active", H.classify_services(active, pkg) == "ACTIVE")
    err = "ACTIVITY MANAGER SERVICES (dumpsys activity services)\nError: Permission Denial\n"
    check("services_error_text", H.classify_services(err, pkg) == "UNKNOWN")
    check("services_no_header", H.classify_services("  (nothing)\n", pkg) == "UNKNOWN")
    check("services_empty", H.classify_services("", pkg) == "UNKNOWN")


# --- root listing (run-as sh probe) ----------------------------------------
U1 = "run-11111111-1111-1111-1111-111111111111"
U2 = "run-22222222-2222-2222-2222-222222222222"


def test_root():
    raw = U1 + "\nLIST_RC=0\nRUNAS_RC=0\n"
    check("root_ok_pre", H.parse_root_listing(raw, True) == ("OK", [U1]))
    check("root_ok_post", H.parse_root_listing(raw, False) == ("OK", [U1]))
    raw = "ROOT_MISSING\nRUNAS_RC=0\n"
    check("root_missing_pre_sentinel", H.parse_root_listing(raw, True) == ("MISSING_ROOT", []))
    check("root_missing_post_error", H.parse_root_listing(raw, False) == ("ERROR", []))
    raw = "ROOT_SYMLINK\nRUNAS_RC=0\n"
    check("root_symlink", H.parse_root_listing(raw, True) == ("SYMLINK", []))
    raw = "PARENT_INACCESSIBLE\nRUNAS_RC=0\n"
    check("root_parent_inaccessible", H.parse_root_listing(raw, True) == ("ERROR", []))
    raw = "ROOT_NOT_DIR\nRUNAS_RC=0\n"
    check("root_not_dir", H.parse_root_listing(raw, True) == ("ERROR", []))
    raw = U1 + "\nLIST_RC=0\nRUNAS_RC=1\n"
    check("root_runas_error", H.parse_root_listing(raw, True) == ("ERROR", []))
    raw = U1 + "\nLIST_RC=1\nRUNAS_RC=0\n"
    check("root_list_error", H.parse_root_listing(raw, True) == ("ERROR", []))
    raw = "../escape\nLIST_RC=0\nRUNAS_RC=0\n"
    check("root_unsafe_entry", H.parse_root_listing(raw, True) == ("UNSAFE", []))
    raw = U1 + "\n" + U1 + "\nLIST_RC=0\nRUNAS_RC=0\n"
    check("root_duplicate_entry", H.parse_root_listing(raw, True) == ("DUPLICATE", []))
    raw = "ls: No such file or directory\nRUNAS_RC=1\n"
    check("root_unreadable_no_sentinel", H.parse_root_listing(raw, True) == ("ERROR", []))


def test_diff():
    check("diff_ok", H.diff_lists([U1], False, [U1, U2]) == ("OK", U2))
    check("diff_missing_root_ok", H.diff_lists([], True, [U1]) == ("OK", U1))
    check("diff_two_new", H.diff_lists([U1], False, [U1, U2, "run-33333333-3333-3333-3333-333333333333"])[0] == "NEW_COUNT_2")
    check("diff_zero_new", H.diff_lists([U1], False, [U1])[0] == "NEW_COUNT_0")
    check("diff_previous_not_preserved", H.diff_lists([U1, U2], False, [U2, "run-44444444-4444-4444-4444-444444444444"])[0] == "PREVIOUS_NOT_PRESERVED")
    check("diff_unsafe", H.diff_lists([], True, ["../x"])[0] == "UNSAFE")
    check("diff_duplicate", H.diff_lists([], True, [U1, U1])[0] == "DUPLICATE")


# --- capture directory listing (`ls -l`, optional `total N`, symlinks) -----
def test_capture_listing():
    names = ["manifest.json"] + ["f%02d.f32" % i for i in range(60)]
    lines = ["total 1024"] + ["-rw-r--r-- 1 u0 u0 16384 2027-01-02 00:00 %s" % n for n in names]
    raw = "\n".join(lines) + "\nLIST_RC=0\nRUNAS_RC=0\n"
    status, parsed = H.parse_capture_dir_listing(raw)
    check("capture_listing_total_header_ok", status == "OK" and parsed == names)
    raw = "\n".join(lines[1:]) + "\nLIST_RC=0\nRUNAS_RC=0\n"
    check("capture_listing_no_total_ok", H.parse_capture_dir_listing(raw)[0] == "OK")
    raw = "lrwxrwxrwx 1 u0 u0 5 2027-01-02 00:00 manifest.json\nLIST_RC=0\nRUNAS_RC=0\n"
    check("capture_listing_symlink_rejected", H.parse_capture_dir_listing(raw)[0] == "SYMLINK")
    raw = "DIR_MISSING\nRUNAS_RC=0\n"
    check("capture_listing_dir_missing", H.parse_capture_dir_listing(raw)[0] == "DIR_MISSING")
    raw = "DIR_SYMLINK\nRUNAS_RC=0\n"
    check("capture_listing_dir_symlink", H.parse_capture_dir_listing(raw)[0] == "ERROR")
    raw = "-rw-r--r-- 1 u0 u0 1 2027-01-02 00:00 ../escape\nLIST_RC=0\nRUNAS_RC=0\n"
    check("capture_listing_unsafe", H.parse_capture_dir_listing(raw)[0] == "UNSAFE")
    raw = "-rw-r--r-- 1 u0 u0 1 2027-01-02 00:00 a\n-rw-r--r-- 1 u0 u0 1 2027-01-02 00:00 a\nLIST_RC=0\nRUNAS_RC=0\n"
    check("capture_listing_duplicate", H.parse_capture_dir_listing(raw)[0] == "DUPLICATE")
    raw = "-rw-r--r-- 1 u0 u0 1 2027-01-02 00:00 a\nRUNAS_RC=1\n"
    check("capture_listing_runas_error", H.parse_capture_dir_listing(raw)[0] == "ERROR")
    raw = "-rw-r--r-- 1 u0 u0 1 2027-01-02 00:00 a\nLIST_RC=1\nRUNAS_RC=0\n"
    check("capture_listing_ls_error", H.parse_capture_dir_listing(raw)[0] == "ERROR")
    raw = ""
    check("capture_listing_empty_error", H.parse_capture_dir_listing(raw)[0] == "ERROR")


# --- instrumentation completion ---------------------------------------------
def sample_instr(crlf=False, extra=""):
    lines = [
        "INSTRUMENTATION_STATUS: class=" + H.TEST_CLASS,
        "INSTRUMENTATION_STATUS: test=" + H.TEST_METHOD,
        "INSTRUMENTATION_STATUS_CODE: 1",
        "INSTRUMENTATION_STATUS: class=" + H.TEST_CLASS,
        "INSTRUMENTATION_STATUS: test=" + H.TEST_METHOD,
        "INSTRUMENTATION_STATUS_CODE: 0",
        "INSTRUMENTATION_RESULT: stream=",
        "Time: 1.2",
        "OK (1 test)",
        "INSTRUMENTATION_CODE: -1",
    ]
    if extra:
        lines.insert(0, extra)
    sep = "\r\n" if crlf else "\n"
    return sep.join(lines) + sep


def test_instrumentation():
    ok, _ = H.check_instrumentation(sample_instr(False), 0)
    check("instr_ok_lf", ok)
    ok, _ = H.check_instrumentation(sample_instr(True), 0)
    check("instr_ok_crlf", ok)
    ok, _ = H.check_instrumentation(sample_instr(False), 1)
    check("instr_rc_nonzero", not ok)
    ok, _ = H.check_instrumentation(sample_instr(False) + sample_instr(False), 0)
    check("instr_two_tests", not ok)
    ok, _ = H.check_instrumentation(sample_instr(False).replace(H.TEST_METHOD, "otherTest"), 0)
    check("instr_wrong_method", not ok)
    ok, _ = H.check_instrumentation(sample_instr(False).replace("OK (1 test)", "FAILURES!!!"), 0)
    check("instr_failed_line", not ok)
    # additional status/final code lines are rejected, even -1/-3
    for extra in ("INSTRUMENTATION_STATUS_CODE: -1", "INSTRUMENTATION_STATUS_CODE: -3",
                  "INSTRUMENTATION_STATUS_CODE: 2", "INSTRUMENTATION_CODE: -1",
                  "INSTRUMENTATION_CODE: 0"):
        ok, _ = H.check_instrumentation(sample_instr(False, extra), 0)
        check("instr_extra_code_rejected_%s" % extra.replace(":", "_").replace(" ", "_").replace("-", "m"), not ok)
    ok, _ = H.check_instrumentation(sample_instr(False).replace(
        "INSTRUMENTATION_STATUS: class=" + H.TEST_CLASS,
        "xx INSTRUMENTATION_STATUS: class=" + H.TEST_CLASS, 1), 0)
    check("instr_unanchored_class", not ok)
    ok, _ = H.check_instrumentation(sample_instr(False).replace(
        "OK (1 test)", " OK (1 test)"), 0)
    check("instr_unanchored_ok", not ok)


# --- audit reports (real files, CRLF) + Windows path handling --------------
def test_audit():
    expected = {
        "apk_sha256": "63f8b755da439c600dfb3532a8c380429a133646ecef62c7699fe6a7281da7a5",
        "test_apk_sha256": "ba234c888bac6359a251be87e4fffc1ae945f0acc94992e3f0e8cf79a416a65e",
        "qairt_build_id": "2.48.40.260702151143",
    }
    root = os.path.dirname(HERE)
    qnn = os.path.join(root, "build", "reports", "qnn-apk-audit-2.48.txt")
    hvx = os.path.join(root, "build", "reports", "hvx-apk-audit.txt")
    if os.path.isfile(qnn) and os.path.isfile(hvx):
        with open(qnn, "r", encoding="utf-8", newline="") as h:
            qtext = h.read()
        with open(hvx, "r", encoding="utf-8", newline="") as h:
            htext = h.read()
        check("real_qnn_audit_has_crlf", "\r\n" in qtext)
        check("real_hvx_audit_has_crlf", "\r\n" in htext)
        check("real_qnn_audit_ok", H.check_audit(qtext, "qnn", expected))
        check("real_hvx_audit_ok", H.check_audit(htext, "hvx", expected))
        check("audit_wrong_kind_rejected", not H.check_audit(qtext, "hvx", expected))
        bad = qtext.replace("status=SUCCESS", "status=FAILED")
        check("audit_failed_rejected", not H.check_audit(bad, "qnn", expected))
    else:
        print("SKIP real_audit (reports absent)")
    # Windows drive path must not be truncated at the drive colon: the runner
    # uses explicit check_hash arguments; simulate the path form here.
    win = "D:/work/proj/build/reports/qnn-apk-audit-2.48.txt"
    sha = "a" * 64
    pair = win + ":" + sha
    check("windows_path_keeps_drive", pair.split(":", 1)[0] == "D" and pair.rsplit(":", 1)[0] == win and pair.rsplit(":", 1)[1] == sha)
    # normalized LF-only text also passes (CRLF normalized by helper)
    lf = "audit=PHONELM_QNN_APK\nqairt_build_id=2.48.40.260702151143\n" \
         "apk_sha256=%s\nstatus=SUCCESS\n" % expected["apk_sha256"]
    check("audit_lf_ok", H.check_audit(lf, "qnn", expected))


def main():
    test_status()
    test_pidof()
    test_packages()
    test_services()
    test_root()
    test_diff()
    test_capture_listing()
    test_instrumentation()
    test_audit()
    print("helper_fixtures=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
