#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure offline tests for scripts/loss1c_capture_helpers_v2.py (the exact
shared production parsing logic used by the capture-4 runner).

No shell, no ADB, no runner execution, no shell mocks.  Includes the
independent Phase B negative controls, exact CLI byte output via
sys.executable subprocess (LF only, no CR), 4096-byte space-padded status JSON,
`ls -l` `total N` headers, error outputs, real CRLF audit reports, and
unreadable inputs.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import loss1c_capture_helpers_v2 as H  # noqa: E402

HELPER = os.path.join(HERE, "loss1c_capture_helpers_v2.py")
fails = 0


def check(name, cond):
    global fails
    print("%s %s" % ("PASS" if cond else "FAIL", name))
    if not cond:
        fails += 1


def padded(json_text):
    data = json_text.encode("utf-8")
    return (data + b" " * (4096 - len(data))).decode("utf-8")


def present_frame(json_text, cat_rc="0"):
    return padded(json_text) + "\nSTATUS_PRESENT\nCAT_RC=%s\nRUNAS_RC=0\n" % cat_rc


# --- independent Phase B negative controls ---------------------------------
def test_reviewer_negatives():
    check("neg_status_permission_denied_not_missing",
          H.classify_headless_status("Permission denied\nSTATUS_MISSING\nRUNAS_RC=0") != "MISSING_STATUS")
    check("neg_status_permission_denied_is_error",
          H.classify_headless_status("Permission denied\nSTATUS_MISSING\nRUNAS_RC=0") == "ERROR")
    check("neg_root_list_rc_with_missing_not_missing",
          H.parse_root_listing("ROOT_MISSING\nLIST_RC=1\nRUNAS_RC=0", True) != ("MISSING_ROOT", []))
    check("neg_root_list_rc_with_missing_is_error",
          H.parse_root_listing("ROOT_MISSING\nLIST_RC=1\nRUNAS_RC=0", True) == ("ERROR", []))
    check("neg_root_missing_extra_line",
          H.parse_root_listing("ROOT_MISSING\nRUNAS_RC=0\nextra\n", True)[0] == "ERROR")
    check("neg_status_missing_extra_line",
          H.classify_headless_status("STATUS_MISSING\nRUNAS_RC=0\nextra\n") == "ERROR")
    check("neg_status_missing_rc_nonzero",
          H.classify_headless_status("STATUS_MISSING\nRUNAS_RC=1\n") == "RUNAS_ERROR")
    check("neg_status_missing_no_rc",
          H.classify_headless_status("STATUS_MISSING\n") == "RUNAS_ERROR")


# --- status frames ---------------------------------------------------------
def test_status():
    check("status_active_padded", H.classify_headless_status(present_frame('{"status":"RUNNING"}')) == "ACTIVE")
    check("status_starting_padded", H.classify_headless_status(present_frame('{"status":"STARTING"}')) == "ACTIVE")
    check("status_terminal_padded", H.classify_headless_status(present_frame('{"status":"PASSED"}')) == "TERMINAL")
    check("status_unknown_value", H.classify_headless_status(present_frame('{"status":"WEIRD"}')) == "UNKNOWN")
    check("status_invalid_json", H.classify_headless_status(present_frame('{not json')) == "INVALID_JSON")
    check("status_missing_exact", H.classify_headless_status("STATUS_MISSING\nRUNAS_RC=0\n") == "MISSING_STATUS")
    check("status_parent_missing_exact", H.classify_headless_status("PARENT_MISSING\nRUNAS_RC=0\n") == "PARENT_MISSING")
    check("status_symlink", H.classify_headless_status("STATUS_SYMLINK\nRUNAS_RC=0\n") == "ERROR")
    check("status_not_regular", H.classify_headless_status("STATUS_NOT_REGULAR\nRUNAS_RC=0\n") == "ERROR")
    check("status_cwd_inaccessible", H.classify_headless_status("CWD_INACCESSIBLE\nRUNAS_RC=0\n") == "ERROR")
    check("status_parent_inaccessible", H.classify_headless_status("PARENT_INACCESSIBLE\nRUNAS_RC=0\n") == "ERROR")
    check("status_cat_rc_nonzero", H.classify_headless_status(present_frame('{"status":"RUNNING"}', "1")) == "RUNAS_ERROR")
    check("status_present_extra_body", H.classify_headless_status(
        "stderr\n" + present_frame('{"status":"RUNNING"}')) == "INVALID_JSON")
    check("status_concatenated_rejected", H.classify_headless_status(
        padded('{"status":"RUNNING"}') + "RUNAS_RC=0\n") != "ACTIVE")
    check("status_crlf", H.classify_headless_status(
        present_frame('{"status":"PASSED"}').replace("\n", "\r\n")) == "TERMINAL")
    check("status_extra_stderr_before_present", H.classify_headless_status(
        "Permission denied\n" + present_frame('{"status":"PASSED"}')) == "INVALID_JSON")


# --- pidof / packages / services -------------------------------------------
def test_pidof_packages_services():
    check("pidof_active", H.classify_pidof("12345\nPIDOF_RC=0\n") == "ACTIVE")
    check("pidof_absent_rc1", H.classify_pidof("\nPIDOF_RC=1\n") == "ABSENT")
    check("pidof_rc0_empty_unknown", H.classify_pidof("PIDOF_RC=0\n") == "UNKNOWN")
    check("pidof_other_rc_unknown", H.classify_pidof("PIDOF_RC=2\n") == "UNKNOWN")
    pkg = "com.yuubinnkyoku.phonelm"
    check("packages_present", H.classify_packages("package:%s\npackage:other\n" % pkg, pkg) == "PRESENT")
    check("packages_absent", H.classify_packages("package:other\n", pkg) == "ABSENT")
    check("packages_error_line", H.classify_packages("Error: Could not access the Package Manager.\n", pkg) == "UNKNOWN")
    check("packages_empty", H.classify_packages("", pkg) == "UNKNOWN")
    ok = "ACTIVITY MANAGER SERVICES (dumpsys activity services)\n  (nothing)\n"
    check("services_clear", H.classify_services(ok, pkg) == "CLEAR")
    active = "ACTIVITY MANAGER SERVICES (dumpsys activity services)\n  ServiceRecord{abc u0 %s/.TrainingService}\n" % pkg
    check("services_active", H.classify_services(active, pkg) == "ACTIVE")
    check("services_error_text", H.classify_services(ok + "Error: Permission Denial\n", pkg) == "UNKNOWN")
    check("services_no_header", H.classify_services("  (nothing)\n", pkg) == "UNKNOWN")
    check("services_empty", H.classify_services("", pkg) == "UNKNOWN")


# --- root listing frames ---------------------------------------------------
U1 = "run-11111111-1111-1111-1111-111111111111"
U2 = "run-22222222-2222-2222-2222-222222222222"


def test_root():
    raw = U1 + "\nLIST_RC=0\nRUNAS_RC=0\n"
    check("root_ok_pre", H.parse_root_listing(raw, True) == ("OK", [U1]))
    check("root_ok_post", H.parse_root_listing(raw, False) == ("OK", [U1]))
    check("root_missing_pre_exact", H.parse_root_listing("ROOT_MISSING\nRUNAS_RC=0\n", True) == ("MISSING_ROOT", []))
    check("root_missing_post_error", H.parse_root_listing("ROOT_MISSING\nRUNAS_RC=0\n", False) == ("ERROR", []))
    check("parent_missing_pre_allowed", H.parse_root_listing("PARENT_MISSING\nRUNAS_RC=0\n", True) == ("MISSING_ROOT", []))
    check("parent_missing_post_error", H.parse_root_listing("PARENT_MISSING\nRUNAS_RC=0\n", False) == ("ERROR", []))
    check("root_symlink", H.parse_root_listing("ROOT_SYMLINK\nRUNAS_RC=0\n", True) == ("SYMLINK", []))
    check("root_not_dir", H.parse_root_listing("ROOT_NOT_DIR\nRUNAS_RC=0\n", True) == ("ERROR", []))
    check("root_parent_inaccessible", H.parse_root_listing("PARENT_INACCESSIBLE\nRUNAS_RC=0\n", True) == ("ERROR", []))
    check("root_cwd_inaccessible", H.parse_root_listing("CWD_INACCESSIBLE\nRUNAS_RC=0\n", True) == ("ERROR", []))
    check("root_missing_with_list_rc_error", H.parse_root_listing("ROOT_MISSING\nLIST_RC=0\nRUNAS_RC=0\n", True) == ("ERROR", []))
    check("root_list_rc1_error", H.parse_root_listing(U1 + "\nLIST_RC=1\nRUNAS_RC=0\n", True) == ("ERROR", []))
    check("root_runas_error", H.parse_root_listing(U1 + "\nLIST_RC=0\nRUNAS_RC=1\n", True) == ("ERROR", []))
    check("root_unsafe", H.parse_root_listing("../escape\nLIST_RC=0\nRUNAS_RC=0\n", True) == ("UNSAFE", []))
    check("root_duplicate", H.parse_root_listing(U1 + "\n" + U1 + "\nLIST_RC=0\nRUNAS_RC=0\n", True) == ("DUPLICATE", []))
    check("root_empty_entry", H.parse_root_listing(U1 + "\n\nLIST_RC=0\nRUNAS_RC=0\n", True) == ("ERROR", []))
    check("root_stderr_line", H.parse_root_listing("ls: Permission denied\n" + U1 + "\nLIST_RC=0\nRUNAS_RC=0\n", True) == ("UNSAFE", []))


def test_diff():
    check("diff_ok", H.diff_lists([U1], False, [U1, U2]) == ("OK", U2))
    check("diff_missing_root_ok", H.diff_lists([], True, [U1]) == ("OK", U1))
    check("diff_two_new", H.diff_lists([U1], False, [U1, U2, "run-33333333-3333-3333-3333-333333333333"])[0] == "NEW_COUNT_2")
    check("diff_previous_not_preserved", H.diff_lists([U1, U2], False, [U2, "run-44444444-4444-4444-4444-444444444444"])[0] == "PREVIOUS_NOT_PRESERVED")
    check("diff_unsafe", H.diff_lists([], True, ["../x"])[0] == "UNSAFE")
    check("diff_duplicate", H.diff_lists([], True, [U1, U1])[0] == "DUPLICATE")


# --- capture dir listing ---------------------------------------------------
def test_capture_listing():
    names = ["manifest.json"] + ["f%02d.f32" % i for i in range(60)]
    lines = ["total 1024"] + ["-rw-r--r-- 1 u0 u0 16384 2027-01-02 00:00 %s" % n for n in names]
    raw = "\n".join(lines) + "\nLIST_RC=0\nRUNAS_RC=0\n"
    status, parsed = H.parse_capture_dir_listing(raw)
    check("capture_total_header_ok", status == "OK" and parsed == names)
    raw = "\n".join(lines[1:]) + "\nLIST_RC=0\nRUNAS_RC=0\n"
    check("capture_no_total_ok", H.parse_capture_dir_listing(raw)[0] == "OK")
    check("capture_symlink", H.parse_capture_dir_listing(
        "lrwxrwxrwx 1 u0 u0 5 2027-01-02 00:00 manifest.json\nLIST_RC=0\nRUNAS_RC=0\n")[0] == "SYMLINK")
    check("capture_dir_missing_exact", H.parse_capture_dir_listing("DIR_MISSING\nRUNAS_RC=0\n") == ("DIR_MISSING", []))
    check("capture_dir_missing_with_list_rc", H.parse_capture_dir_listing(
        "DIR_MISSING\nLIST_RC=0\nRUNAS_RC=0\n")[0] == "ERROR")
    check("capture_dir_symlink", H.parse_capture_dir_listing("DIR_SYMLINK\nRUNAS_RC=0\n")[0] == "SYMLINK")
    check("capture_dir_not_dir", H.parse_capture_dir_listing("DIR_NOT_DIR\nRUNAS_RC=0\n")[0] == "ERROR")
    check("capture_parent_inaccessible", H.parse_capture_dir_listing("PARENT_INACCESSIBLE\nRUNAS_RC=0\n")[0] == "ERROR")
    check("capture_unsafe", H.parse_capture_dir_listing(
        "-rw-r--r-- 1 u0 u0 1 2027-01-02 00:00 ../escape\nLIST_RC=0\nRUNAS_RC=0\n")[0] == "UNSAFE")
    check("capture_duplicate", H.parse_capture_dir_listing(
        "-rw-r--r-- 1 u0 u0 1 2027-01-02 00:00 a\n-rw-r--r-- 1 u0 u0 1 2027-01-02 00:00 a\nLIST_RC=0\nRUNAS_RC=0\n")[0] == "DUPLICATE")
    check("capture_runas_error", H.parse_capture_dir_listing(
        "-rw-r--r-- 1 u0 u0 1 2027-01-02 00:00 a\nRUNAS_RC=1\n")[0] == "ERROR")
    check("capture_ls_error", H.parse_capture_dir_listing(
        "-rw-r--r-- 1 u0 u0 1 2027-01-02 00:00 a\nLIST_RC=1\nRUNAS_RC=0\n")[0] == "ERROR")


# --- instrumentation -------------------------------------------------------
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
    check("instr_ok_lf", H.check_instrumentation(sample_instr(False), 0)[0])
    check("instr_ok_crlf", H.check_instrumentation(sample_instr(True), 0)[0])
    check("instr_rc_nonzero", not H.check_instrumentation(sample_instr(False), 1)[0])
    check("instr_two_tests", not H.check_instrumentation(sample_instr(False) + sample_instr(False), 0)[0])
    check("instr_wrong_method", not H.check_instrumentation(sample_instr(False).replace(H.TEST_METHOD, "otherTest"), 0)[0])
    for extra in ("INSTRUMENTATION_STATUS_CODE: -1", "INSTRUMENTATION_STATUS_CODE: -3",
                  "INSTRUMENTATION_STATUS_CODE: 2", "INSTRUMENTATION_CODE: -1", "INSTRUMENTATION_CODE: 0"):
        check("instr_extra_code_rejected_%s" % extra.replace(":", "_").replace(" ", "_").replace("-", "m"),
              not H.check_instrumentation(sample_instr(False, extra), 0)[0])
    check("instr_unanchored_class", not H.check_instrumentation(sample_instr(False).replace(
        "INSTRUMENTATION_STATUS: class=" + H.TEST_CLASS,
        "xx INSTRUMENTATION_STATUS: class=" + H.TEST_CLASS, 1), 0)[0])


# --- audit (real CRLF reports) --------------------------------------------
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
        check("real_qnn_audit_crlf", "\r\n" in qtext)
        check("real_hvx_audit_crlf", "\r\n" in htext)
        check("real_qnn_audit_ok", H.check_audit(qtext, "qnn", expected))
        check("real_hvx_audit_ok", H.check_audit(htext, "hvx", expected))
        check("audit_wrong_kind_rejected", not H.check_audit(qtext, "hvx", expected))
    else:
        print("SKIP real_audit (reports absent)")


# --- exact CLI byte output via sys.executable (pure Python subprocess) -----
def cli(args, tmpdir):
    proc = subprocess.run([sys.executable, HELPER] + args, capture_output=True)
    return proc.returncode, proc.stdout, proc.stderr


def write(tmpdir, name, data):
    path = os.path.join(tmpdir, name)
    mode = "wb" if isinstance(data, bytes) else "w"
    with open(path, mode) as h:
        h.write(data)
    return path


def test_cli(tmpdir):
    p = write(tmpdir, "status_present.txt", present_frame('{"status":"RUNNING"}'))
    rc, out, err = cli(["status", p], tmpdir)
    check("cli_status_present_bytes", rc == 0 and out == b"ACTIVE\n" and b"\r" not in out)
    p = write(tmpdir, "status_missing.txt", "STATUS_MISSING\nRUNAS_RC=0\n")
    rc, out, err = cli(["status", p], tmpdir)
    check("cli_status_missing_bytes", rc == 0 and out == b"MISSING_STATUS\n" and b"\r" not in out)
    p = write(tmpdir, "status_neg.txt", "Permission denied\nSTATUS_MISSING\nRUNAS_RC=0\n")
    rc, out, err = cli(["status", p], tmpdir)
    check("cli_status_neg_bytes", rc == 0 and out == b"ERROR\n" and b"\r" not in out)
    p = write(tmpdir, "root_missing.txt", "ROOT_MISSING\nRUNAS_RC=0\n")
    rc, out, err = cli(["root", p, "pre"], tmpdir)
    check("cli_root_missing_pre_bytes", rc == 0 and out == b"MISSING_ROOT\n")
    rc, out, err = cli(["root", p, "post"], tmpdir)
    check("cli_root_missing_post_bytes", rc == 0 and out == b"ERROR\n")
    p = write(tmpdir, "root_neg.txt", "ROOT_MISSING\nLIST_RC=1\nRUNAS_RC=0\n")
    rc, out, err = cli(["root", p, "pre"], tmpdir)
    check("cli_root_neg_bytes", rc == 0 and out == b"ERROR\n")
    p1 = write(tmpdir, "pre_ok.txt", U1 + "\nLIST_RC=0\nRUNAS_RC=0\n")
    p2 = write(tmpdir, "post_ok.txt", U1 + "\n" + U2 + "\nLIST_RC=0\nRUNAS_RC=0\n")
    rc, out, err = cli(["diff", p1, p2], tmpdir)
    check("cli_diff_bytes", rc == 0 and out == ("OK\nUUID=%s\n" % U2).encode() and b"\r" not in out)
    p = write(tmpdir, "cap.txt", "-rw-r--r-- 1 u0 u0 1 2027-01-02 00:00 a.f32\nLIST_RC=0\nRUNAS_RC=0\n")
    rc, out, err = cli(["capture", p], tmpdir)
    check("cli_capture_bytes", rc == 0 and out == b"OK\nFILE=a.f32\n")
    p = write(tmpdir, "instr.txt", sample_instr(True))
    rc, out, err = cli(["instrumentation", p, "0"], tmpdir)
    check("cli_instr_ok_bytes", rc == 0 and out.startswith(b"OK\n") and b"\r" not in out)
    p = write(tmpdir, "pidof.txt", "123\nPIDOF_RC=0\n")
    rc, out, err = cli(["pidof", p], tmpdir)
    check("cli_pidof_bytes", rc == 0 and out == b"ACTIVE\n")
    p = write(tmpdir, "svc.txt", "ACTIVITY MANAGER SERVICES\n  (nothing)\n")
    rc, out, err = cli(["services", p, "com.yuubinnkyoku.phonelm"], tmpdir)
    check("cli_services_bytes", rc == 0 and out == b"CLEAR\n")


def main():
    import tempfile
    test_reviewer_negatives()
    test_status()
    test_pidof_packages_services()
    test_root()
    test_diff()
    test_capture_listing()
    test_instrumentation()
    test_audit()
    with tempfile.TemporaryDirectory() as tmp:
        test_cli(tmp)
    print("helper_v2_fixtures=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
