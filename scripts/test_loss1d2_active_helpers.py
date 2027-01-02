#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline tests for the shared pure active-run classifiers
(scripts/loss1d2_active_helpers.py) used by the loss1d-2 runner.

Covers the rev3 BLOCKED fail-open cases and more: duplicate/conflicting
PIDOF_RC frames, pids with rc 1, 'ACTIVITY MANAGER SERVICES\\nPermission
Denial: dump failed', bare 'Services:' substring, truncation/timeout,
ServiceRecord/packageName records, empty/garbage.  No device, no ADB, no
runner invocation."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import loss1d2_active_helpers as H  # noqa: E402

fails = 0


def ck(name, got, want):
    global fails
    ok = got == want
    print("%s %s (got %s want %s)" % ("PASS" if ok else "FAIL", name, got, want))
    if not ok:
        fails += 1


def main():
    # pidof
    ck("pidof_absent", H.classify_pidof("PIDOF_RC=1\n"), "ABSENT")
    ck("pidof_absent_crlf", H.classify_pidof("PIDOF_RC=1\r\n"), "ABSENT")
    ck("pidof_active", H.classify_pidof("1234\nPIDOF_RC=0\n"), "ACTIVE")
    ck("pidof_active_multi", H.classify_pidof("1234 5678\nPIDOF_RC=0\n"), "ACTIVE")
    ck("pidof_dup_conflict", H.classify_pidof("PIDOF_RC=1\nPIDOF_RC=0\n"), "UNKNOWN")
    ck("pidof_dup_same", H.classify_pidof("PIDOF_RC=1\nPIDOF_RC=1\n"), "UNKNOWN")
    ck("pidof_rc1_with_pid", H.classify_pidof("1234\nPIDOF_RC=1\n"), "UNKNOWN")
    ck("pidof_rc0_no_pid", H.classify_pidof("PIDOF_RC=0\n"), "UNKNOWN")
    ck("pidof_empty", H.classify_pidof(""), "UNKNOWN")
    ck("pidof_rc_missing", H.classify_pidof("1234\n"), "UNKNOWN")
    ck("pidof_garbage", H.classify_pidof("Error: something\nPIDOF_RC=1\n"), "UNKNOWN")
    ck("pidof_timeout", H.classify_pidof("timeout\nPIDOF_RC=1\n"), "UNKNOWN")
    ck("pidof_extra_text", H.classify_pidof("PIDOF_RC=1\nextra\n"), "UNKNOWN")
    # services
    ck("svc_clear", H.classify_services("ACTIVITY MANAGER SERVICES (dumpsys activity services)\nNo services\n", "com.yuubinnkyoku.phonelm"), "CLEAR")
    ck("svc_clear_empty_list", H.classify_services("ACTIVITY MANAGER SERVICES (dumpsys activity services)\n", "com.yuubinnkyoku.phonelm"), "CLEAR")
    ck("svc_permission_denial", H.classify_services("ACTIVITY MANAGER SERVICES\nPermission Denial: dump failed\n", "com.yuubinnkyoku.phonelm"), "UNKNOWN")
    ck("svc_permission_denial_with_hdr", H.classify_services("ACTIVITY MANAGER SERVICES (dumpsys activity services)\nPermission Denial: can't dump\n", "com.yuubinnkyoku.phonelm"), "UNKNOWN")
    ck("svc_services_substring_only", H.classify_services("Services:\n", "com.yuubinnkyoku.phonelm"), "UNKNOWN")
    ck("svc_no_header", H.classify_services("No services\n", "com.yuubinnkyoku.phonelm"), "UNKNOWN")
    ck("svc_header_not_anchored", H.classify_services("x ACTIVITY MANAGER SERVICES\n", "com.yuubinnkyoku.phonelm"), "UNKNOWN")
    ck("svc_record", H.classify_services("ACTIVITY MANAGER SERVICES (dumpsys activity services)\n  * ServiceRecord{1a2b u0 com.yuubinnkyoku.phonelm/.Worker}\n", "com.yuubinnkyoku.phonelm"), "ACTIVE")
    ck("svc_package_name", H.classify_services("ACTIVITY MANAGER SERVICES (dumpsys activity services)\n    packageName=com.yuubinnkyoku.phonelm\n", "com.yuubinnkyoku.phonelm"), "ACTIVE")
    ck("svc_error_word", H.classify_services("ACTIVITY MANAGER SERVICES (dumpsys activity services)\nError: something\n", "com.yuubinnkyoku.phonelm"), "UNKNOWN")
    ck("svc_exception", H.classify_services("ACTIVITY MANAGER SERVICES\nException occurred\n", "com.yuubinnkyoku.phonelm"), "UNKNOWN")
    ck("svc_timeout", H.classify_services("ACTIVITY MANAGER SERVICES\ntimeout\n", "com.yuubinnkyoku.phonelm"), "UNKNOWN")
    ck("svc_truncated", H.classify_services("ACTIVITY MANAGER SERVICES\ntruncated\n", "com.yuubinnkyoku.phonelm"), "UNKNOWN")
    ck("svc_empty", H.classify_services("", "com.yuubinnkyoku.phonelm"), "UNKNOWN")
    ck("svc_unable_to", H.classify_services("ACTIVITY MANAGER SERVICES\nUnable to dump\n", "com.yuubinnkyoku.phonelm"), "UNKNOWN")
    ck("svc_cant_find", H.classify_services("ACTIVITY MANAGER SERVICES\nCan't find service: activity\n", "com.yuubinnkyoku.phonelm"), "UNKNOWN")
    ck("svc_other_pkg_record_clear", H.classify_services("ACTIVITY MANAGER SERVICES (dumpsys activity services)\n  * ServiceRecord{1a2b u0 com.other/.Svc}\n", "com.yuubinnkyoku.phonelm"), "CLEAR")
    # procs
    ck("procs_clear", H.classify_procs("init\nsystem_server\nzygote\n"), "CLEAR")
    ck("procs_active", H.classify_procs("init\ncom.yuubinnkyoku.phonelm\n"), "ACTIVE")
    ck("procs_active_hexatrain", H.classify_procs("init\nhexatrain_hmx_acc_residual_test\n"), "ACTIVE")
    ck("procs_no_init", H.classify_procs("system_server\nzygote\n"), "UNKNOWN")
    ck("procs_empty", H.classify_procs(""), "UNKNOWN")
    # CLI
    import subprocess
    tmp = os.path.join(os.path.dirname(HERE), "build", "loss1a")
    os.makedirs(tmp, exist_ok=True)
    f = os.path.join(tmp, "pidof_absent.txt")
    open(f, "w", encoding="utf-8").write("PIDOF_RC=1\n")
    r = subprocess.run([sys.executable, os.path.join(HERE, "loss1d2_active_helpers.py"), "pidof", f], capture_output=True, text=True)
    ck("cli_pidof_absent", r.stdout.strip(), "ABSENT")
    f2 = os.path.join(tmp, "svc_denial.txt")
    open(f2, "w", encoding="utf-8").write("ACTIVITY MANAGER SERVICES\nPermission Denial: dump failed\n")
    r = subprocess.run([sys.executable, os.path.join(HERE, "loss1d2_active_helpers.py"), "services", f2, "com.yuubinnkyoku.phonelm"], capture_output=True, text=True)
    ck("cli_svc_denial", r.stdout.strip(), "UNKNOWN")
    print("loss1d2_active_helper_tests=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
