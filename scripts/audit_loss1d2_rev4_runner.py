#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Static audit for the loss1d-2 rev4 (runner-only fix) runner and
registration (offline; never runs the runner, ADB, the gate or a build).

Checks: fresh rev4 paths/pins, shared pure active-run classifier wiring,
chmod rc required, exact unique identity success output, full preflight /
identity / body command literals, and negative tests using the extracted
pure functions only (the rev3 BLOCKED fail-open cases) plus runner-text
mutations."""
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import loss1d2_active_helpers as H  # noqa: E402

RUNNER = os.path.join(HERE, "run_loss1d2_rev4_body.sh")
RUNNER_REV3 = os.path.join(HERE, "run_loss1d2_rev3_body.sh")
HELPERS = os.path.join(HERE, "loss1d2_active_helpers.py")
PARSER = os.path.join(HERE, "loss1d2_parse_report.py")
SKEL_SHA = "0c426abf09b7e1ca3a249595d8f066188408c7c78cbc5a00ec68bb85b3bf08db"
HOST_SHA = "251df05145cdc2ac1bb38b3b67c460d8e3abf056ab113d3747c56f25a83f76dc"
STUB_SHA = "045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1"
fails = 0


def check(name, cond):
    global fails
    print("%s %s" % ("PASS" if cond else "FAIL", name))
    if not cond:
        fails += 1


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_text(text):
    bad = []

    def c(name, cond):
        if not cond:
            bad.append(name)

    c("branch_pin", 'BRANCH="codex/hmx-loss1d-2-20270102"' in text)
    c("record_pin", 'RECORD="docs/evidence/loss1d2-rev4-body-0x0C2A6018/PHASE_B.md"' in text)
    c("stamp", 'STAMP="0x0C2A6018"' in text)
    c("project", 'PROJECT="hexatrain-loss1d2rev4"' in text)
    c("evid", 'EVID="$WT/docs/evidence/loss1d2-rev4-body-$STAMP"' in text)
    c("private", 'PRIVATE_DIR="$WT/build/loss1d2-rev4-private"' in text)
    c("devdir", 'DEVDIR="/data/local/tmp/loss1d2rev4"' in text)
    c("hostexe", 'HOSTEXE="$WT/build/n1host/loss1d2-rev2/hexatrain_hmx_acc_residual_test"' in text)
    c("skel_r1_pinned", 'SKEL="$WT/build/d8skel/loss1d2-body-r1.so"' in text and ('EXPECT_SHA="%s"' % SKEL_SHA) in text)
    c("host_pin", ('EXPECT_HOST_SHA="%s"' % HOST_SHA) in text)
    c("stub_pin", ('EXPECT_STUB_SHA="%s"' % STUB_SHA) in text)
    c("parser_pin", ('EXPECT_REPORT_PARSER_SHA="%s"' % sha256(PARSER)) in text)
    c("helpers_pin", ('EXPECT_HELPERS_SHA="%s"' % sha256(HELPERS)) in text)
    c("helpers_via_WT", 'HELPERS="$WT/scripts/loss1d2_active_helpers.py"' in text)
    c("report_parser_via_WT", 'REPORT_PARSER="$WT/scripts/loss1d2_parse_report.py"' in text)
    c("wt_pwd_W_no_fallback", 'WT="$(pwd -W 2>/dev/null)" || WT=""' in text and '|| pwd)' not in text)
    c("wt_drive_form_check", 'grep -Eq \'^[A-Za-z]:/\'' in text and "WT is not a Windows drive form" in text)
    c("check_file_own", 'CHECK_FILE="$SCRIPT_DIR/run_loss1d2_rev4_body.sh"' in text)
    c("diff_guard_own", 'diff --quiet HEAD -- scripts/run_loss1d2_rev4_body.sh "$RECORD"' in text)
    # active-run via shared helper
    c("active_helper_procs", 'python "$HELPERS" procs' in text)
    c("active_helper_pidof", 'python "$HELPERS" pidof' in text)
    c("active_helper_services", 'python "$HELPERS" services' in text)
    c("no_inline_pidof_rc_head", 'PIDRC=$(printf' not in text and 'sed -n \'s/^PIDOF_RC=' not in text)
    c("no_substring_services_accept", "No services|Services:'" not in text and 'grep -Eq \'ACTIVITY MANAGER SERVICES|No services|Services:\'' not in text)
    c("active_clear_marker", "LOSS1D2REV4_ACTIVE_RUN_CLEAR" in text)
    c("active_fail_closed_cases", "active process state unknown" in text and "pidof unknown result" in text and "services output unrecognized or error (unknown)" in text)
    # chmod rc required
    c("chmod_rc_required", 'chmod 755 $DEVDIR/hexatrain_hmx_acc_residual_test" || { echo "LOSS1D2REV4_STOP chmod failed"; finish 11; }' in text)
    # exact unique identity success output
    c("identity_exact_unique", 'grep -c "^IDENTITY_OK=PASS$"' in text and '"$(grep -c "^IDENTITY_OK=PASS$" "$EVID/identity.txt" || true)" != "1"' in text)
    c("build_id_exact_unique", 'grep -c "^build_id_status=MATCH$" "$EVID/identity.txt" || true)" != "1"' in text)
    # full command literals
    c("identity_cmd_literal", 'LD_LIBRARY_PATH=$DEVDIR ADSP_LIBRARY_PATH=$DEVDIR ./hexatrain_hmx_acc_residual_test 6 30 -strict-build-id" > "$EVID/identity.txt"' in text)
    c("body_cmd_literal", 'LD_LIBRARY_PATH=$DEVDIR ADSP_LIBRARY_PATH=$DEVDIR ./hexatrain_hmx_acc_residual_test 6 56" > "$F"' in text)
    c("preflight_expected_56", "loss1d2rev4_runner_preflight_expected=./hexatrain_hmx_acc_residual_test 6 56" in text)
    c("preflight_run_count", "RUN_COUNT=$(grep -Ec '^[[:space:]]*gadb .*\\./hexatrain_hmx_acc_residual_test 6 56\"' \"$CHECK_FILE\"" in text)
    c("gate_literal", 'GATE="/d/npu-gate/gate.sh"' in text)
    c("lock_pin", "lock_pin_ok" in text and "LOCK_LOST_FILE" in text and "gadb_precheck" in text)
    c("phase_b_guard", "require_committed_pass" in text and "phase_b=PASS" in text)
    c("helpers_in_digest_loop", '"$HELPERS"' in text and "$EXPECT_HELPERS_SHA" in text)
    return bad


def main():
    text = open(RUNNER, encoding="utf-8").read()
    bad = audit_text(text)
    check("runner_exists", os.path.isfile(RUNNER))
    check("audit_clean", not bad)
    if bad:
        print("  failed:", bad)
    # pure-function negatives (extracted classifier only; no device/runner)
    check("neg_pidof_dup_conflict", H.classify_pidof("PIDOF_RC=1\nPIDOF_RC=0\n") == "UNKNOWN")
    check("neg_pidof_dup_same", H.classify_pidof("PIDOF_RC=1\nPIDOF_RC=1\n") == "UNKNOWN")
    check("neg_services_permission_denial", H.classify_services("ACTIVITY MANAGER SERVICES\nPermission Denial: dump failed\n", "com.yuubinnkyoku.phonelm") == "UNKNOWN")
    check("neg_services_substring_only", H.classify_services("Services:\n", "com.yuubinnkyoku.phonelm") == "UNKNOWN")
    check("pos_pidof_absent", H.classify_pidof("PIDOF_RC=1\n") == "ABSENT")
    check("pos_services_clear", H.classify_services("ACTIVITY MANAGER SERVICES (dumpsys activity services)\nNo services\n", "com.yuubinnkyoku.phonelm") == "CLEAR")
    # runner-text mutations
    muts = {
        "mut_report_parser_posix": text.replace('REPORT_PARSER="$WT/scripts/loss1d2_parse_report.py"',
                                                 'REPORT_PARSER="$SCRIPT_DIR/loss1d2_parse_report.py"'),
        "mut_helpers_posix": text.replace('HELPERS="$WT/scripts/loss1d2_active_helpers.py"',
                                          'HELPERS="$SCRIPT_DIR/loss1d2_active_helpers.py"'),
        "mut_remove_pidof_helper": text.replace('python "$HELPERS" pidof', 'echo ABSENT'),
        "mut_remove_services_helper": text.replace('python "$HELPERS" services', 'echo CLEAR'),
        "mut_remove_chmod_rc": text.replace(' || { echo "LOSS1D2REV4_STOP chmod failed"; finish 11; }', ''),
        "mut_loose_identity": text.replace('"$(grep -c "^IDENTITY_OK=PASS$" "$EVID/identity.txt" || true)" != "1"', '! grep -q "^IDENTITY_OK=PASS" "$EVID/identity.txt"'),
        "mut_zero_host_pin": text.replace('EXPECT_HOST_SHA="%s"' % HOST_SHA, 'EXPECT_HOST_SHA="%s"' % ("0" * 64)),
        "mut_loose_wt": text.replace('WT="$(pwd -W 2>/dev/null)" || WT=""', 'WT="$(cd "$SCRIPT_DIR/.." && pwd -W 2>/dev/null || pwd)"'),
    }
    for name, mt in muts.items():
        check(name + "_fails_audit", mt != text and len(audit_text(mt)) > 0)
    # preserved artifacts
    check("rev3_runner_preserved", os.path.isfile(RUNNER_REV3))
    check("rev3_prereg_exists", os.path.isfile(os.path.join(ROOT, "docs", "hmx-v81-loss1d-2-device-prereg-rev3.md")))
    check("rev2_blocked_preserved", os.path.isfile(os.path.join(ROOT, "docs", "evidence", "loss1d2-rev2-body-0x0C2A6018", "PHASE_B_BLOCKED.md")))
    check("r1_build_stop_preserved", os.path.isfile(os.path.join(ROOT, "docs", "evidence", "loss1d2-body-0x0C2A6018", "BUILD_STOP.md")))
    bash = r"C:\Program Files\Git\bin\bash.exe"
    if os.path.isfile(bash):
        rc = subprocess.run([bash, "-n", RUNNER], capture_output=True, text=True).returncode
        check("bash_n", rc == 0)
    print("loss1d2_rev4_runner_audit=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
