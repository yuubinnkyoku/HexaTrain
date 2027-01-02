#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Static audit for the loss1d-2 rev3 (runner-only fix) runner and registration
(offline; never runs the runner, ADB, the gate or a build).

Includes path-mutation negatives: mutating REPORT_PARSER back to the POSIX
$SCRIPT_DIR form, mutating WT to a POSIX fallback, and removing the active-run
pidof/services checks MUST each make the audit fail."""
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNNER = os.path.join(HERE, "run_loss1d2_rev3_body.sh")
RUNNER_REV2 = os.path.join(HERE, "run_loss1d2_rev2_body.sh")
SKEL = os.path.join(ROOT, "build", "d8skel", "loss1d2-body-r1.so")
SKEL_SHA = "0c426abf09b7e1ca3a249595d8f066188408c7c78cbc5a00ec68bb85b3bf08db"
HOST = os.path.join(ROOT, "build", "n1host", "loss1d2-rev2", "hexatrain_hmx_acc_residual_test")
HOST_SHA = "251df05145cdc2ac1bb38b3b67c460d8e3abf056ab113d3747c56f25a83f76dc"
STUB = os.path.join(ROOT, "build", "n1host", "libhexatrain_hmx_acc_residual.so")
STUB_SHA = "045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1"
PARSER = os.path.join(HERE, "loss1d2_parse_report.py")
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
    """Return a list of failed check names for the given runner text."""
    bad = []

    def c(name, cond):
        if not cond:
            bad.append(name)

    c("branch_pin", 'BRANCH="codex/hmx-loss1d-2-20270102"' in text)
    c("record_pin", 'RECORD="docs/evidence/loss1d2-rev3-body-0x0C2A6018/PHASE_B.md"' in text)
    c("stamp", 'STAMP="0x0C2A6018"' in text)
    c("project", 'PROJECT="hexatrain-loss1d2rev3"' in text)
    c("evid", 'EVID="$WT/docs/evidence/loss1d2-rev3-body-$STAMP"' in text)
    c("private", 'PRIVATE_DIR="$WT/build/loss1d2-rev3-private"' in text)
    c("devdir", 'DEVDIR="/data/local/tmp/loss1d2rev3"' in text)
    c("hostexe", 'HOSTEXE="$WT/build/n1host/loss1d2-rev2/hexatrain_hmx_acc_residual_test"' in text)
    c("skel_r1_pinned", 'SKEL="$WT/build/d8skel/loss1d2-body-r1.so"' in text and ('EXPECT_SHA="%s"' % SKEL_SHA) in text)
    c("host_pin", ('EXPECT_HOST_SHA="%s"' % HOST_SHA) in text)
    c("stub_pin", ('EXPECT_STUB_SHA="%s"' % STUB_SHA) in text)
    c("parser_pin", ('EXPECT_REPORT_PARSER_SHA="%s"' % sha256(PARSER)) in text)
    c("mode56_calls", text.count('6 56"') >= 3)
    c("no_mode54_left", " 6 54" not in text and "mode=54" not in text)
    c("check_file_own", 'CHECK_FILE="$SCRIPT_DIR/run_loss1d2_rev3_body.sh"' in text)
    c("diff_guard_own", 'diff --quiet HEAD -- scripts/run_loss1d2_rev3_body.sh "$RECORD"' in text)
    c("uses_pure_parser", "loss1d2_parse_report.py" in text and "LOSS1D2REV3_PARSED" in text)
    c("mode55_hash_guard", "MODE55_SKEL_SHA" in text and "stale mode55 build hash" in text)
    c("preflight_expected_56", "loss1d2rev3_runner_preflight_expected=./hexatrain_hmx_acc_residual_test 6 56" in text)
    # --- rev3 path fixes (the point of this registration) ---
    c("wt_pwd_W_no_fallback", 'WT="$(pwd -W 2>/dev/null)" || WT=""' in text and '|| pwd)' not in text)
    c("wt_drive_form_check", 'grep -Eq \'^[A-Za-z]:/\'' in text and "WT is not a Windows drive form" in text)
    c("report_parser_via_WT", 'REPORT_PARSER="$WT/scripts/loss1d2_parse_report.py"' in text)
    c("no_posix_report_parser", 'REPORT_PARSER="$SCRIPT_DIR/' not in text)
    _pycalls = [l for l in text.splitlines() if l.strip().startswith("python ") or "=$(python " in l or " python " in l and not l.lstrip().startswith("#")]
    c("single_python_call", len([l for l in text.splitlines() if ("python " in l and not l.lstrip().startswith("#"))]) == 1)
    c("python_arg_drive", 'python "$REPORT_PARSER" "$F"' in text)
    # --- active-run fail closed (ps + pidof + services) ---
    c("active_ps", "ps -A -o NAME" in text and "active process or unreadable process list" in text)
    c("active_pidof", "pidof $P" in text and "active or unknown pidof result" in text)
    c("active_services", "dumpsys activity services" in text and "active app service present" in text and "services output unrecognized" in text)
    c("active_clear_marker", "LOSS1D2REV3_ACTIVE_RUN_CLEAR" in text)
    # --- preserved safety ---
    c("gate_literal", 'GATE="/d/npu-gate/gate.sh"' in text)
    c("lock_pin", "lock_pin_ok" in text and "LOCK_LOST_FILE" in text and "gadb_precheck" in text)
    c("phase_b_guard", "require_committed_pass" in text and "phase_b=PASS" in text)
    c("identity_strict", "6 30 -strict-build-id" in text and "IDENTITY_OK=PASS" in text)
    return bad


def main():
    text = open(RUNNER, encoding="utf-8").read()
    bad = audit_text(text)
    check("runner_exists", os.path.isfile(RUNNER))
    check("audit_clean", not bad)
    if bad:
        print("  failed:", bad)
    check("skel_file_sha", os.path.isfile(SKEL) and sha256(SKEL) == SKEL_SHA)
    check("host_file_sha", os.path.isfile(HOST) and sha256(HOST) == HOST_SHA)
    check("stub_file_sha", os.path.isfile(STUB) and sha256(STUB) == STUB_SHA)
    # mutation negatives (each must make audit_text report failures)
    muts = {
        "mut_report_parser_posix": text.replace('REPORT_PARSER="$WT/scripts/loss1d2_parse_report.py"',
                                                 'REPORT_PARSER="$SCRIPT_DIR/loss1d2_parse_report.py"'),
        "mut_wt_posix_fallback": text.replace('WT="$(pwd -W 2>/dev/null)" || WT=""',
                                              'WT="$(cd "$SCRIPT_DIR/.." && pwd -W 2>/dev/null || pwd)"'),
        "mut_remove_pidof": text.replace("pidof $P", "echo removed"),
        "mut_remove_services": text.replace("dumpsys activity services", "echo removed"),
        "mut_host_pin_zero": text.replace('EXPECT_HOST_SHA="%s"' % HOST_SHA, 'EXPECT_HOST_SHA="%s"' % ("0" * 64)),
    }
    for name, mt in muts.items():
        check(name + "_fails_audit", mt != text and len(audit_text(mt)) > 0)
    # preserved r1/rev2 artifacts
    check("r1_runner_preserved", os.path.isfile(os.path.join(HERE, "run_loss1d2_body.sh")))
    check("rev2_runner_preserved", os.path.isfile(RUNNER_REV2))
    check("r1_build_stop_preserved", os.path.isfile(os.path.join(ROOT, "docs", "evidence", "loss1d2-body-0x0C2A6018", "BUILD_STOP.md")))
    check("rev2_blocked_preserved", os.path.isfile(os.path.join(ROOT, "docs", "evidence", "loss1d2-rev2-body-0x0C2A6018", "PHASE_B_BLOCKED.md")))
    check("rev3_prereg_exists", os.path.isfile(os.path.join(ROOT, "docs", "hmx-v81-loss1d-2-device-prereg-rev3.md")))
    bash = r"C:\Program Files\Git\bin\bash.exe"
    if os.path.isfile(bash):
        rc = subprocess.run([bash, "-n", RUNNER], capture_output=True, text=True).returncode
        check("bash_n", rc == 0)
    print("loss1d2_rev3_runner_audit=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
