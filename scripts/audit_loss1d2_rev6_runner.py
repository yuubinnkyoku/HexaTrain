#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Static audit for the loss1d-2 rev6 (runner-only fix) runner and
registration (offline; never runs the runner, ADB, the gate or a build).

Checks: fresh rev6 paths/pins, versioned shared pure identity classifier v2
wiring, no stale v1 helper, identity v2 positives/negatives on the archived
fixture (appended signed-negative / standalone status tokens rejected), body
protocol compatibility, runner-text mutations."""
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import loss1d2_identity_helpers_v2 as IH2  # noqa: E402
import loss1d2_parse_report as PR  # noqa: E402

RUNNER = os.path.join(HERE, "run_loss1d2_rev6_body.sh")
RUNNER_REV5 = os.path.join(HERE, "run_loss1d2_rev5_body.sh")
IDH2 = os.path.join(HERE, "loss1d2_identity_helpers_v2.py")
PARSER = os.path.join(HERE, "loss1d2_parse_report.py")
ACTIVE = os.path.join(HERE, "loss1d2_active_helpers.py")
SKEL_SHA = "0c426abf09b7e1ca3a249595d8f066188408c7c78cbc5a00ec68bb85b3bf08db"
HOST_SHA = "251df05145cdc2ac1bb38b3b67c460d8e3abf056ab113d3747c56f25a83f76dc"
STUB_SHA = "045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1"
FIXTURE = os.path.join(ROOT, "docs", "evidence", "ts3-body-0x0C2A6016-r43", "identity.txt")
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
    c("record_pin", 'RECORD="docs/evidence/loss1d2-rev6-body-0x0C2A6018/PHASE_B.md"' in text)
    c("stamp", 'STAMP="0x0C2A6018"' in text)
    c("project", 'PROJECT="hexatrain-loss1d2rev6"' in text)
    c("evid", 'EVID="$WT/docs/evidence/loss1d2-rev6-body-$STAMP"' in text)
    c("private", 'PRIVATE_DIR="$WT/build/loss1d2-rev6-private"' in text)
    c("devdir", 'DEVDIR="/data/local/tmp/loss1d2rev6"' in text)
    c("hostexe", 'HOSTEXE="$WT/build/n1host/loss1d2-rev2/hexatrain_hmx_acc_residual_test"' in text)
    c("skel_r1_pinned", 'SKEL="$WT/build/d8skel/loss1d2-body-r1.so"' in text and ('EXPECT_SHA="%s"' % SKEL_SHA) in text)
    c("host_pin", ('EXPECT_HOST_SHA="%s"' % HOST_SHA) in text)
    c("stub_pin", ('EXPECT_STUB_SHA="%s"' % STUB_SHA) in text)
    c("parser_pin", ('EXPECT_REPORT_PARSER_SHA="%s"' % sha256(PARSER)) in text)
    c("active_helpers_pin", ('EXPECT_HELPERS_SHA="%s"' % sha256(ACTIVE)) in text)
    c("identity_helpers_v2_pin", ('EXPECT_IDENTITY_HELPERS_SHA="%s"' % sha256(IDH2)) in text)
    c("identity_helpers_v2_via_WT", 'IDENTITY_HELPERS="$WT/scripts/loss1d2_identity_helpers_v2.py"' in text)
    c("no_v1_identity_helper", 'loss1d2_identity_helpers.py"' not in text)
    c("report_parser_via_WT", 'REPORT_PARSER="$WT/scripts/loss1d2_parse_report.py"' in text)
    c("wt_pwd_W_no_fallback", 'WT="$(pwd -W 2>/dev/null)" || WT=""' in text and '|| pwd)' not in text)
    c("wt_drive_form_check", 'grep -Eq \'^[A-Za-z]:/\'' in text and "WT is not a Windows drive form" in text)
    c("check_file_own", 'CHECK_FILE="$SCRIPT_DIR/run_loss1d2_rev6_body.sh"' in text)
    c("diff_guard_own", 'diff --quiet HEAD -- scripts/run_loss1d2_rev6_body.sh "$RECORD"' in text)
    c("identity_classifier_call", 'IDCLASS=$(python "$IDENTITY_HELPERS" "$EVID/identity.txt" "$STAMP"' in text)
    c("identity_classifier_rc", 'if [ "$IDCLSRC" -ne 0 ] || [ "$IDCLASS" != "PASS" ]; then' in text)
    c("identity_helpers_in_digest_loop", '"$IDENTITY_HELPERS"' in text and "$EXPECT_IDENTITY_HELPERS_SHA" in text)
    c("no_stale_build_id_grep", 'grep -c "^build_id_status=MATCH$"' not in text)
    c("active_helper_procs", 'python "$HELPERS" procs' in text)
    c("active_helper_pidof", 'python "$HELPERS" pidof' in text)
    c("active_helper_services", 'python "$HELPERS" services' in text)
    c("active_clear_marker", "LOSS1D2REV6_ACTIVE_RUN_CLEAR" in text)
    c("chmod_rc_required", 'chmod 755 $DEVDIR/hexatrain_hmx_acc_residual_test" || { echo "LOSS1D2REV6_STOP chmod failed"; finish 11; }' in text)
    c("identity_cmd_literal", 'LD_LIBRARY_PATH=$DEVDIR ADSP_LIBRARY_PATH=$DEVDIR ./hexatrain_hmx_acc_residual_test 6 30 -strict-build-id" > "$EVID/identity.txt"' in text)
    c("body_cmd_literal", 'LD_LIBRARY_PATH=$DEVDIR ADSP_LIBRARY_PATH=$DEVDIR ./hexatrain_hmx_acc_residual_test 6 56" > "$F"' in text)
    c("preflight_expected_56", "loss1d2rev6_runner_preflight_expected=./hexatrain_hmx_acc_residual_test 6 56" in text)
    c("gate_literal", 'GATE="/d/npu-gate/gate.sh"' in text)
    c("lock_pin", "lock_pin_ok" in text and "LOCK_LOST_FILE" in text and "gadb_precheck" in text)
    c("phase_b_guard", "require_committed_pass" in text and "phase_b=PASS" in text)
    return bad


def main():
    text = open(RUNNER, encoding="utf-8").read()
    bad = audit_text(text)
    check("runner_exists", os.path.isfile(RUNNER))
    check("audit_clean", not bad)
    if bad:
        print("  failed:", bad)
    base = open(FIXTURE, encoding="utf-8", errors="replace").read()
    pos = base.replace("0x0c2a6016", "0x0c2a6018")
    check("pos_pass", IH2.classify_identity(pos, "0x0c2a6018") == ("PASS", ""))
    check("pos_crlf_pass", IH2.classify_identity(pos.replace("\n", "\r\n"), "0x0c2a6018") == ("PASS", ""))
    # reviewer rev5 negatives
    check("neg_append_identity_status_neg", IH2.classify_identity(pos + "identity_status=-1\n", "0x0c2a6018")[0] == "FAIL")
    check("neg_append_build_id_status_mismatch", IH2.classify_identity(pos + "build_id_status=MISMATCH\n", "0x0c2a6018")[0] == "FAIL")
    check("neg_dup_identity_ok", IH2.classify_identity(pos + "IDENTITY_OK=PASS\n", "0x0c2a6018")[0] == "FAIL")
    check("neg_unknown_line", IH2.classify_identity(pos + "something_else=1\n", "0x0c2a6018")[0] == "FAIL")
    check("neg_wrong_stamp", IH2.classify_identity(pos.replace("dsp_build_id=0x0c2a6018", "dsp_build_id=0x0c2a6017"), "0x0c2a6018")[0] == "FAIL")
    check("neg_wrong_status", IH2.classify_identity(pos.replace("build_id_status=MATCH", "build_id_status=MISMATCH"), "0x0c2a6018")[0] == "FAIL")
    # body-stdout protocol: non-loss1d2_ lines ignored by parser
    body = ("identity_status=0 dsp_revision=3 dsp_q=6 dsp_mode=30 dsp_arch=81\n"
            "build_id=0x0c2a6018 dsp_build_id=0x0c2a6018 build_id_status=MATCH\ndsp_identity=MATCH\n"
            "rpc_status=0 magic=0x484d5831 dsp_arch=81 vtcm_bytes=12416 kernel_us=0 power=0 modeA_lock=0 modeB_lock=0 hmx_executed=1 trials=1\n"
            "loss1d2_contract=FAIL\nloss1d2_label=LOSS1D_NS5_CONTRACT_FAILED\nloss1d2_verdict=LOSS1D_NS5_CONTRACT_FAILED\n"
            "loss1d2_contract_detail=first_bad=x\n"
            "RPC_OK=PASS rpc_status=0 dsp_status=OK\nIDENTITY_OK=PASS\n")
    res, err = PR.parse_text(body)
    check("parser_ignores_non_loss1d2_lines", err is None and res is not None and res[0] == "FAIL")
    muts = {
        "mut_remove_identity_classifier": text.replace('IDCLASS=$(python "$IDENTITY_HELPERS" "$EVID/identity.txt" "$STAMP" 2>&1 | tr -d \'\\r\')', 'IDCLASS=PASS'),
        "mut_loose_identity_rc": text.replace('if [ "$IDCLSRC" -ne 0 ] || [ "$IDCLASS" != "PASS" ]; then', 'if [ "$IDCLASS" != "PASS" ]; then'),
        "mut_v1_identity_helper": text.replace('IDENTITY_HELPERS="$WT/scripts/loss1d2_identity_helpers_v2.py"', 'IDENTITY_HELPERS="$WT/scripts/loss1d2_identity_helpers.py"'),
        "mut_identity_helpers_posix": text.replace('IDENTITY_HELPERS="$WT/scripts/loss1d2_identity_helpers_v2.py"', 'IDENTITY_HELPERS="$SCRIPT_DIR/loss1d2_identity_helpers_v2.py"'),
        "mut_zero_host_pin": text.replace('EXPECT_HOST_SHA="%s"' % HOST_SHA, 'EXPECT_HOST_SHA="%s"' % ("0" * 64)),
        "mut_stale_grep_reintroduced": text.replace('IDCLASS=$(python "$IDENTITY_HELPERS" "$EVID/identity.txt" "$STAMP" 2>&1 | tr -d \'\\r\')',
                                                     'if [ "$(grep -c "^build_id_status=MATCH$" "$EVID/identity.txt" || true)" != "1" ]; then exit 12; fi\nIDCLASS=PASS'),
    }
    for name, mt in muts.items():
        check(name + "_fails_audit", mt != text and len(audit_text(mt)) > 0)
    check("rev5_runner_preserved", os.path.isfile(RUNNER_REV5))
    check("rev5_blocked_preserved", os.path.isfile(os.path.join(ROOT, "docs", "evidence", "loss1d2-rev5-body-0x0C2A6018", "PHASE_B_BLOCKED.md")))
    check("rev4_blocked_preserved", os.path.isfile(os.path.join(ROOT, "docs", "evidence", "loss1d2-rev4-body-0x0C2A6018", "PHASE_B_BLOCKED.md")))
    check("rev3_blocked_preserved", os.path.isfile(os.path.join(ROOT, "docs", "evidence", "loss1d2-rev3-body-0x0C2A6018", "PHASE_B_BLOCKED.md")))
    check("rev2_blocked_preserved", os.path.isfile(os.path.join(ROOT, "docs", "evidence", "loss1d2-rev2-body-0x0C2A6018", "PHASE_B_BLOCKED.md")))
    check("r1_build_stop_preserved", os.path.isfile(os.path.join(ROOT, "docs", "evidence", "loss1d2-body-0x0C2A6018", "BUILD_STOP.md")))
    check("rev6_prereg_exists", os.path.isfile(os.path.join(ROOT, "docs", "hmx-v81-loss1d-2-device-prereg-rev6.md")))
    bash = r"C:\Program Files\Git\bin\bash.exe"
    if os.path.isfile(bash):
        rc = subprocess.run([bash, "-n", RUNNER], capture_output=True, text=True).returncode
        check("bash_n", rc == 0)
    print("loss1d2_rev6_runner_audit=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
