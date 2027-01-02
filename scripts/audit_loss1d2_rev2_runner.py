#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Static audit for the loss1d-2 rev2 (host-only packaging) runner and
registration (offline; never runs the runner, ADB, the gate or a build)."""
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNNER = os.path.join(HERE, "run_loss1d2_rev2_body.sh")
RUNNER_R1 = os.path.join(HERE, "run_loss1d2_body.sh")
SKEL = os.path.join(ROOT, "build", "d8skel", "loss1d2-body-r1.so")
SKEL_SHA = "0c426abf09b7e1ca3a249595d8f066188408c7c78cbc5a00ec68bb85b3bf08db"
HOST = os.path.join(ROOT, "build", "n1host", "loss1d2-rev2", "hexatrain_hmx_acc_residual_test")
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


def main():
    text = open(RUNNER, encoding="utf-8").read()
    r1 = open(RUNNER_R1, encoding="utf-8").read()
    check("runner_exists", os.path.isfile(RUNNER))
    check("branch_pin", 'BRANCH="codex/hmx-loss1d-2-20270102"' in text)
    check("record_pin", 'RECORD="docs/evidence/loss1d2-rev2-body-0x0C2A6018/PHASE_B.md"' in text)
    check("stamp", 'STAMP="0x0C2A6018"' in text)
    check("project", 'PROJECT="hexatrain-loss1d2rev2"' in text)
    check("evid", 'EVID="$WT/docs/evidence/loss1d2-rev2-body-$STAMP"' in text)
    check("private", 'PRIVATE_DIR="$WT/build/loss1d2-rev2-private"' in text)
    check("devdir", 'DEVDIR="/data/local/tmp/loss1d2rev2"' in text)
    check("hostexe", 'HOSTEXE="$WT/build/n1host/loss1d2-rev2/hexatrain_hmx_acc_residual_test"' in text)
    check("skel_r1_pinned", 'SKEL="$WT/build/d8skel/loss1d2-body-r1.so"' in text and ('EXPECT_SHA="%s"' % SKEL_SHA) in text)
    check("skel_file_sha", os.path.isfile(SKEL) and sha256(SKEL) == SKEL_SHA)
    check("mode56_calls", text.count('6 56"') >= 3)
    check("no_mode54_left", " 6 54" not in text and "mode=54" not in text)
    check("check_file_own", 'CHECK_FILE="$SCRIPT_DIR/run_loss1d2_rev2_body.sh"' in text)
    check("diff_guard_own", 'diff --quiet HEAD -- scripts/run_loss1d2_rev2_body.sh "$RECORD"' in text)
    check("uses_pure_parser", "loss1d2_parse_report.py" in text and "LOSS1D2REV2_PARSED" in text)
    _psha = hashlib.sha256(open(os.path.join(HERE, "loss1d2_parse_report.py"), "rb").read()).hexdigest()
    check("parser_sha_pinned", ('EXPECT_REPORT_PARSER_SHA="%s"' % _psha) in text)
    _zero = "0" * 64
    check("mode55_hashes_not_reused", ('EXPECT_SHA="%s"' % _zero) not in text and "MODE55_SKEL_SHA" in text)
    check("mode55_hash_guard", "MODE55_SKEL_SHA" in text and "stale mode55 build hash" in text)
    check("preflight_expected_56", "loss1d2rev2_runner_preflight_expected=./hexatrain_hmx_acc_residual_test 6 56" in text)
    # host pin: real only if a successful rev2 host exists, otherwise zero placeholder
    if os.path.isfile(HOST):
        check("host_sha_pin", ('EXPECT_HOST_SHA="%s"' % sha256(HOST)) in text)
    else:
        check("host_sha_pin_pending", ('EXPECT_HOST_SHA="%s"' % _zero) in text)
    stub = os.path.join(ROOT, "build", "n1host", "libhexatrain_hmx_acc_residual.so")
    if os.path.isfile(stub):
        check("stub_sha_pin", ('EXPECT_STUB_SHA="%s"' % sha256(stub)) in text)
    # r1 runner and evidence preserved untouched
    check("r1_runner_preserved", os.path.isfile(RUNNER_R1) and 'EVID="$WT/docs/evidence/loss1d2-body-$STAMP"' in r1)
    check("r1_build_stop_preserved", os.path.isfile(os.path.join(ROOT, "docs", "evidence", "loss1d2-body-0x0C2A6018", "BUILD_STOP.md")))
    check("r1_prereg_preserved", os.path.isfile(os.path.join(ROOT, "docs", "hmx-v81-loss1d-2-device-prereg.md")))
    check("rev2_prereg_exists", os.path.isfile(os.path.join(ROOT, "docs", "hmx-v81-loss1d-2-device-prereg-rev2.md")))
    # bash -n
    bash = r"C:\Program Files\Git\bin\bash.exe"
    if os.path.isfile(bash):
        rc = subprocess.run([bash, "-n", RUNNER], capture_output=True, text=True).returncode
        check("bash_n", rc == 0)
    print("loss1d2_rev2_runner_audit=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
