#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Static audit for the loss1d-1 runner and registration (offline; never runs
the runner, ADB, the gate or a build)."""
import hashlib
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNNER = os.path.join(HERE, "run_loss1d2_body.sh")
RUNNER_TS3 = os.path.join(HERE, "run_ts3_rev4_3_body.sh")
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
    ts3 = open(RUNNER_TS3, encoding="utf-8").read()
    check("runner_exists", os.path.isfile(RUNNER))
    check("branch_pin", 'BRANCH="codex/hmx-loss1d-2-20270102"' in text)
    check("record_pin", 'RECORD="docs/evidence/loss1d2-body-0x0C2A6018/PHASE_B.md"' in text)
    check("stamp", 'STAMP="0x0C2A6018"' in text)
    check("project", 'PROJECT="hexatrain-loss1d2"' in text)
    check("evid", 'EVID="$WT/docs/evidence/loss1d2-body-$STAMP"' in text)
    check("private", 'PRIVATE_DIR="$WT/build/loss1d2-private"' in text)
    check("devdir", 'DEVDIR="/data/local/tmp/loss1d2"' in text)
    check("mode56_calls", text.count('6 56"') >= 3)
    check("no_mode54_left", " 6 54" not in text and "mode=54" not in text)
    check("no_stale_ts3_refs", "run_ts3_rev4_3_body.sh" not in text and "ts3_slots" not in text and "ts3_meta" not in text and "ts3_contract" not in text and "ts3_label" not in text)
    check("check_file_own", 'CHECK_FILE="$SCRIPT_DIR/run_loss1d2_body.sh"' in text)
    check("diff_guard_own", 'diff --quiet HEAD -- scripts/run_loss1d2_body.sh "$RECORD"' in text)
    check("no_b3_r2_rect_labels", "B3_R2_RECT_TRAINSTEP" not in text)
    check("uses_pure_parser", "loss1d2_parse_report.py" in text and "LOSS1D2_PARSED" in text)
    _psha = __import__("hashlib").sha256(open(os.path.join(HERE, "loss1d2_parse_report.py"), "rb").read()).hexdigest()
    check("parser_sha_pinned", ("EXPECT_REPORT_PARSER_SHA=\"%s\"" % _psha) in text)
    _zero = "0" * 64
    check("mode55_hashes_not_reused", ("EXPECT_SHA=\"%s\"" % _zero) in text and ("EXPECT_HOST_SHA=\"%s\"" % _zero) in text)
    check("mode55_hash_guard", "MODE55_SKEL_SHA" in text and "stale mode55 build hash" in text)
    check("no_grep_label_head", "sed -n \x27s/^loss1d2_label=" not in text and "head -1" not in text.split("loss1d2_parse_report.py")[1] if "loss1d2_parse_report.py" in text else False)
    check("preflight_expected_56", "loss1d2_runner_preflight_expected=./hexatrain_hmx_acc_residual_test 6 56" in text)
    # digest pins: skel/host built this run, stub unchanged
    skel = os.path.join(ROOT, "build", "d8skel", "loss1d2-body-r1.so")
    host = os.path.join(ROOT, "build", "n1host", "loss1d2", "hexatrain_hmx_acc_residual_test")
    stub = os.path.join(ROOT, "build", "n1host", "libhexatrain_hmx_acc_residual.so")
    host_built = os.path.isfile(host)
    if os.path.isfile(skel):
        if host_built:
            check("skel_sha_pin", ('EXPECT_SHA="%s"' % sha256(skel)) in text)
        else:
            # partial/stopped build: real pins must stay placeholders until a
            # successful pair exists (runner fails closed before the gate).
            check("skel_sha_pin_pending", 'EXPECT_SHA="0000000000000000000000000000000000000000000000000000000000000000"' in text)
    if os.path.isfile(host):
        check("host_sha_pin", ('EXPECT_HOST_SHA="%s"' % sha256(host)) in text)
    if os.path.isfile(stub):
        check("stub_sha_pin", ('EXPECT_STUB_SHA="%s"' % sha256(stub)) in text)
    # safety preserved from ts-3 rev4.3
    for key in ("GATE=\"/d/npu-gate/gate.sh\"", "PINNED_PID", "gadb()", "lock_pin_ok", "LOCK_LOST_FILE",
                "OWNED", "phase_b=PASS", "require_committed_pass", "identity.txt", "6 30 -strict-build-id"):
        check("safety_" + re.sub(r"[^a-z0-9]", "_", key.lower())[:30], key in text or key in ts3)
    check("literal_gate", 'GATE="/d/npu-gate/gate.sh"' in text)
    body_lines = [l for l in text.splitlines() if "hexatrain_hmx_acc_residual_test 6 56" in l and l.strip().startswith("gadb -s")]
    check("one_body_line", len(body_lines) == 1)
    # bash -n
    bash = r"C:\Program Files\Git\bin\bash.exe"
    if os.path.isfile(bash):
        rc = subprocess.run([bash, "-n", RUNNER], capture_output=True, text=True).returncode
        check("bash_n", rc == 0)
    print("loss1d2_runner_audit=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
