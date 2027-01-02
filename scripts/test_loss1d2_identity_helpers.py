#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline tests for the shared pure identity classifier
(scripts/loss1d2_identity_helpers.py) using the archived ts-3 identity fixture
with ONLY the stamp replaced for the positive, plus wrong-stamp / wrong-status
/ conflict / duplicate / absent negatives.  Also exercises the exact CLI via
real Git Bash with MSYS_NO_PATHCONV=1 (drive paths).  No device, no ADB, no
runner invocation."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import loss1d2_identity_helpers as I  # noqa: E402

FIXTURE = os.path.join(ROOT, "docs", "evidence", "ts3-body-0x0C2A6016-r43", "identity.txt")
STAMP = "0x0c2a6018"
OLD = "0x0c2a6016"
fails = 0


def ck(name, cond):
    global fails
    print("%s %s" % ("PASS" if cond else "FAIL", name))
    if not cond:
        fails += 1


def main():
    base = open(FIXTURE, encoding="utf-8", errors="replace").read()
    # the archived fixture has the ts-3 stamp 0x0c2a6016; replace ONLY the stamp
    pos = base.replace(OLD, STAMP)
    ck("fixture_has_old_stamp", OLD in base)
    ck("pos_pass", I.classify_identity(pos, STAMP) == ("PASS", ""))
    # CRLF normalized
    ck("pos_crlf_pass", I.classify_identity(pos.replace("\n", "\r\n"), STAMP) == ("PASS", ""))
    # wrong stamp in the build line (one side)
    bad1 = pos.replace("build_id=0x0c2a6018 dsp_build_id=0x0c2a6018", "build_id=0x0c2a6017 dsp_build_id=0x0c2a6018")
    ck("neg_wrong_build_stamp", I.classify_identity(bad1, STAMP)[0] == "FAIL")
    bad2 = pos.replace("dsp_build_id=0x0c2a6018", "dsp_build_id=0x0c2a6017")
    ck("neg_wrong_dsp_stamp", I.classify_identity(bad2, STAMP)[0] == "FAIL")
    # wrong status
    bad3 = pos.replace("build_id_status=MATCH", "build_id_status=MISMATCH")
    ck("neg_wrong_status", I.classify_identity(bad3, STAMP)[0] == "FAIL")
    # duplicate build line
    bad4 = pos + "\nbuild_id=0x0c2a6018 dsp_build_id=0x0c2a6018 build_id_status=MATCH\n"
    ck("neg_duplicate_build", I.classify_identity(bad4, STAMP)[0] == "FAIL")
    # conflicting dsp_identity
    bad5 = pos.replace("dsp_identity=MATCH", "dsp_identity=MATCH\ndsp_identity=MISMATCH")
    ck("neg_duplicate_dsp_identity", I.classify_identity(bad5, STAMP)[0] == "FAIL")
    bad6 = pos.replace("dsp_identity=MATCH", "dsp_identity=MISMATCH")
    ck("neg_dsp_identity_mismatch", I.classify_identity(bad6, STAMP)[0] == "FAIL")
    # IDENTITY_OK FAIL / duplicate
    bad7 = pos.replace("IDENTITY_OK=PASS", "IDENTITY_OK=FAIL")
    ck("neg_identity_ok_fail", I.classify_identity(bad7, STAMP)[0] == "FAIL")
    bad8 = pos + "\nIDENTITY_OK=PASS\n"
    ck("neg_duplicate_identity_ok", I.classify_identity(bad8, STAMP)[0] == "FAIL")
    # identity_fail / strict_identity_fail / BUILD_ID=UNAVAILABLE lines
    for line in ("identity_fail=build_id", "strict_identity_fail=unavailable",
                 "BUILD_ID=UNAVAILABLE dsp_build_id=0x0c2a6018 expected_build_id=0x0c2a6018"):
        ck("neg_reject_" + line.split("=")[0].split()[0].lower(), I.classify_identity(pos + "\n" + line + "\n", STAMP)[0] == "FAIL")
    # absent build line
    bad9 = "\n".join(l for l in pos.splitlines() if not l.startswith("build_id=")) + "\n"
    ck("neg_absent_build_line", I.classify_identity(bad9, STAMP)[0] == "FAIL")
    # absent IDENTITY_OK
    bad10 = "\n".join(l for l in pos.splitlines() if not l.startswith("IDENTITY_OK=")) + "\n"
    ck("neg_absent_identity_ok", I.classify_identity(bad10, STAMP)[0] == "FAIL")
    # identity_status nonzero / duplicate
    bad11 = pos.replace("identity_status=0 ", "identity_status=1 ")
    ck("neg_identity_status_nonzero", I.classify_identity(bad11, STAMP)[0] == "FAIL")
    bad12 = pos + "\nidentity_status=0 dsp_revision=3 dsp_q=6 dsp_mode=30 dsp_arch=81\n"
    ck("neg_duplicate_identity_status", I.classify_identity(bad12, STAMP)[0] == "FAIL")
    # empty
    ck("neg_empty", I.classify_identity("", STAMP)[0] == "FAIL")
    # CLI via real Git Bash (drive paths, MSYS_NO_PATHCONV=1)
    tmp = os.path.join(ROOT, "build", "loss1a")
    os.makedirs(tmp, exist_ok=True)
    fpos = os.path.join(tmp, "id_pos.txt")
    fneg = os.path.join(tmp, "id_neg.txt")
    open(fpos, "w", encoding="utf-8", newline="\n").write(pos)
    open(fneg, "w", encoding="utf-8", newline="\n").write(bad3)
    bash = r"C:\Program Files\Git\bin\bash.exe"
    if os.path.isfile(bash):
        script = (
            "export MSYS_NO_PATHCONV=1\n"
            'cd "%s"\n' % ROOT.replace("\\", "/") +
            'WT="$(pwd -W)"\n'
            'H="$WT/scripts/loss1d2_identity_helpers.py"\n'
            'python "$H" "$WT/build/loss1a/id_pos.txt" 0x0c2a6018; echo "pos_rc=$?"\n'
            'python "$H" "$WT/build/loss1a/id_neg.txt" 0x0c2a6018; echo "neg_rc=$?"\n'
        )
        r = subprocess.run([bash, "-c", script], capture_output=True, text=True)
        out = r.stdout.replace("\r", "")
        ck("cli_pos_pass_rc0", "PASS\npos_rc=0" in out)
        ck("cli_neg_fail_rc1", "FAIL reason=build_status_not_match\nneg_rc=1" in out)
    print("loss1d2_identity_helper_tests=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
