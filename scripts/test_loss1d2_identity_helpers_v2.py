#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline tests for the versioned pure strict identity classifier v2
(scripts/loss1d2_identity_helpers_v2.py).

Uses the archived ts-3 identity fixture with ONLY the stamp replaced for the
positive, then mutations: CRLF, appended signed-negative identity_status,
appended standalone build_id_status=MISMATCH, duplicate lines, unknown lines,
missing lines, wrong q/mode/arch/revision, signed negative values, wrong
stamp/status.  Exercises the exact CLI through real Git Bash with
MSYS_NO_PATHCONV=1 (drive paths).  No device, no ADB, no runner invocation."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import loss1d2_identity_helpers_v2 as I2  # noqa: E402

FIXTURE = os.path.join(ROOT, "docs", "evidence", "ts3-body-0x0C2A6016-r43", "identity.txt")
STAMP = "0x0c2a6018"
fails = 0


def ck(name, cond):
    global fails
    print("%s %s" % ("PASS" if cond else "FAIL", name))
    if not cond:
        fails += 1


def main():
    base = open(FIXTURE, encoding="utf-8", errors="replace").read()
    pos = base.replace("0x0c2a6016", STAMP)
    ck("pos_pass", I2.classify_identity(pos, STAMP) == ("PASS", ""))
    ck("pos_crlf_pass", I2.classify_identity(pos.replace("\n", "\r\n"), STAMP) == ("PASS", ""))
    ck("pos_no_trailing_newline", I2.classify_identity(pos.rstrip("\n"), STAMP) == ("PASS", ""))
    # reviewer negatives: appended separate tokens must FAIL
    ck("neg_append_identity_status_neg", I2.classify_identity(pos + "identity_status=-1\n", STAMP)[0] == "FAIL")
    ck("neg_append_build_id_status_mismatch", I2.classify_identity(pos + "build_id_status=MISMATCH\n", STAMP)[0] == "FAIL")
    ck("neg_append_build_id_status_match", I2.classify_identity(pos + "build_id_status=MATCH\n", STAMP)[0] == "FAIL")
    ck("neg_append_dsp_identity_mismatch", I2.classify_identity(pos + "dsp_identity=MISMATCH\n", STAMP)[0] == "FAIL")
    ck("neg_append_identity_ok_fail", I2.classify_identity(pos + "IDENTITY_OK=FAIL\n", STAMP)[0] == "FAIL")
    ck("neg_append_identity_fail", I2.classify_identity(pos + "identity_fail=STATUS\n", STAMP)[0] == "FAIL")
    ck("neg_append_strict_identity_fail", I2.classify_identity(pos + "strict_identity_fail=status\n", STAMP)[0] == "FAIL")
    ck("neg_append_build_unavailable", I2.classify_identity(pos + "BUILD_ID=UNAVAILABLE dsp_build_id=0x0c2a6018 expected_build_id=0x0c2a6018\n", STAMP)[0] == "FAIL")
    ck("neg_append_garbage", I2.classify_identity(pos + "garbage\n", STAMP)[0] == "FAIL")
    # duplicates
    ck("neg_dup_identity_status_line", I2.classify_identity(pos + "identity_status=0 dsp_revision=3 dsp_q=6 dsp_mode=30 dsp_arch=81\n", STAMP)[0] == "FAIL")
    ck("neg_dup_identity_ok", I2.classify_identity(pos + "IDENTITY_OK=PASS\n", STAMP)[0] == "FAIL")
    ck("neg_dup_build_line", I2.classify_identity(pos + "build_id=0x0c2a6018 dsp_build_id=0x0c2a6018 build_id_status=MATCH\n", STAMP)[0] == "FAIL")
    # missing lines
    for prefix in ("capability_status=", "unsigned_pd_status=", "open_status=", "identity_status=",
                   "identity_meta=", "build_id=", "dsp_identity=", "close_status=", "RPC_OK=",
                   "IDENTITY_OK=", "HMX_EXECUTED=", "RESOURCE_CLEANUP_OK=", "exit_code="):
        mutated = "\n".join(l for l in pos.splitlines() if not l.startswith(prefix)) + "\n"
        ck("neg_missing_" + prefix.split("=")[0], I2.classify_identity(mutated, STAMP)[0] == "FAIL")
    # signed negative / wrong values
    ck("neg_signed_negative_identity_status", I2.classify_identity(pos.replace("identity_status=0 ", "identity_status=-1 "), STAMP)[0] == "FAIL")
    ck("neg_wrong_q", I2.classify_identity(pos.replace("dsp_q=6", "dsp_q=7"), STAMP)[0] == "FAIL")
    ck("neg_wrong_mode", I2.classify_identity(pos.replace("dsp_mode=30", "dsp_mode=56"), STAMP)[0] == "FAIL")
    ck("neg_wrong_arch", I2.classify_identity(pos.replace("dsp_arch=81", "dsp_arch=80"), STAMP)[0] == "FAIL")
    ck("neg_wrong_revision", I2.classify_identity(pos.replace("dsp_revision=3", "dsp_revision=4"), STAMP)[0] == "FAIL")
    ck("neg_wrong_meta", I2.classify_identity(pos.replace("identity_meta=0x484d5831", "identity_meta=0x484d5832"), STAMP)[0] == "FAIL")
    ck("neg_wrong_close_status", I2.classify_identity(pos.replace("close_status=0\nRPC_OK", "close_status=1\nRPC_OK"), STAMP)[0] == "FAIL")
    ck("neg_wrong_rpc_status", I2.classify_identity(pos.replace("rpc_status=0 dsp_status=OK", "rpc_status=14003 dsp_status=VTCM"), STAMP)[0] == "FAIL")
    ck("neg_wrong_exit_code", I2.classify_identity(pos.replace("exit_code=0 ", "exit_code=9 "), STAMP)[0] == "FAIL")
    ck("neg_wrong_stamp", I2.classify_identity(pos.replace("dsp_build_id=0x0c2a6018", "dsp_build_id=0x0c2a6017"), STAMP)[0] == "FAIL")
    ck("neg_wrong_status", I2.classify_identity(pos.replace("build_id_status=MATCH", "build_id_status=MISMATCH"), STAMP)[0] == "FAIL")
    ck("neg_wrong_dsp_identity", I2.classify_identity(pos.replace("dsp_identity=MATCH", "dsp_identity=MISMATCH"), STAMP)[0] == "FAIL")
    ck("neg_wrong_identity_ok", I2.classify_identity(pos.replace("IDENTITY_OK=PASS", "IDENTITY_OK=FAIL"), STAMP)[0] == "FAIL")
    ck("neg_empty_line", I2.classify_identity(pos.replace("dsp_identity=MATCH", "dsp_identity=MATCH\n"), STAMP)[0] == "FAIL")
    ck("neg_empty", I2.classify_identity("", STAMP)[0] == "FAIL")
    ck("neg_wrong_stamp_arg", I2.classify_identity(pos, "0x0c2a6016")[0] == "FAIL")
    ck("neg_bad_expected", I2.classify_identity(pos, "xyz")[0] == "FAIL")
    # CLI via real Git Bash
    tmp = os.path.join(ROOT, "build", "loss1a")
    os.makedirs(tmp, exist_ok=True)
    fpos = os.path.join(tmp, "id2_pos.txt")
    fneg = os.path.join(tmp, "id2_neg.txt")
    open(fpos, "w", encoding="utf-8", newline="\n").write(pos)
    open(fneg, "w", encoding="utf-8", newline="\n").write(pos + "identity_status=-1\n")
    bash = r"C:\Program Files\Git\bin\bash.exe"
    if os.path.isfile(bash):
        script = (
            "export MSYS_NO_PATHCONV=1\n"
            'cd "%s"\n' % ROOT.replace("\\", "/") +
            'WT="$(pwd -W)"\n'
            'H="$WT/scripts/loss1d2_identity_helpers_v2.py"\n'
            'python "$H" "$WT/build/loss1a/id2_pos.txt" 0x0c2a6018; echo "pos_rc=$?"\n'
            'python "$H" "$WT/build/loss1a/id2_neg.txt" 0x0c2a6018; echo "neg_rc=$?"\n'
        )
        r = subprocess.run([bash, "-c", script], capture_output=True, text=True)
        out = r.stdout.replace("\r", "")
        ck("cli_pos_pass_rc0", "PASS\npos_rc=0" in out)
        ck("cli_neg_unknown_line_rc1", "FAIL reason=unknown_line\nneg_rc=1" in out)
    print("loss1d2_identity_helper_v2_tests=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
