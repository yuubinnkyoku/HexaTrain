#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline tests for the loss1d-2 pure report parser (used by runner AND tests).

Feeds the ACTUAL C report stdout files (produced by probe_loss1d2_report_parse,
ignored private) through the parser: positive (WITHIN_PREREG_BAND), out-of-band,
contract-failed; then malformed negatives (duplicate label, label/verdict
mismatch, wrong slots length, wrong meta length, missing case, unknown
loss1d2_ line).  PC-only; no device, no runner execution.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import loss1d2_parse_report as P  # noqa: E402

fails = 0


def check(name, cond):
    global fails
    print("%s %s" % ("PASS" if cond else "FAIL", name))
    if not cond:
        fails += 1


def main():
    base = os.path.join(ROOT, "build", "loss1a")
    pos = os.path.join(base, "loss1d2_report_pos.txt")
    oob = os.path.join(base, "loss1d2_report_negoob.txt")
    fail = os.path.join(base, "loss1d2_report_neg48.txt")
    if not (os.path.isfile(pos) and os.path.isfile(oob) and os.path.isfile(fail)):
        print("SKIP actual C report files not present (run probe_loss1d2_report_parse first)")
        return 0
    text_pos = open(pos, encoding="utf-8", errors="replace").read()
    text_oob = open(oob, encoding="utf-8", errors="replace").read()
    text_fail = open(fail, encoding="utf-8", errors="replace").read()
    res, err = P.parse_text(text_pos)
    check("pos_parses", err is None)
    check("pos_contract_pass", res is not None and res[0] == "PASS")
    check("pos_label_within", res is not None and res[1] == "LOSS1D_NS5_WITHIN_PREREG_BAND")
    check("pos_lengths", res is not None and res[3] == 196608 and res[4] == 1024 and res[5] == 12)
    res, err = P.parse_text(text_oob)
    check("oob_parses", err is None and res is not None and res[1] == "LOSS1D_NS5_OUT_OF_SET" and res[0] == "PASS")
    res, err = P.parse_text(text_fail)
    check("fail_parses", err is None and res is not None and res[1] == "LOSS1D_NS5_CONTRACT_FAILED" and res[0] == "FAIL")
    # malformed negatives
    def neg(name, text, want):
        _, e = P.parse_text(text)
        check(name, e is not None and want in (e or ""))
    lines = text_pos.splitlines()
    neg("neg_duplicate_label", "\n".join(lines + ["loss1d2_label=LOSS1D_NS5_OUT_OF_SET"]), "label_verdict_count")
    neg("neg_label_verdict_mismatch", text_pos.replace("loss1d2_verdict=LOSS1D_NS5_WITHIN_PREREG_BAND", "loss1d2_verdict=LOSS1D_NS5_OUT_OF_SET"), "label_verdict_mismatch")
    neg("neg_wrong_slots_len", text_pos.replace("loss1d2_slots=", "loss1d2_slots=1,", 1), "slots_length")
    neg("neg_wrong_meta_len", text_pos.replace("loss1d2_meta=", "loss1d2_meta=1,", 1), "meta_length")
    neg("neg_missing_case", "\n".join(l for l in lines if not l.startswith("loss1d2_case=11 ")), "case_summaries")
    neg("neg_unknown_line", text_pos + "\nloss1d2_unknown=1\n", "unknown_loss1d2_line")
    neg("neg_pass_bad_label", text_pos.replace("loss1d2_label=LOSS1D_NS5_WITHIN_PREREG_BAND", "loss1d2_label=WHATEVER").replace("loss1d2_verdict=LOSS1D_NS5_WITHIN_PREREG_BAND", "loss1d2_verdict=WHATEVER"), "pass_with_bad_label")
    # CLI exit codes
    rc = subprocess.run([sys.executable, os.path.join(HERE, "loss1d2_parse_report.py"), pos], capture_output=True, text=True)
    check("cli_pos_rc0", rc.returncode == 0 and "contract=PASS" in rc.stdout)
    bad = os.path.join(base, "loss1d2_report_malformed.txt")
    open(bad, "w", encoding="utf-8").write("\n".join(lines[:5]) + "\n")
    rc = subprocess.run([sys.executable, os.path.join(HERE, "loss1d2_parse_report.py"), bad], capture_output=True, text=True)
    check("cli_malformed_rc1", rc.returncode == 1 and "malformed=" in rc.stdout)
    print("loss1d2_parse_report_tests=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
