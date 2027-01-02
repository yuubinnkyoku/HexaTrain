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
import re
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
    # Reviewer negative: PASS WITHIN with nan/bogus/zeros must be rejected.
    t = text_pos
    lines = t.splitlines()
    bad_lines = []
    for l in lines:
        if l.startswith("loss1d2_case="):
            bad_lines.append("loss1d2_case=%s rel_l2=nan pred=bogus in_band=0" % l.split("=")[1].split(" ")[0])
        elif l.startswith("loss1d2_slots="):
            bad_lines.append("loss1d2_slots=" + ",".join(["0"] * 196608))
        elif l.startswith("loss1d2_meta="):
            bad_lines.append("loss1d2_meta=" + ",".join(["0"] * 1024))
        else:
            bad_lines.append(l)
    res, err = P.parse_text("\n".join(bad_lines))
    check("neg_nan_bogus_zeros_rejected", res is None)

    def mutate_slots(text, fn):
        out = []
        for l in text.splitlines():
            if l.startswith("loss1d2_slots="):
                v = l.split("=", 1)[1].split(",")
                fn(v)
                out.append("loss1d2_slots=" + ",".join(v))
            else:
                out.append(l)
        return "\n".join(out)

    def mutate_meta(text, fn):
        out = []
        for l in text.splitlines():
            if l.startswith("loss1d2_meta="):
                v = l.split("=", 1)[1].split(",")
                fn(v)
                out.append("loss1d2_meta=" + ",".join(v))
            else:
                out.append(l)
        return "\n".join(out)

    # half NaN/Inf in slots rejected
    check("neg_slots_half_nan", P.parse_text(mutate_slots(t, lambda v: v.__setitem__(0, "31744")))[0] is None)
    check("neg_slots_half_nan2", P.parse_text(mutate_slots(t, lambda v: v.__setitem__(0, "31745")))[0] is None)

    def set_pristine(v):
        for i in range(64 * 64):
            v[i] = str(P.SENTINELS[i & 3])

    check("neg_slots_active_pristine", P.parse_text(mutate_slots(t, set_pristine))[0] is None)
    check("neg_slots_dirty_padding", P.parse_text(mutate_slots(t, lambda v: v.__setitem__(64 * 64 + 1, "1234")))[0] is None)
    # pred mismatch rejected
    t_pred = re.sub(r"loss1d2_case=0 rel_l2=(\S+) pred=(\S+)", r"loss1d2_case=0 rel_l2=\1 pred=1.0", t, count=1)
    check("neg_pred_frozen_mismatch", P.parse_text(t_pred)[0] is None)
    # in_band mismatch rejected
    t_band = re.sub(r"loss1d2_case=0 rel_l2=(\S+) pred=(\S+) in_band=1", r"loss1d2_case=0 rel_l2=\1 pred=\2 in_band=0", t, count=1)
    check("neg_in_band_mismatch", P.parse_text(t_band)[0] is None)
    # terminal mismatch rejected (WITHIN -> OUT_OF_SET)
    t_term = t.replace("loss1d2_label=LOSS1D_NS5_WITHIN_PREREG_BAND", "loss1d2_label=LOSS1D_NS5_OUT_OF_SET").replace("loss1d2_verdict=LOSS1D_NS5_WITHIN_PREREG_BAND", "loss1d2_verdict=LOSS1D_NS5_OUT_OF_SET")
    check("neg_terminal_recomputed_mismatch", P.parse_text(t_term)[0] is None)
    # meta header mutation rejected
    check("neg_meta_schema", P.parse_text(mutate_meta(t, lambda v: v.__setitem__(11, "0")))[0] is None)
    check("neg_meta_spare", P.parse_text(mutate_meta(t, lambda v: v.__setitem__(50, "1")))[0] is None)
    check("neg_meta_case_iters_14", P.parse_text(mutate_meta(t, lambda v: v.__setitem__(56 + 14, "1")))[0] is None)
    check("neg_meta_case_spare_15", P.parse_text(mutate_meta(t, lambda v: v.__setitem__(56 + 15, "1")))[0] is None)
    check("neg_meta_completed_cases_49", P.parse_text(mutate_meta(t, lambda v: v.__setitem__(49, "11")))[0] is None)
    check("neg_meta_completed_iters_39", P.parse_text(mutate_meta(t, lambda v: v.__setitem__(39, "12")))[0] is None)
    check("neg_meta_case_spare_15", P.parse_text(mutate_meta(t, lambda v: v.__setitem__(56 + 15, "1")))[0] is None)
    check("neg_meta_case_base_48_overlap", P.parse_text(mutate_meta(t, lambda v: v.__setitem__(48, "800")))[0] is None)
    print("loss1d2_parse_report_tests=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
