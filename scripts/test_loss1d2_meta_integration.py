#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""PC-only companion test for the production metadata writer integration.

Combines the production metadata line emitted by probe_loss1d2_meta_integration
(with the same case loop observed counts/iterations as the DSP handler) with
the positive report slots/cases and feeds the result through the shared parser.
Also checks that the production metadata alone satisfies the parser's meta
validation (all 1024 words) and that negative mutations fail.
"""
import os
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
    meta_file = os.path.join(base, "loss1d2_meta_integration.txt")
    if not (os.path.isfile(pos) and os.path.isfile(meta_file)):
        print("SKIP meta integration files not present")
        return 0
    meta_line = open(meta_file, encoding="utf-8").read().strip()
    check("meta_line_prefix", meta_line.startswith("loss1d2_meta="))
    vals = meta_line.split("=", 1)[1].split(",")
    check("meta_len_1024", len(vals) == 1024)
    err = P._validate_meta(vals)
    check("production_meta_validates", err is None)
    if err:
        print("meta_err=%s" % err)
    # Replace the meta line of the positive report with the production meta.
    out = []
    for line in open(pos, encoding="utf-8").read().splitlines():
        if line.startswith("loss1d2_meta="):
            out.append(meta_line)
        else:
            out.append(line)
    res, perr = P.parse_text("\n".join(out))
    check("production_report_parses", perr is None)
    check("production_report_label", res is not None and res[1] == "LOSS1D_NS5_WITHIN_PREREG_BAND")
    check("production_report_lengths", res is not None and res[3] == 196608 and res[4] == 1024 and res[5] == 12)
    # Negative: missing iteration in the production meta (offset 14 -> 4).
    m = vals[:]
    blk = 56 + 3 * 80
    m[blk + 14] = "4"
    check("neg_missing_iteration_meta", P._validate_meta(m) is not None)
    # Negative: completed cases 11.
    m = vals[:]
    m[49] = "11"
    check("neg_missing_case_meta", P._validate_meta(m) is not None)
    # Negative: restore match 0.
    m = vals[:]
    m[35] = "0"
    check("neg_restore_fail_meta", P._validate_meta(m) is not None)
    print("loss1d2_meta_integration_tests=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
