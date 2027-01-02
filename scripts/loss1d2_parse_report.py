#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure exact parser for the loss1d-2 body report (used by the runner AND the
offline tests).

Reads the body stdout file and enforces:
  * exactly one `loss1d2_contract=PASS` or `loss1d2_contract=FAIL` line
  * exactly one `loss1d2_label=<L>` and one `loss1d2_verdict=<V>` line with L == V
  * contract=PASS requires L in {LOSS1D_NS5_WITHIN_PREREG_BAND, LOSS1D_NS5_OUT_OF_SET}
    and contract=FAIL requires L == LOSS1D_NS5_CONTRACT_FAILED
  * exactly one `loss1d2_slots=` line with 196608 comma-separated ints
  * exactly one `loss1d2_meta=` line with 1024 comma-separated ints
  * exactly 12 `loss1d2_case=<k> rel_l2=<v> pred=<p> in_band=<b>` lines with k=0..11
  * any other `loss1d2_*` line is malformed
Exit 0 and print `contract=<PASS|FAIL> label=<L> verdict=<V> slots=<n> meta=<n> cases=<n>`
on success; exit 1 with `malformed=<reason>` otherwise.
"""
import re
import sys

SLOTS_LEN = 196608
META_LEN = 1024
N_CASES = 12
PASS_LABELS = ("LOSS1D_NS5_WITHIN_PREREG_BAND", "LOSS1D_NS5_OUT_OF_SET")
FAIL_LABEL = "LOSS1D_NS5_CONTRACT_FAILED"
CASE_RE = re.compile(r"^loss1d2_case=(\d+) rel_l2=(\S+) pred=(\S+) in_band=([01])$")


def parse_text(text):
    contract = []
    label = []
    verdict = []
    slots = []
    meta = []
    cases = {}
    malformed = None
    for line in text.splitlines():
        line = line.rstrip("\r")
        if not line.startswith("loss1d2_"):
            continue
        if line in ("loss1d2_contract=PASS", "loss1d2_contract=FAIL"):
            contract.append(line.split("=", 1)[1])
        elif line.startswith("loss1d2_label="):
            label.append(line.split("=", 1)[1])
        elif line.startswith("loss1d2_verdict="):
            verdict.append(line.split("=", 1)[1])
        elif line.startswith("loss1d2_slots="):
            vals = line.split("=", 1)[1].split(",")
            slots.append(vals)
        elif line.startswith("loss1d2_meta="):
            vals = line.split("=", 1)[1].split(",")
            meta.append(vals)
        elif line.startswith("loss1d2_case="):
            m = CASE_RE.match(line)
            if not m:
                malformed = "bad_case_line"
                continue
            k = int(m.group(1))
            if k in cases:
                malformed = "duplicate_case"
            cases[k] = (m.group(2), m.group(3), m.group(4))
        elif line.startswith("loss1d2_contract_detail="):
            pass
        else:
            malformed = "unknown_loss1d2_line"
    if malformed:
        return None, malformed
    if len(contract) != 1:
        return None, "contract_count=%d" % len(contract)
    if len(label) != 1 or len(verdict) != 1:
        return None, "label_verdict_count"
    if label[0] != verdict[0]:
        return None, "label_verdict_mismatch"
    if contract[0] == "PASS":
        if label[0] not in PASS_LABELS:
            return None, "pass_with_bad_label"
    else:
        if label[0] != FAIL_LABEL:
            return None, "fail_with_bad_label"
    if contract[0] == "FAIL":
        # A contract-failed report has no slots/meta/case summaries.
        if slots or meta or cases:
            return None, "fail_with_numeric_lines"
        return (contract[0], label[0], verdict[0], 0, 0, 0), None
    if len(slots) != 1 or len(slots[0]) != SLOTS_LEN:
        return None, "slots_length"
    if len(meta) != 1 or len(meta[0]) != META_LEN:
        return None, "meta_length"
    for arr in (slots[0], meta[0]):
        for v in arr:
            try:
                int(v)
            except ValueError:
                return None, "non_integer_slot"
    if sorted(cases.keys()) != list(range(N_CASES)):
        return None, "case_summaries"
    return (contract[0], label[0], verdict[0], len(slots[0]), len(meta[0]), len(cases)), None


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    if len(argv) != 1:
        print("usage: loss1d2_parse_report.py <body-stdout-file>", file=sys.stderr)
        return 2
    try:
        text = open(argv[0], "r", encoding="utf-8", errors="replace").read()
    except OSError:
        print("malformed=unreadable")
        return 1
    res, err = parse_text(text)
    if err:
        print("malformed=%s" % err)
        return 1
    contract, label, verdict, sl, ml, nc = res
    print("contract=%s label=%s verdict=%s slots=%d meta=%d cases=%d" % (contract, label, verdict, sl, ml, nc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
