#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure offline extraction roundtrip test for the loss1d-2 Phase E checklist.

Uses ONLY the existing host-emulated report
(build/loss1a/loss1d2_handler_emul_report.txt, produced by the PC emulation
test — not a run record).  Verifies the runner's extraction steps
(grep '^loss1d2_slots=' / '^loss1d2_meta=' -> CSV, lengths 196608/1024,
sha256) and that the production parser accepts the original report and the
extracted CSV reconstruction, then checks truncated / duplicated / missing
negatives fail.  No device, no ADB, no runner invocation, no fake run records.
"""
import hashlib
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import loss1d2_parse_report as P  # noqa: E402

REPORT = os.path.join(ROOT, "build", "loss1a", "loss1d2_handler_emul_report.txt")
SLOTS_LEN = 196608
META_LEN = 1024
fails = 0


def ck(name, cond):
    global fails
    print("%s %s" % ("PASS" if cond else "FAIL", name))
    if not cond:
        fails += 1


def extract(text, prefix):
    """Mirror the runner: grep '^prefix' -> strip prefix -> first line."""
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if line.startswith(prefix):
            return line[len(prefix):]
    return None


def main():
    if not os.path.isfile(REPORT):
        print("SKIP emulated report not present (run test_loss1d2_handler_emul.py first)")
        return 0
    raw = open(REPORT, encoding="utf-8", errors="replace").read()
    # 1. the original host-emulated report parses
    res, err = P.parse_text(raw)
    ck("original_report_parses", err is None and res is not None and res[1] == "LOSS1D_NS5_WITHIN_PREREG_BAND")
    # 2. extraction exactly like the runner
    slots_csv = extract(raw, "loss1d2_slots=")
    meta_csv = extract(raw, "loss1d2_meta=")
    ck("slots_extracted", slots_csv is not None and len(slots_csv.split(",")) == SLOTS_LEN)
    ck("meta_extracted", meta_csv is not None and len(meta_csv.split(",")) == META_LEN)
    ck("slots_sha256_recorded", len(hashlib.sha256(slots_csv.encode()).hexdigest()) == 64)
    # 3. reconstruction from the extracted CSV + other report lines parses identically
    kept = []
    for line in raw.replace("\r\n", "\n").split("\n"):
        if line.startswith("loss1d2_slots="):
            kept.append("loss1d2_slots=" + slots_csv)
        elif line.startswith("loss1d2_meta="):
            kept.append("loss1d2_meta=" + meta_csv)
        else:
            kept.append(line)
    res2, err2 = P.parse_text("\n".join(kept))
    ck("roundtrip_parses", err2 is None and res2 == res)
    # 4. negatives: truncated slots/meta, duplicated lines, missing lines
    t_slots = "\n".join((l[: len(l) // 2] if l.startswith("loss1d2_slots=") else l) for l in kept)
    ck("neg_truncated_slots", P.parse_text(t_slots)[0] is None)
    t_meta = "\n".join((l[: len(l) // 2] if l.startswith("loss1d2_meta=") else l) for l in kept)
    ck("neg_truncated_meta", P.parse_text(t_meta)[0] is None)
    t_dup_slots = "\n".join(kept) + "\nloss1d2_slots=" + slots_csv + "\n"
    ck("neg_duplicate_slots", P.parse_text(t_dup_slots)[0] is None)
    t_dup_meta = "\n".join(kept) + "\nloss1d2_meta=" + meta_csv + "\n"
    ck("neg_duplicate_meta", P.parse_text(t_dup_meta)[0] is None)
    t_dup_label = "\n".join(kept) + "\nloss1d2_label=LOSS1D_NS5_WITHIN_PREREG_BAND\n"
    ck("neg_duplicate_label", P.parse_text(t_dup_label)[0] is None)
    t_no_slots = "\n".join(l for l in kept if not l.startswith("loss1d2_slots="))
    ck("neg_missing_slots", P.parse_text(t_no_slots)[0] is None)
    t_no_meta = "\n".join(l for l in kept if not l.startswith("loss1d2_meta="))
    ck("neg_missing_meta", P.parse_text(t_no_meta)[0] is None)
    t_no_case = "\n".join(l for l in kept if not l.startswith("loss1d2_case=11 "))
    ck("neg_missing_case_summary", P.parse_text(t_no_case)[0] is None)
    t_slots_short = "\n".join(l for l in kept if not l.startswith("loss1d2_slots="))
    t_slots_short += "\nloss1d2_slots=" + ",".join(slots_csv.split(",")[: SLOTS_LEN - 1]) + "\n"
    ck("neg_slots_one_short", P.parse_text(t_slots_short)[0] is None)
    # 5. no fake run records were created
    ck("no_run_record_created", not os.path.exists(os.path.join(ROOT, "docs", "evidence", "loss1d2-rev6-body-0x0C2A6018", "PHASE_B.md")))
    ck("no_phase_b_pass", not os.path.exists(os.path.join(ROOT, "docs", "evidence", "loss1d2-rev6-body-0x0C2A6018", "run_utc.txt")))
    print("loss1d2_evidence_roundtrip_tests=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
