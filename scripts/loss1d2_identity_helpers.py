#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Shared pure strict identity classifier for the loss1d-2 runner (used by the
runner AND the offline tests; no device, no ADB).

Verifies the complete mode-30 identity stdout (CRLF normalized):
  * exactly one complete build line:
      build_id=0x<expected> dsp_build_id=0x<expected> build_id_status=MATCH
    with BOTH values equal to the expected stamp (lowercase %08x) and status
    exactly MATCH;
  * exactly one `dsp_identity=MATCH`;
  * exactly one `IDENTITY_OK=PASS`;
  * exactly one `identity_status=0 ...` line;
  * reject absent / duplicate / contradictory lines, `IDENTITY_OK=FAIL`,
    `dsp_identity=MISMATCH`, `identity_fail=`, `strict_identity_fail=`,
    `BUILD_ID=UNAVAILABLE`, wrong stamps or statuses.
Returns PASS or a short reason string (REASON=...).  Exit 0 on PASS.
Usage: python loss1d2_identity_helpers.py <identity.txt> <expected_stamp_hex>
"""
import re
import sys

BUILD_LINE_RE = re.compile(
    r"^build_id=0x([0-9a-fA-F]{8}) dsp_build_id=0x([0-9a-fA-F]{8}) build_id_status=([A-Z_]+)$")
IDENTITY_STATUS_RE = re.compile(r"^identity_status=([0-9]+)( .*)?$")
REJECT_RE = re.compile(
    r"^(identity_fail=|strict_identity_fail=|BUILD_ID=UNAVAILABLE|IDENTITY_OK=FAIL|dsp_identity=MISMATCH)")


def classify_identity(raw, expected_hex):
    """Return ('PASS', '') or ('FAIL', reason)."""
    exp = expected_hex.lower().replace("0x", "")
    if not re.match(r"^[0-9a-f]{8}$", exp):
        return ("FAIL", "bad_expected_stamp")
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    build_lines = []
    dsp_identity = []
    identity_ok = []
    identity_status = []
    for line in lines:
        if line == "":
            continue
        if REJECT_RE.match(line):
            return ("FAIL", "reject_line")
        m = BUILD_LINE_RE.match(line)
        if m:
            build_lines.append(m.groups())
            continue
        if line.startswith("build_id=") or line.startswith("BUILD_ID=") or line.startswith("dsp_build_id="):
            # malformed / alternative build line -> reject
            return ("FAIL", "malformed_build_line")
        if line.startswith("dsp_identity="):
            dsp_identity.append(line[len("dsp_identity="):])
            continue
        if line.startswith("IDENTITY_OK="):
            identity_ok.append(line[len("IDENTITY_OK="):])
            continue
        m = IDENTITY_STATUS_RE.match(line)
        if m:
            identity_status.append(m.group(1))
            continue
    if len(build_lines) != 1:
        return ("FAIL", "build_line_count")
    bid, dsp_bid, status = build_lines[0]
    if bid.lower() != exp or dsp_bid.lower() != exp:
        return ("FAIL", "build_stamp_mismatch")
    if status != "MATCH":
        return ("FAIL", "build_status_not_match")
    if len(dsp_identity) != 1 or dsp_identity[0] != "MATCH":
        return ("FAIL", "dsp_identity")
    if len(identity_ok) != 1 or identity_ok[0] != "PASS":
        return ("FAIL", "identity_ok")
    if len(identity_status) != 1 or identity_status[0] != "0":
        return ("FAIL", "identity_status")
    return ("PASS", "")


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    if len(argv) != 2:
        print("usage: loss1d2_identity_helpers.py <identity.txt> <expected_stamp_hex>", file=sys.stderr)
        return 2
    try:
        raw = open(argv[0], "r", encoding="utf-8", errors="replace").read()
    except OSError:
        print("FAIL reason=unreadable")
        return 1
    verdict, reason = classify_identity(raw, argv[1])
    if verdict == "PASS":
        print("PASS")
        return 0
    print("FAIL reason=%s" % reason)
    return 1


if __name__ == "__main__":
    sys.exit(main())
