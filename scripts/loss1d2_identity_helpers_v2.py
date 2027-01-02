#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Versioned shared pure strict identity classifier (v2) for the loss1d-2
runner (used by the runner AND the offline tests; no device, no ADB).

Explicit allowlist of the ACTUAL host mode-30 identity stdout lines (from
probe_host.c: capability/open/pd status, identity_status/identity_meta,
build_id line, dsp_identity, close_status, print_verdicts, exit_code).
Every allowlisted line must appear EXACTLY once with the expected values
(stamp from argv, q=6, mode=30, arch=81, revision=3); any other line,
duplicate, missing line, signed-negative or standalone status token,
contradictory build/identity token -> FAIL (reason).  CRLF normalized.
Exit 0 and print PASS on success.
Usage: python loss1d2_identity_helpers_v2.py <identity.txt> <expected_stamp_hex>
"""
import re
import sys

LEGEND = ("0=verdict pass+cleanup ok; 8=cleanup/verdict failure after execution; "
          "9=identity fail; 7=rpcmem; 6=open; 5=uri; 4=pd; 3=arch; 2=args")


def expected_lines(expected_hex):
    """Return the exact list of lines a successful mode-30 identity run emits."""
    exp = expected_hex.lower().replace("0x", "")
    if not re.match(r"^[0-9a-f]{8}$", exp):
        return None
    return [
        "capability_status=0 raw_arch=0x8081",
        "unsigned_pd_status=0",
        "open_status=0",
        "identity_status=0 dsp_revision=3 dsp_q=6 dsp_mode=30 dsp_arch=81",
        "identity_meta=0x484d5831 arch=81 hmx_executed=0 trials=0",
        "build_id=0x%s dsp_build_id=0x%s build_id_status=MATCH" % (exp, exp),
        "dsp_identity=MATCH",
        "close_status=0",
        "RPC_OK=PASS rpc_status=0 dsp_status=OK",
        "IDENTITY_OK=PASS",
        "HMX_EXECUTED=N/A reason=identity_mode",
        "RESOURCE_CLEANUP_OK=PASS close_status=0 dsp_status=OK",
        "OBSERVED_REGRESSION_MATCH=NOT_APPLICABLE",
        "MATH_ORACLE_MATCH=NOT_APPLICABLE",
        "DYNAMIC_FEEDBACK_CONFIRMED=NOT_CONFIRMED",
        "exit_code=0 exit_code_description=verdict pass+cleanup ok | legend: " + LEGEND,
    ]


def classify_identity(raw, expected_hex):
    """Return ('PASS', '') or ('FAIL', reason)."""
    exp = expected_lines(expected_hex)
    if exp is None:
        return ("FAIL", "bad_expected_stamp")
    text = raw.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    # reject empty lines in the middle and any non-allowlisted line
    if any(l == "" for l in lines):
        return ("FAIL", "empty_line")
    exp_set = set(exp)
    seen = set()
    for line in lines:
        if line not in exp_set:
            return ("FAIL", "unknown_line")
        if line in seen:
            return ("FAIL", "duplicate_line")
        seen.add(line)
    if seen != exp_set:
        return ("FAIL", "missing_line")
    return ("PASS", "")


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    if len(argv) != 2:
        print("usage: loss1d2_identity_helpers_v2.py <identity.txt> <expected_stamp_hex>", file=sys.stderr)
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
