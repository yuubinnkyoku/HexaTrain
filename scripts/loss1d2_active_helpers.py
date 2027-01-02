#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Shared pure active-run classifiers for the loss1d-2 runner (used by the
runner AND the offline tests; no device, no ADB).

Strict, fail-closed:
  * pidof: EXACT single frame — a single PIDOF_RC=<n> line (no duplicate or
    conflicting PIDOF_RC lines), no other non-empty lines except when rc=1
    (then zero pid lines) — rc 0 with pids -> ACTIVE; rc 1 with no pids ->
    ABSENT; anything else (duplicate/conflicting rc, pids with rc 1, extra
    text, empty, timeout, ...) -> UNKNOWN.
  * services: anchored `ACTIVITY MANAGER SERVICES` header (line start, exact),
    reject Permission Denial / Error / Exception / Unknown / Unable to /
    Can't find service / timeout / truncation; ServiceRecord{<pkg>/...} or
    packageName=<pkg> -> ACTIVE; recognized header with no such record ->
    CLEAR; anything else -> UNKNOWN.
  * procs: `ps -A -o NAME` list: must contain an exact `init` line and no
    phonelm / hexatrain_hmx / phonelm line; empty/unreadable -> UNKNOWN.
Usage: python loss1d2_active_helpers.py <pidof|services|procs> <file> [pkg]
Exit 0 and print the class on stdout.
"""
import re
import sys

PIDOF_RC_RE = re.compile(r"^PIDOF_RC=(\d+)$")
SERVICES_ERR = re.compile(
    r"(?im)(Permission Denial|^\s*Error\b|Exception|Unknown|Unable to|Can't find service|timeout|timed out|truncat|dump failed)")
SERVICES_HDR = re.compile(r"^ACTIVITY MANAGER SERVICES\b")


def _norm(text):
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _lines(raw):
    text = _norm(raw)
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    return lines


def classify_pidof(raw):
    """Return ACTIVE / ABSENT / UNKNOWN.  Exact single frame only."""
    lines = _lines(raw)
    rcs = []
    pids = []
    for line in lines:
        if line == "":
            continue
        m = PIDOF_RC_RE.match(line)
        if m:
            rcs.append(m.group(1))
            continue
        # only integer pid lists are allowed; anything else is malformed
        if not re.match(r"^[0-9]+(\s+[0-9]+)*$", line.strip()):
            return "UNKNOWN"
        pids.extend(line.split())
    if len(rcs) != 1:
        return "UNKNOWN"  # missing, duplicate or conflicting PIDOF_RC
    rc = rcs[0]
    if rc == "0" and pids:
        return "ACTIVE"
    if rc == "1" and not pids:
        return "ABSENT"
    return "UNKNOWN"


def classify_services(raw, package):
    """Return ACTIVE / CLEAR / UNKNOWN.  Anchored header, reject errors."""
    text = _norm(raw)
    if not text.strip():
        return "UNKNOWN"
    if SERVICES_ERR.search(text):
        return "UNKNOWN"
    lines = _lines(text)
    if not lines or not SERVICES_HDR.match(lines[0]):
        return "UNKNOWN"
    if re.search(r"ServiceRecord\{[^}]*\b" + re.escape(package) + r"/", text) or \
       re.search(r"(?m)^[ \t]*packageName=" + re.escape(package) + r"([ \t]|$)", text):
        return "ACTIVE"
    return "CLEAR"


def classify_procs(raw):
    """Return CLEAR / ACTIVE / UNKNOWN for a ps -A -o NAME listing."""
    lines = [l.strip() for l in _lines(raw) if l.strip() != ""]
    if not lines:
        return "UNKNOWN"
    if "init" not in lines:
        return "UNKNOWN"
    for l in lines:
        if re.search(r"com\.yuubinnkyoku\.phonelm|hexatrain_hmx|phonelm", l):
            return "ACTIVE"
    return "CLEAR"


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    if len(argv) < 2:
        print("usage: loss1d2_active_helpers.py <pidof|services|procs> <file> [pkg]", file=sys.stderr)
        return 2
    kind, path = argv[0], argv[1]
    try:
        raw = open(path, "r", encoding="utf-8", errors="replace").read()
    except OSError:
        print("UNKNOWN")
        return 1
    if kind == "pidof":
        print(classify_pidof(raw))
    elif kind == "services":
        if len(argv) < 3:
            print("UNKNOWN")
            return 2
        print(classify_services(raw, argv[2]))
    elif kind == "procs":
        print(classify_procs(raw))
    else:
        print("UNKNOWN")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
