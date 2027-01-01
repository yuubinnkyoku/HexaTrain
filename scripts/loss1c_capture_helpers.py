#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure host-only decision helpers shared by the loss-1c capture-3 runner and
the offline tests.  No shell, no ADB, no device, no file system access beyond
the input text passed in (the CLI reads the named files only).

The runner invokes this module for every decision so that the production
parsing logic and the tests exercise the exact same functions.
"""
import json
import re
import sys

UUID_RE = re.compile(r"^run-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
TEST_CLASS = "com.yuubinnkyoku.phonelm.Loss1cHeadlessCaptureTest"
TEST_METHOD = "fixedSyntheticQnnHtpBackwardToHvx8WorkerCapture"


def norm(text):
    return text.replace("\r\n", "\n").replace("\r", "\n")


# --- headless status (4096-byte space-padded JSON, no trailing newline) ------
def classify_headless_status(raw):
    """raw: stdout of the run-as sh probe:
        <padded json>
        STATUS_PRESENT
        RUNAS_RC=0
      or STATUS_MISSING / RUNAS_RC=... ; transport errors handled by caller.
    Returns one token: ACTIVE / TERMINAL / UNKNOWN / INVALID_JSON /
    MISSING_STATUS / RUNAS_ERROR.
    """
    text = norm(raw)
    lines = text.split("\n")
    rc = None
    body = []
    marker = None
    for line in lines:
        m = re.match(r"^RUNAS_RC=(\d+)$", line)
        if m and rc is None:
            rc = m.group(1)
            continue
        if line == "STATUS_MISSING" and marker is None:
            marker = "MISSING"
            continue
        if line == "STATUS_PRESENT" and marker is None:
            marker = "PRESENT"
            continue
        body.append(line)
    if rc is None:
        return "RUNAS_ERROR"
    if rc != "0":
        return "RUNAS_ERROR"
    if marker == "MISSING":
        return "MISSING_STATUS"
    if marker != "PRESENT":
        return "INVALID_JSON"
    text_body = "\n".join(body).strip()
    try:
        d = json.loads(text_body)
    except Exception:
        return "INVALID_JSON"
    if not isinstance(d, dict):
        return "INVALID_JSON"
    s = d.get("status")
    if s in ("STARTING", "RUNNING"):
        return "ACTIVE"
    if s in ("PASSED", "FAILED"):
        return "TERMINAL"
    return "UNKNOWN"


# --- pidof ---------------------------------------------------------------
def classify_pidof(raw):
    """raw: 'pidof <pkg>; echo PIDOF_RC=$?' output.
    Returns ACTIVE / ABSENT / UNKNOWN."""
    text = norm(raw)
    rc = None
    pids = []
    for line in text.split("\n"):
        m = re.match(r"^PIDOF_RC=(\d+)$", line)
        if m and rc is None:
            rc = m.group(1)
            continue
        pids.append(line.strip())
    pids = [p for p in pids if p]
    if rc == "0" and pids:
        return "ACTIVE"
    if rc == "1" and not pids:
        return "ABSENT"
    return "UNKNOWN"


# --- pm list packages ----------------------------------------------------
def classify_packages(raw, package):
    """Exact successful `pm list packages` output establishes absence.
    Returns PRESENT / ABSENT / UNKNOWN."""
    text = norm(raw)
    lines = [l for l in text.split("\n") if l.strip() != ""]
    if not lines:
        return "UNKNOWN"
    for l in lines:
        if not re.match(r"^package:[A-Za-z0-9._]+$", l):
            return "UNKNOWN"
    names = {l[len("package:"):] for l in lines}
    if package in names:
        return "PRESENT"
    return "ABSENT"


# --- services ------------------------------------------------------------
_SERVICE_ERR = re.compile(r"(?m)^(Error|Exception|Permission Denial|Unknown)|Unable to|Can't find service|Permission Denial")


def classify_services(raw, package):
    """Require the recognized header and no error text; ACTIVE if a service
    record for the package is present.  Returns CLEAR / ACTIVE / UNKNOWN."""
    text = norm(raw)
    if _SERVICE_ERR.search(text):
        return "UNKNOWN"
    if not re.search(r"(?m)^ACTIVITY MANAGER SERVICES", text):
        return "UNKNOWN"
    if re.search(r"(?m)ServiceRecord\{[^}]*\b" + re.escape(package) + r"/", text) or \
       re.search(r"(?m)^[ \t]*packageName=" + re.escape(package) + r"([ \t]|$)", text):
        return "ACTIVE"
    return "CLEAR"


# --- listings -------------------------------------------------------------
def parse_root_listing(raw, pre):
    """raw: output of run-as sh root probe:
        <ls -1 entries...>
        LIST_RC=0
        RUNAS_RC=0
      or ROOT_MISSING / ROOT_SYMLINK / RUNAS_RC=... .
    For pre: MISSING_ROOT sentinel is accepted (explicit successful missing
    root).  For post: missing root is an error.
    Returns (status, entries) where status is OK / MISSING_ROOT / SYMLINK /
    ERROR / UNSAFE / DUPLICATE."""
    text = norm(raw)
    rc = None
    lrc = None
    sentinel = None
    entries = []
    for line in text.split("\n"):
        m = re.match(r"^RUNAS_RC=(\d+)$", line)
        if m and rc is None:
            rc = m.group(1)
            continue
        m = re.match(r"^LIST_RC=(\d+)$", line)
        if m and lrc is None:
            lrc = m.group(1)
            continue
        if line in ("ROOT_MISSING", "ROOT_SYMLINK", "ROOT_NOT_DIR", "PARENT_INACCESSIBLE") and sentinel is None:
            sentinel = line
            continue
        if line.strip() == "":
            continue
        entries.append(line.strip())
    if rc is None or rc != "0":
        return ("ERROR", [])
    if sentinel == "ROOT_SYMLINK":
        return ("SYMLINK", [])
    if sentinel in ("ROOT_NOT_DIR", "PARENT_INACCESSIBLE"):
        return ("ERROR", [])
    if sentinel == "ROOT_MISSING":
        if pre:
            return ("MISSING_ROOT", [])
        return ("ERROR", [])
    if lrc != "0":
        return ("ERROR", [])
    if len(entries) != len(set(entries)):
        return ("DUPLICATE", [])
    for e in entries:
        if not UUID_RE.match(e):
            return ("UNSAFE", [])
    return ("OK", entries)


def diff_lists(pre_entries, pre_missing_root, post_entries):
    """pre is the pre-body list (empty + missing_root if root absent before).
    Returns ("OK", new_uuid) or (error token, "")."""
    pre = list(pre_entries)
    post = list(post_entries)
    if len(pre) != len(set(pre)) or len(post) != len(set(post)):
        return ("DUPLICATE", "")
    for e in pre + post:
        if not UUID_RE.match(e):
            return ("UNSAFE", "")
    if not pre_missing_root and not set(pre).issubset(set(post)):
        return ("PREVIOUS_NOT_PRESERVED", "")
    new = sorted(set(post) - set(pre))
    if len(new) != 1:
        return ("NEW_COUNT_%d" % len(new), "")
    if not UUID_RE.match(new[0]):
        return ("UNSAFE", "")
    return ("OK", new[0])


def parse_capture_dir_listing(raw):
    """raw: output of run-as sh capture-dir probe:
        total N            (optional ls -l header)
        -rw-r--r-- ... name
        ...
        LIST_RC=0
        RUNAS_RC=0
      or DIR_MISSING / RUNAS_RC=...
    Returns (status, names) with status OK / SYMLINK / UNSAFE / ERROR /
    DUPLICATE / DIR_MISSING."""
    text = norm(raw)
    rc = None
    lrc = None
    missing = False
    names = []
    for line in text.split("\n"):
        m = re.match(r"^RUNAS_RC=(\d+)$", line)
        if m and rc is None:
            rc = m.group(1)
            continue
        m = re.match(r"^LIST_RC=(\d+)$", line)
        if m and lrc is None:
            lrc = m.group(1)
            continue
        if line == "DIR_MISSING":
            missing = True
            continue
        if line == "":
            continue
        if re.match(r"^total\s+[0-9]+$", line):
            continue
        parts = line.split()
        if len(parts) < 2:
            return ("ERROR", [])
        mode = parts[0]
        name = parts[-1]
        if len(mode) < 10 or mode[0] not in "-dl":
            return ("ERROR", [])
        if mode[0] == "l":
            return ("SYMLINK", [])
        if mode[0] != "-":
            return ("ERROR", [])
        if "/" in name or name in (".", "..") or not re.match(r"^[A-Za-z0-9._-]+$", name):
            return ("UNSAFE", [])
        names.append(name)
    if rc is None or rc != "0":
        return ("ERROR", [])
    if missing:
        return ("DIR_MISSING", [])
    if lrc != "0":
        return ("ERROR", [])
    if len(names) != len(set(names)):
        return ("DUPLICATE", [])
    return ("OK", names)


# --- instrumentation completion -------------------------------------------
def check_instrumentation(raw, rc):
    """Anchored line checks on CRLF-normalized `am instrument -w -r` output.
    Any additional status code line (even -1/-3) or final code line fails.
    Returns (ok, counts_dict)."""
    text = norm(raw)
    lines = text.split("\n")
    counts = {
        "class_ok": 0, "class_any": 0, "method_ok": 0, "method_any": 0,
        "status_code_1": 0, "status_code_0": 0, "status_code_other": 0,
        "final_code": 0, "final_code_other": 0, "ok_line": 0,
        "failures": 0, "failed": 0,
    }
    for line in lines:
        # Any occurrence of the class/method/code markers counts as "any"
        # (so an unanchored or prefixed line breaks the exact anchored match).
        if "INSTRUMENTATION_STATUS: class=" in line:
            counts["class_any"] += 1
            if line == "INSTRUMENTATION_STATUS: class=" + TEST_CLASS:
                counts["class_ok"] += 1
        if "INSTRUMENTATION_STATUS: test=" in line:
            counts["method_any"] += 1
            if line == "INSTRUMENTATION_STATUS: test=" + TEST_METHOD:
                counts["method_ok"] += 1
        if "INSTRUMENTATION_STATUS_CODE:" in line:
            if line.startswith("INSTRUMENTATION_STATUS_CODE:"):
                v = line[len("INSTRUMENTATION_STATUS_CODE:"):].strip()
                if v == "1":
                    counts["status_code_1"] += 1
                elif v == "0":
                    counts["status_code_0"] += 1
                else:
                    counts["status_code_other"] += 1
            else:
                counts["status_code_other"] += 1
        if "INSTRUMENTATION_CODE:" in line:
            if line.startswith("INSTRUMENTATION_CODE:"):
                v = line[len("INSTRUMENTATION_CODE:"):].strip()
                if v == "-1":
                    counts["final_code"] += 1
                else:
                    counts["final_code_other"] += 1
            else:
                counts["final_code_other"] += 1
        if line == "OK (1 test)":
            counts["ok_line"] += 1
        if "FAILURES!!!" in line:
            counts["failures"] += 1
        if "INSTRUMENTATION_FAILED" in line:
            counts["failed"] += 1
    ok = (
        rc == 0 and counts["class_ok"] >= 1 and counts["class_ok"] == counts["class_any"] and
        counts["method_ok"] >= 1 and counts["method_ok"] == counts["method_any"] and
        counts["status_code_1"] == 1 and counts["status_code_0"] == 1 and
        counts["status_code_other"] == 0 and counts["final_code"] == 1 and
        counts["final_code_other"] == 0 and counts["ok_line"] == 1 and
        counts["failures"] == 0 and counts["failed"] == 0
    )
    return ok, counts


# --- audit report binding (CRLF-normalized after raw hash check) -----------
def check_audit(text, kind, expected):
    """kind: qnn or hvx.  expected: dict with apk_sha256, test_apk_sha256,
    qairt_build_id.  Returns True if the normalized report has the expected
    exact lines and status=SUCCESS."""
    lines = [l for l in norm(text).split("\n")]
    if "status=SUCCESS" not in lines:
        return False
    if "apk_sha256=" + expected["apk_sha256"] not in lines:
        return False
    if kind == "qnn":
        return "qairt_build_id=" + expected["qairt_build_id"] in lines
    if kind == "hvx":
        return ("test_apk_sha256=" + expected["test_apk_sha256"] in lines and
                "qairt_build_id=" + expected["qairt_build_id"] in lines)
    return False


# --- CLI ------------------------------------------------------------------
def _read(path):
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        return handle.read()


def main(argv):
    if len(argv) < 2:
        print("USAGE")
        return 2
    cmd = argv[1]
    if cmd == "status" and len(argv) == 3:
        print(classify_headless_status(_read(argv[2])))
        return 0
    if cmd == "pidof" and len(argv) == 3:
        print(classify_pidof(_read(argv[2])))
        return 0
    if cmd == "packages" and len(argv) == 4:
        print(classify_packages(_read(argv[2]), argv[3]))
        return 0
    if cmd == "services" and len(argv) == 4:
        print(classify_services(_read(argv[2]), argv[3]))
        return 0
    if cmd == "root" and len(argv) == 4:
        status, entries = parse_root_listing(_read(argv[2]), argv[3] == "pre")
        print(status)
        for e in entries:
            print("ENTRY=" + e)
        return 0
    if cmd == "diff" and len(argv) == 5:
        pre_status, pre = parse_root_listing(_read(argv[2]), True)
        post_status, post = parse_root_listing(_read(argv[3]), False)
        if pre_status not in ("OK", "MISSING_ROOT"):
            print("PRE_" + pre_status)
            return 0
        if post_status != "OK":
            print("POST_" + post_status)
            return 0
        result, value = diff_lists(pre, pre_status == "MISSING_ROOT", post)
        print(result)
        if result == "OK":
            print("UUID=" + value)
        return 0
    if cmd == "capture" and len(argv) == 3:
        status, names = parse_capture_dir_listing(_read(argv[2]))
        print(status)
        for n in names:
            print("FILE=" + n)
        return 0
    if cmd == "instrumentation" and len(argv) == 4:
        ok, counts = check_instrumentation(_read(argv[2]), int(argv[3]))
        print("OK" if ok else "FAIL")
        print(" ".join("%s=%d" % (k, v) for k, v in sorted(counts.items())))
        return 0
    if cmd == "audit" and len(argv) == 5:
        kind = argv[2]
        expected = json.loads(argv[3])
        print("OK" if check_audit(_read(argv[4]), kind, expected) else "FAIL")
        return 0
    print("USAGE")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
