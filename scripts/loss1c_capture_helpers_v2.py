#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure host-only decision helpers (version 2) shared by the loss-1c capture-4
runner and the offline tests.  No shell, no ADB, no device; the CLI reads only
the named input files.

Frames are exact:
  status:  PRESENT  = <padded json line>\nSTATUS_PRESENT\nCAT_RC=0\nRUNAS_RC=0
           MISSING  = STATUS_MISSING\nRUNAS_RC=0            (exactly two lines)
           other sentinels = <SENTINEL>\nRUNAS_RC=0        (exactly two lines)
  root:    LIST     = <entries...>\nLIST_RC=0\nRUNAS_RC=0
           MISSING  = ROOT_MISSING\nRUNAS_RC=0  or (pre only) PARENT_MISSING\nRUNAS_RC=0
           other sentinels = <SENTINEL>\nRUNAS_RC=0
  capture: LIST     = [total N\n] <ls -l lines...>\nLIST_RC=0\nRUNAS_RC=0
           sentinels = <SENTINEL>\nRUNAS_RC=0
Any extra line, any LIST_RC/CAT_RC on a sentinel frame, or any stderr text
makes the frame invalid (never "missing").
"""
import json
import re
import sys

UUID_RE = re.compile(r"^run-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
TEST_CLASS = "com.yuubinnkyoku.phonelm.Loss1cHeadlessCaptureTest"
TEST_METHOD = "fixedSyntheticQnnHtpBackwardToHvx8WorkerCapture"

STATUS_SENTINELS = ("STATUS_MISSING", "STATUS_SYMLINK", "STATUS_NOT_REGULAR",
                    "PARENT_MISSING", "PARENT_INACCESSIBLE", "CWD_INACCESSIBLE")
ROOT_SENTINELS = ("ROOT_MISSING", "ROOT_SYMLINK", "ROOT_NOT_DIR", "PARENT_MISSING",
                  "PARENT_INACCESSIBLE", "CWD_INACCESSIBLE")
CAPTURE_SENTINELS = ("DIR_MISSING", "DIR_SYMLINK", "DIR_NOT_DIR", "PARENT_INACCESSIBLE",
                     "CWD_INACCESSIBLE")


def norm(text):
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _lines(raw):
    """Normalize and split; drop a single trailing empty element produced by a
    final newline.  Other empty lines are preserved (and make frames invalid)."""
    text = norm(raw)
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    return lines


def _rc_frame(lines, allowed_sentinels):
    """Classify a two-line sentinel frame.
    Returns (kind, value):
      ("SENTINEL", <sentinel>) if lines == [sentinel, RUNAS_RC=0]
      ("RUNAS_ERROR", "") if lines == [sentinel, RUNAS_RC=<nonzero>] or
                          [sentinel] only
      ("INVALID", "") otherwise (extra lines, LIST_RC/CAT_RC, stderr, ...)."""
    if len(lines) == 2 and lines[0] in allowed_sentinels and lines[1] == "RUNAS_RC=0":
        return ("SENTINEL", lines[0])
    if len(lines) == 2 and lines[0] in allowed_sentinels and re.match(r"^RUNAS_RC=[0-9]+$", lines[1]):
        return ("RUNAS_ERROR", "")
    if len(lines) == 1 and lines[0] in allowed_sentinels:
        return ("RUNAS_ERROR", "")
    return ("INVALID", "")


# --- headless status -------------------------------------------------------
def classify_headless_status(raw):
    """Returns ACTIVE / TERMINAL / UNKNOWN / INVALID_JSON / MISSING_STATUS /
    PARENT_MISSING / RUNAS_ERROR / ERROR."""
    lines = _lines(raw)
    if (len(lines) >= 4 and lines[-1] == "RUNAS_RC=0" and
            lines[-3] == "STATUS_PRESENT" and re.match(r"^CAT_RC=[0-9]+$", lines[-2])):
        # PRESENT frame: <padded json line> STATUS_PRESENT CAT_RC=0 RUNAS_RC=0
        cat_rc = lines[-2][len("CAT_RC="):]
        body_lines = lines[:-3]
        if cat_rc != "0":
            return "RUNAS_ERROR"
        if len(body_lines) != 1:
            return "INVALID_JSON"
        try:
            d = json.loads(body_lines[0].strip())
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
    kind, value = _rc_frame(lines, STATUS_SENTINELS)
    if kind == "SENTINEL":
        if value == "STATUS_MISSING":
            return "MISSING_STATUS"
        if value == "PARENT_MISSING":
            return "PARENT_MISSING"
        return "ERROR"
    if kind == "RUNAS_ERROR":
        return "RUNAS_ERROR"
    # Any other frame (stderr text, LIST_RC, extra lines, sentinel in a
    # non-exact frame, ...) is an error.
    return "ERROR"


# --- pidof -----------------------------------------------------------------
def classify_pidof(raw):
    lines = _lines(raw)
    rc = None
    pids = []
    for line in lines:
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


# --- pm list packages ------------------------------------------------------
def classify_packages(raw, package):
    lines = [l for l in _lines(raw) if l.strip() != ""]
    if not lines:
        return "UNKNOWN"
    for l in lines:
        if not re.match(r"^package:[A-Za-z0-9._]+$", l):
            return "UNKNOWN"
    names = {l[len("package:"):] for l in lines}
    if package in names:
        return "PRESENT"
    return "ABSENT"


# --- services --------------------------------------------------------------
_SERVICE_ERR = re.compile(r"(?m)^(Error|Exception|Permission Denial|Unknown)|Unable to|Can't find service|Permission Denial")


def classify_services(raw, package):
    text = norm(raw)
    if _SERVICE_ERR.search(text):
        return "UNKNOWN"
    if not re.search(r"(?m)^ACTIVITY MANAGER SERVICES", text):
        return "UNKNOWN"
    if re.search(r"(?m)ServiceRecord\{[^}]*\b" + re.escape(package) + r"/", text) or \
       re.search(r"(?m)^[ \t]*packageName=" + re.escape(package) + r"([ \t]|$)", text):
        return "ACTIVE"
    return "CLEAR"


# --- root listing ----------------------------------------------------------
def parse_root_listing(raw, pre):
    """Returns (status, entries) with status OK / MISSING_ROOT / SYMLINK /
    ERROR / UNSAFE / DUPLICATE.
    MISSING_ROOT is accepted only for pre and only from the exact two-line
    frame ROOT_MISSING or PARENT_MISSING + RUNAS_RC=0."""
    lines = _lines(raw)
    kind, value = _rc_frame(lines, ROOT_SENTINELS)
    if kind == "SENTINEL":
        if value in ("ROOT_MISSING", "PARENT_MISSING"):
            if pre:
                return ("MISSING_ROOT", [])
            return ("ERROR", [])
        if value == "ROOT_SYMLINK":
            return ("SYMLINK", [])
        return ("ERROR", [])
    if kind == "RUNAS_ERROR":
        return ("ERROR", [])
    if any(line in ROOT_SENTINELS for line in lines):
        return ("ERROR", [])
    # LIST frame: <entries...> LIST_RC=0 RUNAS_RC=0
    if len(lines) < 2 or lines[-1] != "RUNAS_RC=0":
        return ("ERROR", [])
    if not re.match(r"^LIST_RC=[0-9]+$", lines[-2]):
        return ("ERROR", [])
    if lines[-2] != "LIST_RC=0":
        return ("ERROR", [])
    entries = lines[:-2]
    for e in entries:
        if e == "":
            return ("ERROR", [])
    if len(entries) != len(set(entries)):
        return ("DUPLICATE", [])
    for e in entries:
        if not UUID_RE.match(e):
            return ("UNSAFE", [])
    return ("OK", entries)


def diff_lists(pre_entries, pre_missing_root, post_entries):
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


# --- capture dir listing ---------------------------------------------------
def parse_capture_dir_listing(raw):
    """Returns (status, names) with status OK / SYMLINK / UNSAFE / ERROR /
    DUPLICATE / DIR_MISSING."""
    lines = _lines(raw)
    kind, value = _rc_frame(lines, CAPTURE_SENTINELS)
    if kind == "SENTINEL":
        if value == "DIR_MISSING":
            return ("DIR_MISSING", [])
        if value == "DIR_SYMLINK":
            return ("SYMLINK", [])
        return ("ERROR", [])
    if kind == "RUNAS_ERROR":
        return ("ERROR", [])
    if any(line in CAPTURE_SENTINELS for line in lines):
        return ("ERROR", [])
    if len(lines) < 2 or lines[-1] != "RUNAS_RC=0":
        return ("ERROR", [])
    if lines[-2] != "LIST_RC=0":
        return ("ERROR", [])
    body = lines[:-2]
    names = []
    for line in body:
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
    if len(names) != len(set(names)):
        return ("DUPLICATE", [])
    return ("OK", names)


# --- instrumentation completion -------------------------------------------
def check_instrumentation(raw, rc):
    lines = _lines(raw)
    counts = {
        "class_ok": 0, "class_any": 0, "method_ok": 0, "method_any": 0,
        "status_code_1": 0, "status_code_0": 0, "status_code_other": 0,
        "final_code": 0, "final_code_other": 0, "ok_line": 0,
        "failures": 0, "failed": 0,
    }
    for line in lines:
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
    lines = norm(text).split("\n")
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


def _emit(lines):
    """Write exact LF-terminated output (no CR even on Windows)."""
    sys.stdout.write("\n".join(lines) + "\n")
    sys.stdout.flush()


def main(argv):
    try:
        sys.stdout.reconfigure(newline="\n")
    except Exception:
        pass
    if len(argv) < 2:
        _emit(["USAGE"])
        return 2
    cmd = argv[1]
    if cmd == "status" and len(argv) == 3:
        _emit([classify_headless_status(_read(argv[2]))])
        return 0
    if cmd == "pidof" and len(argv) == 3:
        _emit([classify_pidof(_read(argv[2]))])
        return 0
    if cmd == "packages" and len(argv) == 4:
        _emit([classify_packages(_read(argv[2]), argv[3])])
        return 0
    if cmd == "services" and len(argv) == 4:
        _emit([classify_services(_read(argv[2]), argv[3])])
        return 0
    if cmd == "root" and len(argv) == 4:
        status, entries = parse_root_listing(_read(argv[2]), argv[3] == "pre")
        _emit([status] + ["ENTRY=" + e for e in entries])
        return 0
    if cmd == "diff" and len(argv) == 4:
        pre_status, pre = parse_root_listing(_read(argv[2]), True)
        post_status, post = parse_root_listing(_read(argv[3]), False)
        if pre_status not in ("OK", "MISSING_ROOT"):
            _emit(["PRE_" + pre_status])
            return 0
        if post_status != "OK":
            _emit(["POST_" + post_status])
            return 0
        result, value = diff_lists(pre, pre_status == "MISSING_ROOT", post)
        if result == "OK":
            _emit(["OK", "UUID=" + value])
        else:
            _emit([result])
        return 0
    if cmd == "capture" and len(argv) == 3:
        status, names = parse_capture_dir_listing(_read(argv[2]))
        _emit([status] + ["FILE=" + n for n in names])
        return 0
    if cmd == "instrumentation" and len(argv) == 4:
        ok, counts = check_instrumentation(_read(argv[2]), int(argv[3]))
        _emit(["OK" if ok else "FAIL",
               " ".join("%s=%d" % (k, v) for k, v in sorted(counts.items()))])
        return 0
    if cmd == "audit" and len(argv) == 5:
        kind = argv[2]
        expected = json.loads(argv[3])
        _emit(["OK" if check_audit(_read(argv[4]), kind, expected) else "FAIL"])
        return 0
    _emit(["USAGE"])
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
