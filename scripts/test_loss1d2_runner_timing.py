#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure host timing/lock tests for the loss1d-1 runner (capture-11 port).

Extracts the pure Bash functions from scripts/run_loss1d2_body.sh
(iso_to_epoch_us, utc_iso_us, now_us_from, monitor_decision, lock_read_field,
gadb_precheck) into a sandbox script and exercises them.  The runner itself is
NEVER executed: no gate, no adb, no device, no mock, no preflight.
"""
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.join(HERE, "run_loss1d2_body.sh")
BASH = r"C:\Program Files\Git\bin\bash.exe"
if not os.path.isfile(BASH):
    BASH = "bash"
fails = 0


def check(name, cond):
    global fails
    print("%s %s" % ("PASS" if cond else "FAIL", name))
    if not cond:
        fails += 1


def extract_function(text, name):
    m = re.search(r"^%s\(\) \{\n(.*?)^\}\n" % re.escape(name), text, re.S | re.M)
    if not m:
        raise SystemExit("function not found: " + name)
    return m.group(0)


def run_bash(script_text, env=None):
    with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False, encoding="utf-8", newline="\n") as h:
        h.write(script_text)
        path = h.name
    try:
        e = dict(os.environ)
        e["TZ"] = "UTC"
        if env:
            e.update(env)
        proc = subprocess.run([BASH, path], capture_output=True, text=True, env=e)
        return proc.returncode, proc.stdout, proc.stderr
    finally:
        os.remove(path)


def main():
    text = open(RUNNER, encoding="utf-8").read()
    funcs = []
    for name in ("iso_to_epoch_us", "utc_iso_us", "now_us_from", "now_us", "monitor_decision",
                 "lock_read_field", "gadb_precheck"):
        funcs.append(extract_function(text, name))
    harness = "set -u\n" + "\n".join(funcs) + "\n" + r'''
base=1798841690000000
tr=$(mktemp)
mkline() { printf '%s|%s|%s|%s|%s\n' "$1" "$2" "$3" "$4" "$5"; }
{ mkline "$(utc_iso_us $base)" OK 0 u0 "com.example.app/com.example.app.Main"; mkline "$(utc_iso_us $(( base + 2000000 )))" OK 0 u0 "com.example.app/com.example.app.Main"; } > "$tr"
monitor_decision "$tr" "$base" $(( base + 2000000 )) "com.example.app"; echo "exact_bounds=$TR_N/$TR_BAD"
{ mkline "$(utc_iso_us $base)" OK 0 u0 "com.example.app/com.example.app.Main"; mkline "$(utc_iso_us $(( base + 3000001 )))" OK 0 u0 "com.example.app/com.example.app.Main"; } > "$tr"
monitor_decision "$tr" "$base" $(( base + 3000001 )) "com.example.app"; echo "over1=$TR_N/$TR_BAD"
{ mkline "$(utc_iso_us $base)" OK 0 u0 "com.example.app/com.example.app.Main"; mkline "$(utc_iso_us $(( base + 2000000 )))" OK 1 u0 "com.example.app/com.example.app.Main"; } > "$tr"
monitor_decision "$tr" "$base" $(( base + 2000000 )) "com.example.app"; echo "ok_rc1=$TR_N/$TR_BAD"
{ mkline "$(utc_iso_us $base)" OK 0 u0 "com.example.app/com.example.app.Main"; mkline "$(utc_iso_us $(( base + 2000000 )))" OK 0 u0 "com.other/com.other.Main"; } > "$tr"
monitor_decision "$tr" "$base" $(( base + 2000000 )) "com.example.app"; echo "takeover=$TR_N/$TR_BAD/$TR_TAKEOVER"
{ mkline "$(utc_iso_us $(( base + 1000000 )))" OK 0 u0 "com.example.app/com.example.app.Main"; mkline "$(utc_iso_us $base)" OK 0 u0 "com.example.app/com.example.app.Main"; } > "$tr"
monitor_decision "$tr" "$base" $(( base + 1000000 )) "com.example.app"; echo "regress=$TR_N/$TR_BAD"
rm -f "$tr"
# lock_read_field
d=$(mktemp -d)
printf 'hexatrain-loss1d2\n' > "$d/proj"
if lock_read_field "$d/proj"; then echo "lock_ok=$LOCK_FIELD_VALUE"; else echo "lock_ok=FAIL"; fi
printf '123\0bad' > "$d/nul"
if lock_read_field "$d/nul"; then echo "lock_nul=accepted"; else echo "lock_nul=rejected"; fi
: > "$d/empty"
if lock_read_field "$d/empty"; then echo "lock_empty=accepted"; else echo "lock_empty=rejected"; fi
printf 'a\nb\n' > "$d/multi"
if lock_read_field "$d/multi"; then echo "lock_multi=accepted"; else echo "lock_multi=rejected"; fi
printf 'abc\r\n' > "$d/crlf"
if lock_read_field "$d/crlf"; then echo "lock_crlf=accepted"; else echo "lock_crlf=rejected"; fi
# gadb_precheck
LD="$d/lockdir"; mkdir -p "$LD"
printf 'hexatrain-loss1d2\n' > "$LD/project"; printf '4242\n' > "$LD/pid"; printf '4242.17\n' > "$LD/ownerid"
LOCK_DIR="$LD"; PINNED_PROJECT="hexatrain-loss1d2"; PINNED_PID="4242"; PINNED_OWNERID="4242.17"; LOCK_LOST_FILE="$d/lock-lost"
if gadb_precheck; then echo "pre_clean=ok"; else echo "pre_clean=rc$?"; fi
: > "$LOCK_LOST_FILE"
if gadb_precheck; then echo "pre_marker=accepted"; else echo "pre_marker=rc$?"; fi
rm -f "$LOCK_LOST_FILE"; printf '4243\n' > "$LD/pid"
if gadb_precheck; then echo "pre_wrong=accepted"; else echo "pre_wrong=rc$?"; fi
printf '4242\n' > "$LD/pid"; : > "$LOCK_LOST_FILE"
if gadb_precheck; then echo "pre_marker_restored=accepted"; else echo "pre_marker_restored=rc$?"; fi
rm -rf "$d"
'''
    rc, out, err = run_bash(harness)
    vals = {}
    for line in out.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            vals[k.strip()] = v.strip()
    check("bash_rc", rc == 0)
    check("exact_bounds_accepted", vals.get("exact_bounds") == "2/0")
    check("over_1us_rejected", vals.get("over1") == "2/1")
    check("ok_rc1_rejected", vals.get("ok_rc1") == "2/1")
    check("takeover_rejected", vals.get("takeover") == "2/1/1")
    check("regression_rejected", vals.get("regress") == "2/1")
    check("lock_ok", vals.get("lock_ok") == "hexatrain-loss1d2")
    check("lock_nul_rejected", vals.get("lock_nul") == "rejected")
    check("lock_empty_rejected", vals.get("lock_empty") == "rejected")
    check("lock_multi_rejected", vals.get("lock_multi") == "rejected")
    check("lock_crlf_rejected", vals.get("lock_crlf") == "rejected")
    check("pre_clean_ok", vals.get("pre_clean") == "ok")
    check("pre_marker_rejected", vals.get("pre_marker") == "rc2")
    check("pre_wrong_rejected", vals.get("pre_wrong") == "rc4")
    check("pre_marker_restored_rejected", vals.get("pre_marker_restored") == "rc2")
    print("loss1d2_runner_timing_tests=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
