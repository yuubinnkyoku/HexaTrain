#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure host timing-decision tests for the capture-10 runner.

Extracts the pure Bash functions from scripts/run_loss1c_capture10.sh
(iso_to_epoch_us, utc_iso_us, monitor_decision, lock_read_field) into a
sandbox script and exercises them.  The runner itself is NEVER executed: no
gate, no adb, no device, no mock of adb/gate, no preflight invocation.
"""
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNNER = os.path.join(HERE, "run_loss1c_capture10.sh")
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
    for name in ("iso_to_epoch_us", "utc_iso_us", "monitor_decision", "lock_read_field"):
        funcs.append(extract_function(text, name))
    harness = "set -u\n" + "\n".join(funcs) + "\n" + r'''
# --- iso_to_epoch_us ---
t=$(iso_to_epoch_us "2027-01-01T22:14:50.000000Z"); echo "iso1=$t"
t=$(iso_to_epoch_us "2027-01-01T22:14:50Z"); echo "iso2=$t"
t=$(iso_to_epoch_us "1970-01-01T00:00:00.000001Z"); echo "iso3=$t"
if iso_to_epoch_us "bad"; then echo "iso_bad=accepted"; else echo "iso_bad=rejected"; fi
if iso_to_epoch_us "2027-01-01T22:14:50.123Z"; then echo "iso_short_frac=accepted"; else echo "iso_short_frac=rejected"; fi
# --- utc_iso_us ---
u=$(utc_iso_us 1798841690123456); echo "utc=$u"
u=$(utc_iso_us 0); echo "utc0=$u"
# --- monitor_decision: observed capture-9 gaps (47/51/53/56/59/01 -> 4,2,3,3,2s) ---
base=1798841690000000
mk() { printf '%s\n' "$@"; }
t_base=$(( base ))
TR_N=0; TR_TAKEOVER=0; TR_BAD=1
tr=$(mktemp)
{
  for off in 0 4000000 6000000 9000000 12000000 14000000; do
    ts=$(utc_iso_us $(( base + off )))
    printf '%s|OK|0|u0|com.example.app/com.example.app.Main\n' "$ts"
  done
} > "$tr"
monitor_decision "$tr" "$base" $(( base + 14000000 )) "com.example.app"
echo "obs9=$TR_N/$TR_BAD/$TR_TAKEOVER"
# exact limit 3000000us accepted
{
  ts=$(utc_iso_us $(( base ))); printf '%s|OK|0|u0|com.example.app/com.example.app.Main\n' "$ts"
  ts=$(utc_iso_us $(( base + 3000000 ))); printf '%s|OK|0|u0|com.example.app/com.example.app.Main\n' "$ts"
} > "$tr"
monitor_decision "$tr" "$base" $(( base + 3000000 )) "com.example.app"
echo "exact_limit=$TR_N/$TR_BAD"
# over by 1us rejected
{
  ts=$(utc_iso_us $(( base ))); printf '%s|OK|0|u0|com.example.app/com.example.app.Main\n' "$ts"
  ts=$(utc_iso_us $(( base + 3000001 ))); printf '%s|OK|0|u0|com.example.app/com.example.app.Main\n' "$ts"
} > "$tr"
monitor_decision "$tr" "$base" $(( base + 3000001 )) "com.example.app"
echo "over1=$TR_N/$TR_BAD"
# time regression rejected
{
  ts=$(utc_iso_us $(( base + 1000000 ))); printf '%s|OK|0|u0|com.example.app/com.example.app.Main\n' "$ts"
  ts=$(utc_iso_us $(( base ))); printf '%s|OK|0|u0|com.example.app/com.example.app.Main\n' "$ts"
} > "$tr"
monitor_decision "$tr" "$base" $(( base + 1000000 )) "com.example.app"
echo "regress=$TR_N/$TR_BAD"
# start coverage: first sample after body start -> reject
{
  ts=$(utc_iso_us $(( base + 1 ))); printf '%s|OK|0|u0|com.example.app/com.example.app.Main\n' "$ts"
  ts=$(utc_iso_us $(( base + 1000000 ))); printf '%s|OK|0|u0|com.example.app/com.example.app.Main\n' "$ts"
} > "$tr"
monitor_decision "$tr" "$base" $(( base + 1000000 )) "com.example.app"
echo "start_late=$TR_N/$TR_BAD"
# end coverage: last sample before body end -> reject
{
  ts=$(utc_iso_us $(( base ))); printf '%s|OK|0|u0|com.example.app/com.example.app.Main\n' "$ts"
  ts=$(utc_iso_us $(( base + 1000000 ))); printf '%s|OK|0|u0|com.example.app/com.example.app.Main\n' "$ts"
} > "$tr"
monitor_decision "$tr" "$base" $(( base + 1000001 )) "com.example.app"
echo "end_early=$TR_N/$TR_BAD"
# exact boundary: first == body_start and last == body_end accepted
{
  ts=$(utc_iso_us $(( base ))); printf '%s|OK|0|u0|com.example.app/com.example.app.Main\n' "$ts"
  ts=$(utc_iso_us $(( base + 2000000 ))); printf '%s|OK|0|u0|com.example.app/com.example.app.Main\n' "$ts"
} > "$tr"
monitor_decision "$tr" "$base" $(( base + 2000000 )) "com.example.app"
echo "exact_bounds=$TR_N/$TR_BAD"
# takeover rejected
{
  ts=$(utc_iso_us $(( base ))); printf '%s|OK|0|u0|com.example.app/com.example.app.Main\n' "$ts"
  ts=$(utc_iso_us $(( base + 2000000 ))); printf '%s|OK|0|u0|com.other/com.other.Main\n' "$ts"
} > "$tr"
monitor_decision "$tr" "$base" $(( base + 2000000 )) "com.example.app"
echo "takeover=$TR_N/$TR_BAD/$TR_TAKEOVER"
# n<2 rejected
{
  ts=$(utc_iso_us $(( base ))); printf '%s|OK|0|u0|com.example.app/com.example.app.Main\n' "$ts"
} > "$tr"
monitor_decision "$tr" "$base" "$base" "com.example.app"
echo "single=$TR_N/$TR_BAD"
# bad content rejected
{
  ts=$(utc_iso_us $(( base ))); printf '%s|ERR:adb_rc_1|1||\n' "$ts"
  ts=$(utc_iso_us $(( base + 1000000 ))); printf '%s|OK|0|u0|com.example.app/com.example.app.Main\n' "$ts"
} > "$tr"
monitor_decision "$tr" "$base" $(( base + 1000000 )) "com.example.app"
echo "badcontent=$TR_N/$TR_BAD"
rm -f "$tr"
# --- lock_read_field ---
d=$(mktemp -d)
printf 'hexatrain-loss1c-capture10\n' > "$d/proj"
if lock_read_field "$d/proj"; then echo "lock_ok=$LOCK_FIELD_VALUE"; else echo "lock_ok=FAIL"; fi
printf 'hexatrain-loss1c-capture10' > "$d/nonl"
if lock_read_field "$d/nonl"; then echo "lock_nonl=$LOCK_FIELD_VALUE"; else echo "lock_nonl=FAIL"; fi
: > "$d/empty"
if lock_read_field "$d/empty"; then echo "lock_empty=accepted"; else echo "lock_empty=rejected"; fi
printf 'a\nb\n' > "$d/multi"
if lock_read_field "$d/multi"; then echo "lock_multi=accepted"; else echo "lock_multi=rejected"; fi
printf 'abc\r\n' > "$d/crlf"
if lock_read_field "$d/crlf"; then echo "lock_crlf=accepted"; else echo "lock_crlf=rejected"; fi
if lock_read_field "$d/missing"; then echo "lock_missing=accepted"; else echo "lock_missing=rejected"; fi
rm -rf "$d"
'''
    rc, out, err = run_bash(harness)
    vals = {}
    for line in out.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            vals[k.strip()] = v.strip()
    check("bash_rc", rc == 0)
    check("iso_epoch_subsecond", vals.get("iso1") == "1798841690000000")
    check("iso_epoch_seconds", vals.get("iso2") == "1798841690000000")
    check("iso_epoch_1970", vals.get("iso3") == "1")
    check("iso_bad_rejected", vals.get("iso_bad") == "rejected")
    check("iso_short_frac_rejected", vals.get("iso_short_frac") == "rejected")
    check("utc_from_us", vals.get("utc") == "2027-01-01T22:14:50.123456Z")
    check("utc_zero", vals.get("utc0") == "1970-01-01T00:00:00.000000Z")
    check("observed_capture9_gaps_rejected", vals.get("obs9") == "6/1/0")
    check("exact_limit_accepted", vals.get("exact_limit") == "2/0")
    check("over_by_1us_rejected", vals.get("over1") == "2/1")
    check("time_regression_rejected", vals.get("regress") == "2/1")
    check("start_late_rejected", vals.get("start_late") == "2/1")
    check("end_early_rejected", vals.get("end_early") == "2/1")
    check("exact_bounds_accepted", vals.get("exact_bounds") == "2/0")
    check("takeover_rejected", vals.get("takeover") == "2/1/1")
    check("single_sample_rejected", vals.get("single") == "1/1")
    check("bad_content_rejected", vals.get("badcontent") == "1/1")
    check("lock_ok", vals.get("lock_ok") == "hexatrain-loss1c-capture10")
    check("lock_nonl", vals.get("lock_nonl") == "hexatrain-loss1c-capture10")
    check("lock_empty_rejected", vals.get("lock_empty") == "rejected")
    check("lock_multi_rejected", vals.get("lock_multi") == "rejected")
    check("lock_crlf_rejected", vals.get("lock_crlf") == "rejected")
    check("lock_missing_rejected", vals.get("lock_missing") == "rejected")
    print("capture10_timing_tests=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
