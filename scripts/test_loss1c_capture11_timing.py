#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Pure host timing/lock tests for the capture-11 runner.

Extracts the pure Bash functions from scripts/run_loss1c_capture11.sh
(iso_to_epoch_us, utc_iso_us, now_us, monitor_decision, lock_read_field,
gadb_precheck) into a sandbox script and exercises them.  The runner itself is
NEVER executed: no gate, no adb, no device, no mock of adb/gate, no preflight.
gadb_precheck is a pure predicate (no adb call).
"""
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
RUNNER = os.path.join(HERE, "run_loss1c_capture11.sh")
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
    for name in ("iso_to_epoch_us", "utc_iso_us", "now_us_from", "now_us", "monitor_decision", "lock_read_field", "gadb_precheck"):
        funcs.append(extract_function(text, name))
    harness = "set -u\n" + "\n".join(funcs) + "\n" + r'''
base=1798841690000000
tr=$(mktemp)
# --- iso_to_epoch_us ---
t=$(iso_to_epoch_us "2027-01-01T22:14:50.000000Z"); echo "iso1=$t"
t=$(iso_to_epoch_us "2027-01-01T22:14:50Z"); echo "iso2=$t"
t=$(iso_to_epoch_us "1970-01-01T00:00:00.000001Z"); echo "iso3=$t"
if iso_to_epoch_us "bad"; then echo "iso_bad=accepted"; else echo "iso_bad=rejected"; fi
if iso_to_epoch_us "2027-01-01T22:14:50.123Z"; then echo "iso_short_frac=accepted"; else echo "iso_short_frac=rejected"; fi
# --- utc_iso_us ---
u=$(utc_iso_us 1798841690123456); echo "utc=$u"
u=$(utc_iso_us 0); echo "utc0=$u"
# --- now_us: valid nonzero EPOCHREALTIME accepted, invalid rejected ---
if v=$(now_us_from 1798841690.123456); then echo "now_ok=$v"; else echo "now_ok=FAIL"; fi
if v=$(now_us_from 0.000000); then echo "now_zero=accepted"; else echo "now_zero=rejected"; fi
if v=$(now_us_from ""); then echo "now_empty=accepted"; else echo "now_empty=rejected"; fi
if v=$(now_us_from "abc.123456"); then echo "now_alpha=accepted"; else echo "now_alpha=rejected"; fi
if v=$(now_us_from "1798841690.123"); then echo "now_short=accepted"; else echo "now_short=rejected"; fi
if v=$(now_us_from "1798841690,123456"); then echo "now_comma=$v"; else echo "now_comma=FAIL"; fi
if v=$(now_us_from ""); then echo "now_unset=accepted"; else echo "now_unset=rejected"; fi
# --- monitor_decision ---
mkline() { printf '%s|%s|%s|%s|%s\n' "$1" "$2" "$3" "$4" "$5"; }
# observed capture-9 gaps 4,2,3,3,2s -> reject
{
  for off in 0 4000000 6000000 9000000 12000000 14000000; do
    mkline "$(utc_iso_us $(( base + off )))" OK 0 u0 "com.example.app/com.example.app.Main"
  done
} > "$tr"
monitor_decision "$tr" "$base" $(( base + 14000000 )) "com.example.app"
echo "obs9=$TR_N/$TR_BAD/$TR_TAKEOVER"
# exact limit 3000000us accepted
{ mkline "$(utc_iso_us $base)" OK 0 u0 "com.example.app/com.example.app.Main"; mkline "$(utc_iso_us $(( base + 3000000 )))" OK 0 u0 "com.example.app/com.example.app.Main"; } > "$tr"
monitor_decision "$tr" "$base" $(( base + 3000000 )) "com.example.app"; echo "exact_limit=$TR_N/$TR_BAD"
# over by 1us rejected
{ mkline "$(utc_iso_us $base)" OK 0 u0 "com.example.app/com.example.app.Main"; mkline "$(utc_iso_us $(( base + 3000001 )))" OK 0 u0 "com.example.app/com.example.app.Main"; } > "$tr"
monitor_decision "$tr" "$base" $(( base + 3000001 )) "com.example.app"; echo "over1=$TR_N/$TR_BAD"
# time regression rejected
{ mkline "$(utc_iso_us $(( base + 1000000 )))" OK 0 u0 "com.example.app/com.example.app.Main"; mkline "$(utc_iso_us $base)" OK 0 u0 "com.example.app/com.example.app.Main"; } > "$tr"
monitor_decision "$tr" "$base" $(( base + 1000000 )) "com.example.app"; echo "regress=$TR_N/$TR_BAD"
# start coverage
{ mkline "$(utc_iso_us $(( base + 1 )))" OK 0 u0 "com.example.app/com.example.app.Main"; mkline "$(utc_iso_us $(( base + 1000000 )))" OK 0 u0 "com.example.app/com.example.app.Main"; } > "$tr"
monitor_decision "$tr" "$base" $(( base + 1000000 )) "com.example.app"; echo "start_late=$TR_N/$TR_BAD"
# end coverage
{ mkline "$(utc_iso_us $base)" OK 0 u0 "com.example.app/com.example.app.Main"; mkline "$(utc_iso_us $(( base + 1000000 )))" OK 0 u0 "com.example.app/com.example.app.Main"; } > "$tr"
monitor_decision "$tr" "$base" $(( base + 1000001 )) "com.example.app"; echo "end_early=$TR_N/$TR_BAD"
# exact bounds accepted
{ mkline "$(utc_iso_us $base)" OK 0 u0 "com.example.app/com.example.app.Main"; mkline "$(utc_iso_us $(( base + 2000000 )))" OK 0 u0 "com.example.app/com.example.app.Main"; } > "$tr"
monitor_decision "$tr" "$base" $(( base + 2000000 )) "com.example.app"; echo "exact_bounds=$TR_N/$TR_BAD"
# reversed body timestamps rejected (even when samples cover)
{ mkline "$(utc_iso_us $base)" OK 0 u0 "com.example.app/com.example.app.Main"; mkline "$(utc_iso_us $(( base + 2000000 )))" OK 0 u0 "com.example.app/com.example.app.Main"; } > "$tr"
monitor_decision "$tr" "$base" $(( base - 1 )) "com.example.app"; echo "reversed_body=$TR_N/$TR_BAD"
# OK line with rc 1 (nonzero) rejected
{ mkline "$(utc_iso_us $base)" OK 0 u0 "com.example.app/com.example.app.Main"; mkline "$(utc_iso_us $(( base + 2000000 )))" OK 1 u0 "com.example.app/com.example.app.Main"; } > "$tr"
monitor_decision "$tr" "$base" $(( base + 2000000 )) "com.example.app"; echo "ok_rc1=$TR_N/$TR_BAD"
# OK line with rc "00" (not exactly 0) rejected
{ mkline "$(utc_iso_us $base)" OK 0 u0 "com.example.app/com.example.app.Main"; mkline "$(utc_iso_us $(( base + 2000000 )))" OK 00 u0 "com.example.app/com.example.app.Main"; } > "$tr"
monitor_decision "$tr" "$base" $(( base + 2000000 )) "com.example.app"; echo "ok_rc00=$TR_N/$TR_BAD"
# takeover rejected
{ mkline "$(utc_iso_us $base)" OK 0 u0 "com.example.app/com.example.app.Main"; mkline "$(utc_iso_us $(( base + 2000000 )))" OK 0 u0 "com.other/com.other.Main"; } > "$tr"
monitor_decision "$tr" "$base" $(( base + 2000000 )) "com.example.app"; echo "takeover=$TR_N/$TR_BAD/$TR_TAKEOVER"
# single sample rejected
{ mkline "$(utc_iso_us $base)" OK 0 u0 "com.example.app/com.example.app.Main"; } > "$tr"
monitor_decision "$tr" "$base" "$base" "com.example.app"; echo "single=$TR_N/$TR_BAD"
# bad content rejected
{ mkline "$(utc_iso_us $base)" "ERR:adb_rc_1" 1 "" ""; mkline "$(utc_iso_us $(( base + 1000000 )))" OK 0 u0 "com.example.app/com.example.app.Main"; } > "$tr"
monitor_decision "$tr" "$base" $(( base + 1000000 )) "com.example.app"; echo "badcontent=$TR_N/$TR_BAD"
rm -f "$tr"
# --- lock_read_field ---
d=$(mktemp -d)
printf 'hexatrain-loss1c-capture11\n' > "$d/proj"
if lock_read_field "$d/proj"; then echo "lock_ok=$LOCK_FIELD_VALUE"; else echo "lock_ok=FAIL"; fi
printf 'hexatrain-loss1c-capture11' > "$d/nonl"
if lock_read_field "$d/nonl"; then echo "lock_nonl=$LOCK_FIELD_VALUE"; else echo "lock_nonl=FAIL"; fi
: > "$d/empty"
if lock_read_field "$d/empty"; then echo "lock_empty=accepted"; else echo "lock_empty=rejected"; fi
printf 'a\nb\n' > "$d/multi"
if lock_read_field "$d/multi"; then echo "lock_multi=accepted"; else echo "lock_multi=rejected"; fi
printf 'abc\r\n' > "$d/crlf"
if lock_read_field "$d/crlf"; then echo "lock_crlf=accepted"; else echo "lock_crlf=rejected"; fi
if lock_read_field "$d/missing"; then echo "lock_missing=accepted"; else echo "lock_missing=rejected"; fi
printf '123\0bad' > "$d/nulsuffix"
if lock_read_field "$d/nulsuffix"; then echo "lock_nulsuffix=accepted:$LOCK_FIELD_VALUE"; else echo "lock_nulsuffix=rejected"; fi
printf '123\0' > "$d/nultrail"
if lock_read_field "$d/nultrail"; then echo "lock_nultrail=accepted:$LOCK_FIELD_VALUE"; else echo "lock_nultrail=rejected"; fi
printf '\0' > "$d/nulonly"
if lock_read_field "$d/nulonly"; then echo "lock_nulonly=accepted:$LOCK_FIELD_VALUE"; else echo "lock_nulonly=rejected"; fi
printf '123\n' > "$d/real"
ln -s "$d/real" "$d/symlink" 2>/dev/null || true
if [ -L "$d/symlink" ]; then
  if lock_read_field "$d/symlink"; then echo "lock_symlink=accepted:$LOCK_FIELD_VALUE"; else echo "lock_symlink=rejected"; fi
else
  echo "lock_symlink=skip"
fi
if lock_read_field "$d"; then echo "lock_dir=accepted"; else echo "lock_dir=rejected"; fi
# --- gadb_precheck: pure predicate (no adb) ---
LD="$d/lockdir"; mkdir -p "$LD"
printf 'hexatrain-loss1c-capture11\n' > "$LD/project"
printf '4242\n' > "$LD/pid"
printf '4242.17\n' > "$LD/ownerid"
LOCK_DIR="$LD"; PINNED_PROJECT="hexatrain-loss1c-capture11"; PINNED_PID="4242"; PINNED_OWNERID="4242.17"
LOCK_LOST_FILE="$d/lock-lost"
if gadb_precheck; then echo "pre_clean=ok"; else echo "pre_clean=rc$?"; fi
: > "$LOCK_LOST_FILE"
if gadb_precheck; then echo "pre_marker_with_pins=accepted"; else echo "pre_marker_with_pins=rc$?"; fi
rm -f "$LOCK_LOST_FILE"
printf '4243\n' > "$LD/pid"
if gadb_precheck; then echo "pre_wrong_pid=accepted"; else echo "pre_wrong_pid=rc$?"; fi
printf '4242\n' > "$LD/pid"
: > "$LOCK_LOST_FILE"
if gadb_precheck; then echo "pre_marker_restored_pins=accepted"; else echo "pre_marker_restored_pins=rc$?"; fi
rm -f "$LOCK_LOST_FILE"
printf 'x\0y' > "$LD/project"
if gadb_precheck; then echo "pre_nul_field=accepted"; else echo "pre_nul_field=rc$?"; fi
printf 'hexatrain-loss1c-capture11\n' > "$LD/project"
printf '' > "$LD/ownerid"
if gadb_precheck; then echo "pre_empty_owner=accepted"; else echo "pre_empty_owner=rc$?"; fi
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
    check("now_ok", vals.get("now_ok") == "1798841690123456")
    check("now_zero_rejected", vals.get("now_zero") == "rejected")
    check("now_empty_rejected", vals.get("now_empty") == "rejected")
    check("now_alpha_rejected", vals.get("now_alpha") == "rejected")
    check("now_short_rejected", vals.get("now_short") == "rejected")
    check("now_comma_ok", vals.get("now_comma") == "1798841690123456")
    check("now_unset_rejected", vals.get("now_unset") == "rejected")
    check("observed_capture9_gaps_rejected", vals.get("obs9") == "6/1/0")
    check("exact_limit_accepted", vals.get("exact_limit") == "2/0")
    check("over_by_1us_rejected", vals.get("over1") == "2/1")
    check("time_regression_rejected", vals.get("regress") == "2/1")
    check("start_late_rejected", vals.get("start_late") == "2/1")
    check("end_early_rejected", vals.get("end_early") == "2/1")
    check("exact_bounds_accepted", vals.get("exact_bounds") == "2/0")
    check("reversed_body_rejected", vals.get("reversed_body") == "2/1")
    check("ok_rc1_rejected", vals.get("ok_rc1") == "2/1")
    check("ok_rc00_rejected", vals.get("ok_rc00") == "2/1")
    check("takeover_rejected", vals.get("takeover") == "2/1/1")
    check("single_sample_rejected", vals.get("single") == "1/1")
    check("bad_content_rejected", vals.get("badcontent") == "1/1")
    check("lock_ok", vals.get("lock_ok") == "hexatrain-loss1c-capture11")
    check("lock_nonl", vals.get("lock_nonl") == "hexatrain-loss1c-capture11")
    check("lock_empty_rejected", vals.get("lock_empty") == "rejected")
    check("lock_multi_rejected", vals.get("lock_multi") == "rejected")
    check("lock_crlf_rejected", vals.get("lock_crlf") == "rejected")
    check("lock_missing_rejected", vals.get("lock_missing") == "rejected")
    check("lock_nulsuffix_rejected", vals.get("lock_nulsuffix") == "rejected")
    check("lock_nultrail_rejected", vals.get("lock_nultrail") == "rejected")
    check("lock_nulonly_rejected", vals.get("lock_nulonly") == "rejected")
    check("lock_symlink_rejected", vals.get("lock_symlink") in ("rejected", "skip"))
    check("lock_dir_rejected", vals.get("lock_dir") == "rejected")
    check("pre_clean_ok", vals.get("pre_clean") == "ok")
    check("pre_marker_with_pins_rejected", vals.get("pre_marker_with_pins") == "rc2")
    check("pre_wrong_pid_rejected", vals.get("pre_wrong_pid") == "rc4")
    check("pre_marker_restored_pins_rejected", vals.get("pre_marker_restored_pins") == "rc2")
    check("pre_nul_field_rejected", vals.get("pre_nul_field") == "rc4")
    check("pre_empty_owner_rejected", vals.get("pre_empty_owner") == "rc4")
    print("capture11_timing_tests=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
