#!/bin/bash
# ts-3 rev3.1 top-resumed monitor parser (registered, separate from runner).
# Sourced by scripts/run_ts3_rev3_1_body.sh.  No adb, no device access here.
#
# API:
#   parse_top_resumed "$dumpsys_text"
#     stdout: "OK|<user>|<component>"   rc 0
#          or "ERR|<reason>"             rc 2  (fail closed)
#   check_focus_takeover <expected_pkg> <parsed>
#     stdout: "FOCUS_OK" rc 0, "TAKEOVER|<pkg>" rc 3, rc 2 on parse error
#
# Rules (fail closed):
#   * topResumedActivity= is authoritative and must appear exactly once.
#   * mResumedActivity: / ResumedActivity: are accepted ONLY when
#     topResumedActivity= is absent and exactly one secondary field name is
#     present.  Both secondary names together are ambiguous -> fail.
#   * Any present secondary field must be valid and agree with the top field;
#     null/malformed/conflicting -> fail.
#   * Fail on empty input, null, missing, ambiguous (multiple field lines or
#     multiple ActivityRecord records), conflict, malformed record, missing or
#     malformed user/component.
#   * Valid token: u<digits> <package>/<component> (non-empty, one '/', no
#     whitespace in either part).  Only the validated user/component is ever
#     printed; raw device text is never echoed.
#
# Single-pass awk implementation (fast, no per-field subprocesses).

_TS3_PARSER_AWK='
function trim(s) { sub(/^[ \t]+/, "", s); sub(/[ \t]+$/, "", s); return s }
function fail(reason) { print "ERR|" reason; exit 2 }
function validate(val, field,   v, nrec, ntok, tok, user, comp, slash, pkg, rest) {
  v = trim(val)
  if (v == "") fail("empty_" field)
  if (tolower(v) ~ /(^|[^a-z])null([^a-z]|$)/) fail("null_" field)
  nrec = 0; s = v
  while (match(s, /ActivityRecord\{/)) { nrec++; s = substr(s, RSTART + RLENGTH) }
  if (nrec > 1) fail("ambiguous_multiple_records_" field)
  ntok = 0; tok = ""; s = v
  while (match(s, /(^|[^A-Za-z0-9_])u[0-9]+[ \t]+[A-Za-z0-9._-]+\/[A-Za-z0-9._$-]+/)) {
    ntok++; tok = substr(s, RSTART, RLENGTH); s = substr(s, RSTART + RLENGTH)
  }
  if (ntok != 1) fail("malformed_" field)
  sub(/^[^A-Za-z0-9_]*/, "", tok)
  split(tok, parts, /[ \t]+/)
  user = parts[1]; comp = parts[2]
  slash = index(comp, "/")
  if (slash <= 1) fail("malformed_component_" field)
  pkg = substr(comp, 1, slash - 1); rest = substr(comp, slash + 1)
  if (rest == "" || index(rest, "/") > 0) fail("malformed_component_" field)
  return "OK|" user "|" comp
}
BEGIN { top_n = 0; m_n = 0; r_n = 0; top_val = ""; m_val = ""; r_val = "" }
{
  line = $0
  sub(/\r$/, "", line)
  if (line ~ /^[ \t]*topResumedActivity=/) {
    top_n++; top_val = line; sub(/^[ \t]*topResumedActivity=/, "", top_val)
  } else if (line ~ /^[ \t]*mResumedActivity:/) {
    m_n++; m_val = line; sub(/^[ \t]*mResumedActivity:[ \t]*/, "", m_val)
  } else if (line ~ /^[ \t]*ResumedActivity:/) {
    r_n++; r_val = line; sub(/^[ \t]*ResumedActivity:[ \t]*/, "", r_val)
  }
}
END {
  if (NR == 0) fail("empty_input")
  if (top_n > 1) fail("ambiguous_topResumedActivity")
  if (m_n > 1) fail("ambiguous_mResumedActivity")
  if (r_n > 1) fail("ambiguous_ResumedActivity")
  if (m_n >= 1 && r_n >= 1) fail("ambiguous_mResumedActivity_and_ResumedActivity")
  if (top_n == 1) {
    top_out = validate(top_val, "topResumedActivity")
    if (m_n == 1) {
      m_out = validate(m_val, "mResumedActivity")
      split(top_out, a, "|"); split(m_out, b, "|")
      if (a[2] != b[2] || a[3] != b[3]) fail("conflict_top_vs_mResumedActivity")
    }
    if (r_n == 1) {
      r_out = validate(r_val, "ResumedActivity")
      split(top_out, a, "|"); split(r_out, b, "|")
      if (a[2] != b[2] || a[3] != b[3]) fail("conflict_top_vs_ResumedActivity")
    }
    print top_out
    exit 0
  }
  if (m_n == 1) { print validate(m_val, "mResumedActivity"); exit 0 }
  if (r_n == 1) { print validate(r_val, "ResumedActivity"); exit 0 }
  fail("missing_resumed_activity")
}
'

parse_top_resumed() {
    printf '%s' "$1" | awk "$_TS3_PARSER_AWK"
}

check_focus_takeover() {
    local expected_pkg="$1" parsed="$2"
    local status comp pkg
    status="${parsed%%|*}"
    if [ "$status" != "OK" ]; then return 2; fi
    comp=$(printf '%s' "$parsed" | cut -d'|' -f3)
    pkg="${comp%%/*}"
    if [ "$pkg" != "$expected_pkg" ]; then
        printf 'TAKEOVER|%s\n' "$pkg"
        return 3
    fi
    printf 'FOCUS_OK\n'
    return 0
}