#!/bin/bash
# Offline mock harness for scripts/run_ts3_rev4_1_body.sh (rev4.1 monitor stop).
# Uses ONLY isolated temporary files (fake gate/git/adb).  Never touches a
# real device, the real gate, or real evidence.  The owner serial is supplied
# at runtime as the first argument (never stored in the repository).
# The production gate path literal in the copied runner is replaced in the
# isolated temporary copy only; the repository runner is never edited.
# rev4.1: the case directory / PATH / state paths are POSIX (pwd, not pwd -W)
# so the mock binaries resolve in both WSL bash and Git Bash.
set -u
export MSYS_NO_PATHCONV=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# POSIX path on purpose: a Windows-form PATH entry (pwd -W) is skipped by
# Git Bash and would resolve adb/git to the real tools.  POSIX works in WSL
# (/mnt/d/...) and Git Bash (/d/...).
WT="$(cd "$SCRIPT_DIR/.." && pwd)"
RUNNER="$SCRIPT_DIR/run_ts3_rev4_1_body.sh"
STAMP="0x0C2A6016"
EVID_REL="docs/evidence/ts3-body-$STAMP-r41"
BASE="$WT/build/ts3rev41-mock"
rm -rf "$BASE"
mkdir -p "$BASE"

SERIAL="${1:-}"
# MSYS/Git Bash adds ~1 s of process-spawn overhead per sample, so the
# timing-sensitive cases (slow first sample, in-flight slow sample at body
# end) use a shorter delay there; WSL bash is the calibrated reference.
IS_MSYS=0
case "$(uname -s 2>/dev/null)" in MSYS*|MINGW*) IS_MSYS=1 ;; esac

# Production runner must carry the literal gate path and no env override.
if ! grep -qx 'GATE="/d/npu-gate/gate.sh"' "$RUNNER"; then
    echo "mock_harness_gate_literal=FAIL"
    exit 1
fi
if grep -q 'TS3_GATE' "$RUNNER"; then
    echo "mock_harness_gate_override=FAIL"
    exit 1
fi
echo "mock_harness_gate_literal=PASS (production literal, no env override)"
if grep -q 'kill \$MON' "$RUNNER"; then
    echo "mock_harness_no_kill_monitor=FAIL (kill \$MON still present)"
    exit 1
fi
echo "mock_harness_no_kill_monitor=PASS (stop flag instead of kill)"
if ! grep -q 'STOP_FLAG' "$RUNNER"; then
    echo "mock_harness_stop_flag=FAIL"
    exit 1
fi
echo "mock_harness_stop_flag=PASS"

make_tree() {
    local case_dir="$1"
    mkdir -p "$case_dir/scripts" "$case_dir/$EVID_REL" \
             "$case_dir/build/d8skel" "$case_dir/build/n1host/ts3rev4" "$case_dir/mockbin"
    cp "$RUNNER" "$case_dir/scripts/run_ts3_rev4_1_body.sh"
    cp "$WT/scripts/ts3_top_resumed_parser.sh" "$case_dir/scripts/ts3_top_resumed_parser.sh"
    # Replace the single production gate literal in the isolated temporary copy.
    sed -i "s|^GATE=\"/d/npu-gate/gate.sh\"\$|GATE=\"$case_dir/mockbin/gate.sh\"|" \
        "$case_dir/scripts/run_ts3_rev4_1_body.sh"
    if [ "$(grep -c "^GATE=\"$case_dir/mockbin/gate.sh\"\$" "$case_dir/scripts/run_ts3_rev4_1_body.sh")" -ne 1 ]; then
        echo "mock_harness_gate_replace=FAIL"
        exit 1
    fi
    cp "$WT/build/d8skel/ts3-rev4-body-r1.so" "$case_dir/build/d8skel/"
    cp "$WT/build/n1host/ts3rev4/hexatrain_hmx_acc_residual_test" "$case_dir/build/n1host/ts3rev4/"
    cp "$WT/build/n1host/libhexatrain_hmx_acc_residual.so" "$case_dir/build/n1host/"
}

make_mockbin() {
    local case_dir="$1" state="$2"
    mkdir -p "$state"
    cat > "$case_dir/mockbin/gate.sh" <<'MOCKGATE'
#!/bin/bash
STATE="${MOCK_STATE_DIR:?}"
cmd="${1:-}"
case "$cmd" in
  status)
    if [ -f "$STATE/gate_held" ]; then
      echo "lock:   HELD project=$(cat "$STATE/gate_owner" 2>/dev/null) pid=1 since=now age=1s src=heartbeat"
    else
      echo "lock:   free"
    fi
    echo "token:  (none)"
    echo "mem:    MemAvailable=4 GB (4000000 kB)"
    ;;
  with)
    echo "gate_with" >> "$STATE/gate_calls.log"
    shift
    while [ $# -gt 0 ]; do
      case "$1" in
        --project) shift 2 ;;
        --min-mem) shift 2 ;;
        --timeout) shift 2 ;;
        --) shift; break ;;
        *) shift ;;
      esac
    done
    mode="${MOCK_GATE_MODE:-ok}"
    if [ "$mode" = "fail" ]; then
      echo "[gate] mock acquisition failure (mem/timeout)"
      exit 76
    fi
    touch "$STATE/gate_held"
    if [ "$mode" = "wrong_owner" ]; then
      echo "otherproject" > "$STATE/gate_owner"
    else
      echo "hexatrain-ts3rev4" > "$STATE/gate_owner"
    fi
    "$@"
    rc=$?
    rm -f "$STATE/gate_held"
    exit $rc
    ;;
  *)
    echo "mock gate: unsupported $cmd" >&2
    exit 2
    ;;
esac
MOCKGATE
    cat > "$case_dir/mockbin/git" <<'MOCKGIT'
#!/bin/bash
STATE="${MOCK_STATE_DIR:?}"
echo "git $*" >> "$STATE/git_calls.log"
while [ $# -gt 0 ] && [ "$1" = "-C" ]; do shift 2; done
sub="${1:-}"
case "$sub" in
  branch)
    echo "codex/hmx-ts3-rev4-20261231"
    ;;
  show)
    if [ "${MOCK_PASS:-1}" = "1" ]; then
      printf 'phase_b=%s\n' PASS
      exit 0
    fi
    exit 1
    ;;
  diff)
    exit 0
    ;;
  *)
    echo "mock git: unsupported $sub" >&2
    exit 2
    ;;
esac
MOCKGIT
    cat > "$case_dir/mockbin/adb" <<'MOCKADB'
#!/bin/bash
STATE="${MOCK_STATE_DIR:?}"
if [ ! -f "$STATE/gate_held" ]; then
  echo "OUTSIDE_GATE adb $*" >> "$STATE/outside_adb.log"
  exit 99
fi
echo "adb $*" >> "$STATE/adb.log"
args="$*"
case "$args" in
  *start-server*) exit 0 ;;
  devices*) printf 'List of devices attached\nemulator-1\tdevice\n' ; exit 0 ;;
esac
if [ "${1:-}" = "-s" ]; then shift 2; fi
case "$args" in
  *"getprop ro.serialno"*) printf '%s\n' "${MOCK_SERIAL:-}"; exit 0 ;;
  *"getprop ro.boot.serialno"*) printf '%s\n' "${MOCK_SERIAL:-}"; exit 0 ;;
  *"getprop ro.kernel.qemu"*) printf '\n'; exit 0 ;;
  *"grep MemAvailable"*) printf 'MemAvailable:    4000000 kB\n'; exit 0 ;;
  *"ps -A -o NAME"*) printf 'init\nsystem_server\n'; exit 0 ;;
  *"mkdir -p"*) exit 0 ;;
  *"push "*) echo "1 file pushed"; exit 0 ;;
  *"chmod 755"*) exit 0 ;;
  *"ls -la"*) echo "mock device dir"; exit 0 ;;
  *"sha256sum"*"skel.so"*) printf 'e68f30c69de2d8c70c123b0f88b121ff20e18186c6ca6c97759c00c4043ab8a7  %s\n' "/data/local/tmp/x"; exit 0 ;;
  *"sha256sum"*"hexatrain_hmx_acc_residual_test"*) printf 'ccc794eb687743fe1f8489801419541366b75a91f877a2728790b705e3cddf29  %s\n' "/data/local/tmp/x"; exit 0 ;;
  *"sha256sum"*"libhexatrain_hmx_acc_residual.so"*) printf '045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1  %s\n' "/data/local/tmp/x"; exit 0 ;;
  *"dumpsys activity activities"*)
    n=$(cat "$STATE/dumpsys_count" 2>/dev/null || echo 0)
    n=$((n+1)); echo "$n" > "$STATE/dumpsys_count"
    if [ -n "${MOCK_FIRST_DUMPSYS_DELAY:-}" ] && [ "$n" -le 1 ]; then sleep "${MOCK_FIRST_DUMPSYS_DELAY}"; fi
    if [ -n "${MOCK_DUMPSYS_DELAY:-}" ]; then sleep "${MOCK_DUMPSYS_DELAY}"; fi
    mode="${MOCK_RESUMED:-ok}"
    if [ "$mode" = "null" ]; then
      echo "mResumedActivity: null"
    elif [ "$mode" = "empty" ]; then
      echo ""
    elif [ "$mode" = "missing" ]; then
      exit 1
    elif [ "$mode" = "top_ok" ]; then
      echo "  topResumedActivity=ActivityRecord{1 u0 com.android.launcher3/.Launcher t1}"
    elif [ "$mode" = "top_with_mResumed" ]; then
      echo "  topResumedActivity=ActivityRecord{1 u0 com.android.launcher3/.Launcher t1}"
      echo "  mResumedActivity: ActivityRecord{1 u0 com.android.launcher3/.Launcher t1}"
    elif [ "$mode" = "top_takeover" ]; then
      if [ "$n" -le 1 ]; then
        echo "  topResumedActivity=ActivityRecord{1 u0 com.android.launcher3/.Launcher t1}"
      else
        echo "  topResumedActivity=ActivityRecord{1 u0 com.example.other/.MainActivity t1}"
      fi
    elif [ "$mode" = "top_first_invalid" ]; then
      if [ "$n" -le 1 ]; then
        echo "  topResumedActivity=null"
      else
        echo "  topResumedActivity=ActivityRecord{1 u0 com.android.launcher3/.Launcher t1}"
      fi
    elif [ "$mode" = "top_conflict" ]; then
      echo "  topResumedActivity=ActivityRecord{1 u0 com.android.launcher3/.Launcher t1}"
      echo "  mResumedActivity: ActivityRecord{1 u0 com.example.other/.MainActivity t1}"
    else
      echo "mResumedActivity: ActivityRecord{1 u0 com.android.launcher3/.Launcher t1}"
    fi
    exit 0 ;;
  *"hexatrain_hmx_acc_residual_test 6 30"*)
    echo "IDENTITY_OK=PASS"
    echo "build_id_status=MATCH"
    exit 0 ;;
  *"hexatrain_hmx_acc_residual_test 6 54"*)
    echo "body_run" >> "$STATE/body_calls.log"
    if [ -n "${MOCK_BODY_SLEEP:-}" ]; then sleep "${MOCK_BODY_SLEEP}"; fi
    echo "ts3_contract=PASS first_bad=ok"
    echo "ts3_label=B3_R2_RECT_TRAINSTEP_WITHIN_PREREG_BAND"
    awk 'BEGIN{s="0"; for(i=1;i<1179648;i++) s=s ",0"; print "ts3_slots=" s}'
    awk 'BEGIN{s="0"; for(i=1;i<1024;i++) s=s ",0"; print "ts3_meta=" s}'
    if [ "${MOCK_BODY_RC:-0}" != "0" ]; then exit "${MOCK_BODY_RC}"; fi
    exit 0 ;;
esac
exit 0
MOCKADB
    chmod +x "$case_dir/mockbin/gate.sh" "$case_dir/mockbin/git" "$case_dir/mockbin/adb"
}

run_case() {
    local name="$1" expect_rc="$2"
    local case_dir="$BASE/$name" state="$BASE/$name.state"
    make_tree "$case_dir"
    make_mockbin "$case_dir" "$state"
    local extra_env=()
    if [ "$name" = "prior_session" ]; then
        echo "prior" > "$case_dir/$EVID_REL/run_utc.txt"
    fi
    if [ "$name" = "missing_pass" ]; then extra_env+=("MOCK_PASS=0"); fi
    if [ "$name" = "gate_fail" ]; then extra_env+=("MOCK_GATE_MODE=fail"); fi
    if [ "$name" = "wrong_owner" ]; then extra_env+=("MOCK_GATE_MODE=wrong_owner"); fi
    if [ "$name" = "null_resumed" ]; then extra_env+=("MOCK_RESUMED=null"); fi
    if [ "$name" = "empty_resumed" ]; then extra_env+=("MOCK_RESUMED=empty"); fi
    if [ "$name" = "missing_monitor" ]; then extra_env+=("MOCK_RESUMED=missing"); fi
    if [ "$name" = "top_ok" ]; then extra_env+=("MOCK_RESUMED=top_ok"); fi
    if [ "$name" = "top_with_mResumed" ]; then extra_env+=("MOCK_RESUMED=top_with_mResumed"); fi
    if [ "$name" = "top_first_invalid" ]; then extra_env+=("MOCK_RESUMED=top_first_invalid"); fi
    if [ "$name" = "top_conflict" ]; then extra_env+=("MOCK_RESUMED=top_conflict"); fi
    if [ "$name" = "takeover" ]; then extra_env+=("MOCK_RESUMED=top_takeover"); fi
    if [ "$name" = "long_body" ]; then extra_env+=("MOCK_RESUMED=top_ok" "MOCK_BODY_SLEEP=6"); fi
    if [ "$name" = "slow_dumpsys" ]; then extra_env+=("MOCK_RESUMED=top_ok" "MOCK_BODY_SLEEP=6" "MOCK_DUMPSYS_DELAY=0.4"); fi
    if [ "$name" = "gap" ]; then extra_env+=("MOCK_RESUMED=top_ok" "MOCK_BODY_SLEEP=8" "MOCK_DUMPSYS_DELAY=3.5"); fi
    if [ "$name" = "body_fail_valid_text" ]; then extra_env+=("MOCK_RESUMED=top_ok" "MOCK_BODY_SLEEP=4" "MOCK_BODY_RC=1"); fi
    if [ "$name" = "top_ok_short" ]; then extra_env+=("MOCK_RESUMED=top_ok"); fi
    if [ "$name" = "first_sample_slow" ]; then
        if [ "$IS_MSYS" = "1" ]; then
            extra_env+=("MOCK_RESUMED=top_ok" "MOCK_BODY_SLEEP=6" "MOCK_FIRST_DUMPSYS_DELAY=0.5")
        else
            extra_env+=("MOCK_RESUMED=top_ok" "MOCK_BODY_SLEEP=6" "MOCK_FIRST_DUMPSYS_DELAY=2")
        fi
    fi
    # rev4.1 new case: a slow dumpsys sample is in flight when the body ends.
    # WSL (reference): dumpsys delay 1.4 s, body sleep 1.1 s -> the body ends
    # while the second background sample (started at the 2 s due time) is
    # running.  Git Bash (MSYS) adds ~1.3 s of sleep/process-spawn overhead per
    # sample, so the same window is shifted; use a shorter delay there.
    if [ "$name" = "inflight_slow_at_body_end" ]; then
        if [ "$IS_MSYS" = "1" ]; then
            extra_env+=("MOCK_RESUMED=top_ok" "MOCK_BODY_SLEEP=1.2" "MOCK_DUMPSYS_DELAY=0.5")
        else
            extra_env+=("MOCK_RESUMED=top_ok" "MOCK_BODY_SLEEP=1.1" "MOCK_DUMPSYS_DELAY=1.4")
        fi
    fi
    local out="$BASE/$name.out"
    (
      cd "$case_dir" || exit 1
      env PATH="$case_dir/mockbin:$PATH" \
          MOCK_STATE_DIR="$state" \
          MOCK_SERIAL="$SERIAL" \
          "${extra_env[@]}" \
          bash "$case_dir/scripts/run_ts3_rev4_1_body.sh"
    ) > "$out" 2>&1
    local rc=$?
    local ok=1
    if [ "$rc" -ne "$expect_rc" ]; then ok=0; fi
    if [ -e "$state/outside_adb.log" ]; then ok=0; fi
    case "$name" in
      inner_success)
        grep -q '^stop_status=0' "$case_dir/$EVID_REL/run_utc.txt" || ok=0
        grep -q '^end_utc=' "$case_dir/$EVID_REL/run_utc.txt" || ok=0
        grep -q '^body_run$' "$state/body_calls.log" || ok=0
        [ "$(grep -c '^body_run$' "$state/body_calls.log")" -eq 1 ] || ok=0
        grep -q '^gate_with$' "$state/gate_calls.log" || ok=0
        [ -s "$case_dir/$EVID_REL/top-resumed.txt" ] || ok=0
        grep -q 'HELD project=hexatrain-ts3rev4' "$case_dir/$EVID_REL/gate_status.txt" || ok=0
        grep -q '^IDENTITY_OK=PASS' "$case_dir/$EVID_REL/identity.txt" || ok=0
        [ -s "$case_dir/$EVID_REL/gate.log" ] || ok=0
        grep -q 'gate_log=' "$out" || ok=0
        grep -q '^gate_exit_rc=0' "$case_dir/$EVID_REL/gate_exit_rc.txt" || ok=0
        ;;
      prior_session)
        [ ! -e "$state/gate_calls.log" ] || ok=0
        [ ! -e "$state/adb.log" ] || ok=0
        [ ! -d "$case_dir/$EVID_REL/.gate-claimed" ] || ok=0
        grep -q 'prior session' "$out" || ok=0
        ;;
      missing_pass)
        grep -q 'missing committed Phase B PASS' "$out" || ok=0
        [ ! -e "$state/gate_calls.log" ] || ok=0
        [ ! -e "$state/adb.log" ] || ok=0
        [ ! -d "$case_dir/$EVID_REL/.gate-claimed" ] || ok=0
        [ ! -e "$case_dir/$EVID_REL/run_utc.txt" ] || ok=0
        ;;
      gate_fail)
        grep -q '^gate_failure_rc=76' "$case_dir/$EVID_REL/gate_failure.txt" || ok=0
        grep -q '^stop_status=76' "$case_dir/$EVID_REL/run_utc.txt" || ok=0
        [ -e "$state/adb.log" ] && ok=0
        [ -e "$state/body_calls.log" ] && ok=0
        [ -s "$case_dir/$EVID_REL/gate.log" ] || ok=0
        grep -q 'mock acquisition failure' "$out" || ok=0
        ;;
      wrong_owner)
        grep -q 'lock ownership' "$out" || ok=0
        grep -q '^stop_status=15' "$case_dir/$EVID_REL/run_utc.txt" || ok=0
        [ -e "$state/body_calls.log" ] && ok=0
        [ -e "$state/adb.log" ] && ok=0
        ;;
      null_resumed|empty_resumed|missing_monitor)
        grep -q '^stop_status=6' "$case_dir/$EVID_REL/run_utc.txt" || ok=0
        grep -q 'first top-resumed sample invalid before body' "$out" || ok=0
        [ -e "$state/body_calls.log" ] && ok=0
        ;;
      top_ok|top_with_mResumed|top_ok_short|long_body|slow_dumpsys|first_sample_slow)
        grep -q '^stop_status=0' "$case_dir/$EVID_REL/run_utc.txt" || ok=0
        grep -q '^body_run$' "$state/body_calls.log" || ok=0
        [ "$(grep -c '^body_run$' "$state/body_calls.log")" -eq 1 ] || ok=0
        grep -q 'TS3_BODY_MONITOR_SAMPLES n=[0-9]* focus_takeover_count=0' "$out" || ok=0
        [ -s "$case_dir/$EVID_REL/top-resumed.txt" ] || ok=0
        # committed evidence must not contain raw device text (only parsed fields)
        ! grep -q 'ActivityRecord' "$case_dir/$EVID_REL/top-resumed.txt" || ok=0
        ;;
      top_first_invalid|top_conflict)
        grep -q '^stop_status=6' "$case_dir/$EVID_REL/run_utc.txt" || ok=0
        grep -q 'first top-resumed sample invalid before body' "$out" || ok=0
        [ -e "$state/body_calls.log" ] && ok=0
        ;;
      takeover)
        grep -q '^stop_status=6' "$case_dir/$EVID_REL/run_utc.txt" || ok=0
        grep -q 'TS3_BODY_MONITOR_SAMPLES n=[0-9]* focus_takeover_count=[1-9]' "$out" || ok=0
        grep -q '^body_run$' "$state/body_calls.log" || ok=0
        ;;
      gap)
        grep -q '^stop_status=6' "$case_dir/$EVID_REL/run_utc.txt" || ok=0
        grep -q '^body_run$' "$state/body_calls.log" || ok=0
        ;;
      body_fail_valid_text)
        grep -q '^stop_status=1' "$case_dir/$EVID_REL/run_utc.txt" || ok=0
        grep -q '^body_run$' "$state/body_calls.log" || ok=0
        grep -q 'TS3_BODY_MONITOR_SAMPLES n=[0-9]* focus_takeover_count=0' "$out" || ok=0
        ;;
      inflight_slow_at_body_end)
        grep -q '^stop_status=0' "$case_dir/$EVID_REL/run_utc.txt" || ok=0
        grep -q '^body_run$' "$state/body_calls.log" || ok=0
        [ "$(grep -c '^body_run$' "$state/body_calls.log")" -eq 1 ] || ok=0
        # every dumpsys sample taken is in the committed top-resumed record:
        # first + in-flight + final = 3 records, none lost.
        [ "$(grep -c '|OK|0|' "$case_dir/$EVID_REL/top-resumed.txt")" -eq 3 ] || ok=0
        [ "$(wc -l < "$case_dir/$EVID_REL/top-resumed.txt")" -eq 3 ] || ok=0
        # raw private dump has exactly the same number of sample headers.
        [ "$(grep -c '^=== ts=' "$case_dir/build/ts3-rev41-private/dumpsys-raw.txt")" -eq 3 ] || ok=0
        grep -q 'TS3_BODY_MONITOR_SAMPLES n=3 focus_takeover_count=0' "$out" || ok=0
        # the stop flag must not survive the run.
        [ ! -e "$case_dir/build/ts3-rev41-private/monitor.stop" ] || ok=0
        ;;
    esac
    if [ "$ok" -eq 1 ]; then
        echo "mock_case_${name}=PASS (rc=$rc)"
        return 0
    fi
    echo "mock_case_${name}=FAIL (rc=$rc expect=$expect_rc)"
    echo "--- output ---"
    tail -20 "$out"
    return 1
}

fails=0
run_case inner_success 0 || fails=$((fails+1))
run_case prior_session 91 || fails=$((fails+1))
run_case missing_pass 91 || fails=$((fails+1))
run_case gate_fail 4 || fails=$((fails+1))
run_case wrong_owner 4 || fails=$((fails+1))
run_case null_resumed 4 || fails=$((fails+1))
run_case empty_resumed 4 || fails=$((fails+1))
run_case missing_monitor 4 || fails=$((fails+1))
run_case top_ok 0 || fails=$((fails+1))
run_case top_with_mResumed 0 || fails=$((fails+1))
run_case top_first_invalid 4 || fails=$((fails+1))
run_case top_conflict 4 || fails=$((fails+1))
run_case takeover 4 || fails=$((fails+1))
run_case long_body 0 || fails=$((fails+1))
run_case slow_dumpsys 0 || fails=$((fails+1))
run_case gap 4 || fails=$((fails+1))
run_case body_fail_valid_text 4 || fails=$((fails+1))
run_case first_sample_slow 0 || fails=$((fails+1))
run_case inflight_slow_at_body_end 0 || fails=$((fails+1))

# Revoked after claim: claim dir/token exists (as if outer claimed) but the
# committed Phase B PASS is absent.  The gate is called (inner), the inner
# committed PASS recheck stops at 91, and no body runs.
case_dir="$BASE/revoked_after_claim"; state="$BASE/revoked_after_claim.state"
make_tree "$case_dir"; make_mockbin "$case_dir" "$state"
mkdir -p "$case_dir/$EVID_REL/.gate-claimed"
echo "tok" > "$case_dir/$EVID_REL/.gate-claimed/token"
(
  cd "$case_dir" || exit 1
  env PATH="$case_dir/mockbin:$PATH" \
      MOCK_STATE_DIR="$state" \
      MOCK_SERIAL="$SERIAL" \
      MOCK_PASS=0 \
      bash "$case_dir/scripts/run_ts3_rev4_1_body.sh"
) > "$BASE/revoked_after_claim.out" 2>&1
rc=$?
if [ "$rc" -eq 91 ] && grep -q 'missing committed Phase B PASS' "$BASE/revoked_after_claim.out" &&
   [ ! -e "$state/body_calls.log" ] && [ ! -e "$state/gate_calls.log" ]; then
    echo "mock_case_revoked_after_claim=PASS (rc=$rc)"
else
    echo "mock_case_revoked_after_claim=FAIL (rc=$rc)"
    tail -10 "$BASE/revoked_after_claim.out"
    fails=$((fails+1))
fi

# Revoked inside the gate: outer PASS check passes, inner PASS check fails.
# Simulate by running the inner directly with a valid claim token and no PASS.
case_dir="$BASE/revoked_inside_gate"; state="$BASE/revoked_inside_gate.state"
make_tree "$case_dir"; make_mockbin "$case_dir" "$state"
mkdir -p "$case_dir/$EVID_REL/.gate-claimed"
echo "tok" > "$case_dir/$EVID_REL/.gate-claimed/token"
(
  cd "$case_dir" || exit 1
  env PATH="$case_dir/mockbin:$PATH" \
      MOCK_STATE_DIR="$state" \
      MOCK_SERIAL="$SERIAL" \
      MOCK_PASS=0 \
      TS3_BODY_INSIDE_GATE=1 \
      TS3_BODY_CLAIM_TOKEN="tok" \
      bash "$case_dir/scripts/run_ts3_rev4_1_body.sh"
) > "$BASE/revoked_inside_gate.out" 2>&1
rc=$?
if [ "$rc" -eq 4 ] && grep -q 'missing committed Phase B PASS' "$BASE/revoked_inside_gate.out" &&
   grep -q '^stop_status=91' "$case_dir/$EVID_REL/run_utc.txt" &&
   [ ! -e "$state/body_calls.log" ]; then
    echo "mock_case_revoked_inside_gate=PASS (rc=$rc)"
else
    echo "mock_case_revoked_inside_gate=FAIL (rc=$rc)"
    tail -10 "$BASE/revoked_inside_gate.out"
    fails=$((fails+1))
fi

# Double entry: second run in the same tree must stop at prior-run exclusion.
case_dir="$BASE/inner_success"; state="$BASE/inner_success.state"
(
  cd "$case_dir" || exit 1
  env PATH="$case_dir/mockbin:$PATH" \
      MOCK_STATE_DIR="$state" \
      MOCK_SERIAL="$SERIAL" \
      bash "$case_dir/scripts/run_ts3_rev4_1_body.sh"
) > "$BASE/double_entry.out" 2>&1
rc=$?
if [ "$rc" -eq 91 ] && grep -q 'prior session' "$BASE/double_entry.out"; then
    echo "mock_case_double_entry=PASS (rc=$rc)"
else
    echo "mock_case_double_entry=FAIL (rc=$rc)"
    fails=$((fails+1))
fi

# Inner double entry: fresh claim dir but session already claimed.
case_dir="$BASE/inner_double"; state="$BASE/inner_double.state"
make_tree "$case_dir"; make_mockbin "$case_dir" "$state"
mkdir -p "$case_dir/$EVID_REL/.gate-claimed" "$case_dir/$EVID_REL/.session-claimed"
echo "tok" > "$case_dir/$EVID_REL/.gate-claimed/token"
(
  cd "$case_dir" || exit 1
  env PATH="$case_dir/mockbin:$PATH" \
      MOCK_STATE_DIR="$state" \
      MOCK_SERIAL="$SERIAL" \
      TS3_BODY_INSIDE_GATE=1 \
      TS3_BODY_CLAIM_TOKEN="tok" \
      bash "$case_dir/scripts/run_ts3_rev4_1_body.sh"
) > "$BASE/inner_double.out" 2>&1
rc=$?
if [ "$rc" -eq 4 ] && grep -q 'session already used' "$BASE/inner_double.out" &&
   grep -q '^stop_status=93' "$case_dir/$EVID_REL/run_utc.txt"; then
    echo "mock_case_inner_double_entry=PASS (rc=$rc)"
else
    echo "mock_case_inner_double_entry=FAIL (rc=$rc)"
    fails=$((fails+1))
fi

# Inherited EP on a pre-ownership exit must not trigger any adb cleanup.
case_dir="$BASE/inherited_ep"; state="$BASE/inherited_ep.state"
make_tree "$case_dir"; make_mockbin "$case_dir" "$state"
mkdir -p "$case_dir/$EVID_REL/.gate-claimed"
echo "tok" > "$case_dir/$EVID_REL/.gate-claimed/token"
(
  cd "$case_dir" || exit 1
  env PATH="$case_dir/mockbin:$PATH" \
      MOCK_STATE_DIR="$state" \
      MOCK_SERIAL="$SERIAL" \
      MOCK_GATE_MODE=wrong_owner \
      EP="emulator-inherited" \
      TS3_BODY_INSIDE_GATE=1 \
      TS3_BODY_CLAIM_TOKEN="tok" \
      bash "$case_dir/scripts/run_ts3_rev4_1_body.sh"
) > "$BASE/inherited_ep.out" 2>&1
rc=$?
if [ "$rc" -eq 4 ] && grep -q '^stop_status=15' "$case_dir/$EVID_REL/run_utc.txt" &&
   [ ! -e "$state/adb.log" ]; then
    echo "mock_case_inherited_ep=PASS (rc=$rc)"
else
    echo "mock_case_inherited_ep=FAIL (rc=$rc)"
    tail -10 "$BASE/inherited_ep.out"
    fails=$((fails+1))
fi

# Negative control: the previous rev3.1 runner with the same 2-second first
# dumpsys delay must stop at STOP_STATUS=6 (4-second gap), showing the rev4
# anchor fix is what makes first_sample_slow pass.
case_dir="$BASE/rev31_first_slow"; state="$BASE/rev31_first_slow.state"
mkdir -p "$case_dir/scripts" "$case_dir/docs/evidence/ts3-body-0x0C2A6015-r31" \
         "$case_dir/build/d8skel" "$case_dir/build/n1host/ts3rev3" "$case_dir/mockbin"
cp "$WT/scripts/run_ts3_rev3_1_body.sh" "$case_dir/scripts/run_ts3_rev3_1_body.sh"
cp "$WT/scripts/ts3_top_resumed_parser.sh" "$case_dir/scripts/ts3_top_resumed_parser.sh"
sed -i "s|^GATE=\"/d/npu-gate/gate.sh\"\$|GATE=\"$case_dir/mockbin/gate.sh\"|" \
    "$case_dir/scripts/run_ts3_rev3_1_body.sh"
cp "$WT/build/d8skel/ts3-rev3-body-r1.so" "$case_dir/build/d8skel/"
cp "$WT/build/n1host/ts3rev3/hexatrain_hmx_acc_residual_test" "$case_dir/build/n1host/ts3rev3/"
cp "$WT/build/n1host/libhexatrain_hmx_acc_residual.so" "$case_dir/build/n1host/"
make_mockbin "$case_dir" "$state"
# The rev3.1 runner expects the rev3 branch, gate project, and rev3 digests.
sed -i "s|codex/hmx-ts3-rev4-20261231|codex/hmx-ts3-rev3-20261231|" "$case_dir/mockbin/git"
sed -i "s|hexatrain-ts3rev4|hexatrain-ts3rev3|g" "$case_dir/mockbin/gate.sh"
sed -i "s|e68f30c69de2d8c70c123b0f88b121ff20e18186c6ca6c97759c00c4043ab8a7|d2f43ea614ae6a80a4810a77bd359aa7acff863d446e812bb42bf495b108c86e|" "$case_dir/mockbin/adb"
sed -i "s|ccc794eb687743fe1f8489801419541366b75a91f877a2728790b705e3cddf29|fb8d31ffabec5eafa2556308e33d2d0869515c88e9a870372e3df687920769ab|" "$case_dir/mockbin/adb"
(
  cd "$case_dir" || exit 1
  env PATH="$case_dir/mockbin:$PATH" \
      MOCK_STATE_DIR="$state" \
      MOCK_SERIAL="$SERIAL" \
      MOCK_RESUMED=top_ok MOCK_BODY_SLEEP=6 MOCK_FIRST_DUMPSYS_DELAY=2 \
      bash "$case_dir/scripts/run_ts3_rev3_1_body.sh"
) > "$BASE/rev31_first_slow.out" 2>&1
rc=$?
if [ "$rc" -eq 4 ] && grep -q '^stop_status=6' "$case_dir/docs/evidence/ts3-body-0x0C2A6015-r31/run_utc.txt" &&
   grep -q 'TS3_BODY_MONITOR_SAMPLES n=[0-9]* focus_takeover_count=0' "$BASE/rev31_first_slow.out"; then
    echo "mock_case_rev31_first_slow_gap=PASS (rc=$rc, rev3.1 STOP_STATUS=6 as expected)"
else
    echo "mock_case_rev31_first_slow_gap=FAIL (rc=$rc)"
    tail -15 "$BASE/rev31_first_slow.out"
    fails=$((fails+1))
fi

# Negative control for the rev4.1 monitor-stop fix: the OLD rev4 runner
# (kill $MON) under the same in-flight slow-sample condition loses the
# in-flight sample (top-resumed record missing) and stops at STOP_STATUS=6,
# while rev4.1 keeps all 3 records and STOP_STATUS=0.
case_dir="$BASE/rev4_inflight_slow"; state="$BASE/rev4_inflight_slow.state"
make_tree "$case_dir"; make_mockbin "$case_dir" "$state"
cp "$WT/scripts/run_ts3_rev4_body.sh" "$case_dir/scripts/run_ts3_rev4_body.sh"
sed -i "s|^GATE=\"/d/npu-gate/gate.sh\"\$|GATE=\"$case_dir/mockbin/gate.sh\"|" \
    "$case_dir/scripts/run_ts3_rev4_body.sh"
(
  cd "$case_dir" || exit 1
  env PATH="$case_dir/mockbin:$PATH" \
      MOCK_STATE_DIR="$state" \
      MOCK_SERIAL="$SERIAL" \
      MOCK_RESUMED=top_ok MOCK_BODY_SLEEP=1.6 MOCK_DUMPSYS_DELAY=2.6 \
      bash "$case_dir/scripts/run_ts3_rev4_body.sh"
) > "$BASE/rev4_inflight_slow.out" 2>&1
rc=$?
rev4_tr="$case_dir/docs/evidence/ts3-body-0x0C2A6016/top-resumed.txt"
rev4_n=$(wc -l < "$rev4_tr" 2>/dev/null || echo 0)
rev4_stop=$(sed -n 's/^stop_status=//p' "$case_dir/docs/evidence/ts3-body-0x0C2A6016/run_utc.txt" 2>/dev/null | head -1)
if [ "$rev4_n" -lt 3 ] || [ "$rev4_stop" = "6" ]; then
    echo "mock_case_rev4_inflight_slow_negative_control=PASS (rc=$rc, rev4 STOP_STATUS=${rev4_stop:-none}, top-resumed records=$rev4_n < 3, expected STOP_STATUS=6 and/or missing record)"
else
    echo "mock_case_rev4_inflight_slow_negative_control=FAIL (rc=$rc, rev4 STOP_STATUS=${rev4_stop:-none}, top-resumed records=$rev4_n)"
    tail -15 "$BASE/rev4_inflight_slow.out"
    fails=$((fails+1))
fi

if [ "$fails" -eq 0 ]; then
    echo "mock_harness=PASS"
    exit 0
fi
echo "mock_harness=FAIL fails=$fails"
exit 1
