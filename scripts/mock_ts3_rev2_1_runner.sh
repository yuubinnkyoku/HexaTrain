#!/bin/bash
# Offline mock harness for scripts/run_ts3_rev2_1_body.sh.
# Uses ONLY isolated temporary files (fake gate/git/adb).  Never touches a
# real device, the real gate, or real evidence.  The owner serial is supplied
# at runtime through MOCK_OWNER_SERIAL (never stored in the repository).
set -u
export MSYS_NO_PATHCONV=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WT="$(cd "$SCRIPT_DIR/.." && pwd -W 2>/dev/null || pwd)"
RUNNER="$SCRIPT_DIR/run_ts3_rev2_1_body.sh"
STAMP="0x0C2A6014"
BASE="$WT/build/ts3rev21-mock"
rm -rf "$BASE"
mkdir -p "$BASE"

SERIAL="${1:-}"

make_tree() {
    local case_dir="$1"
    mkdir -p "$case_dir/scripts" "$case_dir/docs/evidence/ts3-body-$STAMP-r21" \
             "$case_dir/build/d8skel" "$case_dir/build/n1host/ts3rev2" "$case_dir/mockbin"
    cp "$RUNNER" "$case_dir/scripts/run_ts3_rev2_1_body.sh"
    cp "$WT/build/d8skel/ts3-rev2-body-r1.so" "$case_dir/build/d8skel/"
    cp "$WT/build/n1host/ts3rev2/hexatrain_hmx_acc_residual_test" "$case_dir/build/n1host/ts3rev2/"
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
    echo "gate_with" >> "$STATE/gate_calls.log"
    touch "$STATE/gate_held"
    if [ "$mode" = "wrong_owner" ]; then
      echo "otherproject" > "$STATE/gate_owner"
    else
      echo "hexatrain-ts3rev2" > "$STATE/gate_owner"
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
# Skip "-C <dir>" and find the subcommand.
while [ $# -gt 0 ] && [ "$1" = "-C" ]; do shift 2; done
sub="${1:-}"
case "$sub" in
  branch)
    echo "codex/hmx-ts3-rev2-20261231"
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
# Strip -s <ep>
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
  *"sha256sum"*"skel.so"*) printf '0f25a8f96e2a8ddb8f52da59d53feb6fb415d1706362ac321b2b607608fba133  %s\n' "/data/local/tmp/x"; exit 0 ;;
  *"sha256sum"*"hexatrain_hmx_acc_residual_test"*) printf '2ce9e10ea4c9b1d833073bc120a2fb457e072cc28df97cd0d513279cf922982b  %s\n' "/data/local/tmp/x"; exit 0 ;;
  *"sha256sum"*"libhexatrain_hmx_acc_residual.so"*) printf '045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1  %s\n' "/data/local/tmp/x"; exit 0 ;;
  *"dumpsys activity activities"*)
    if [ "${MOCK_RESUMED:-ok}" = "null" ]; then
      echo "mResumedActivity: null"
    elif [ "${MOCK_RESUMED:-ok}" = "empty" ]; then
      echo ""
    elif [ "${MOCK_RESUMED:-ok}" = "missing" ]; then
      exit 1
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
    echo "ts3_contract=PASS first_bad=ok"
    echo "ts3_label=B3_R2_RECT_TRAINSTEP_WITHIN_PREREG_BAND"
    awk 'BEGIN{s="0"; for(i=1;i<1179648;i++) s=s ",0"; print "ts3_slots=" s}'
    awk 'BEGIN{s="0"; for(i=1;i<1024;i++) s=s ",0"; print "ts3_meta=" s}'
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
        echo "prior" > "$case_dir/docs/evidence/ts3-body-$STAMP-r21/run_utc.txt"
    fi
    if [ "$name" = "missing_pass" ]; then extra_env+=("MOCK_PASS=0"); fi
    if [ "$name" = "gate_fail" ]; then extra_env+=("MOCK_GATE_MODE=fail"); fi
    if [ "$name" = "wrong_owner" ]; then extra_env+=("MOCK_GATE_MODE=wrong_owner"); fi
    if [ "$name" = "null_resumed" ]; then extra_env+=("MOCK_RESUMED=null"); fi
    if [ "$name" = "empty_resumed" ]; then extra_env+=("MOCK_RESUMED=empty"); fi
    if [ "$name" = "missing_monitor" ]; then extra_env+=("MOCK_RESUMED=missing"); fi
    local out="$BASE/$name.out"
    (
      cd "$case_dir" || exit 1
      env PATH="$case_dir/mockbin:$PATH" \
          TS3_GATE="$case_dir/mockbin/gate.sh" \
          MOCK_STATE_DIR="$state" \
          MOCK_SERIAL="$SERIAL" \
          "${extra_env[@]}" \
          bash "$case_dir/scripts/run_ts3_rev2_1_body.sh"
    ) > "$out" 2>&1
    local rc=$?
    local ok=1
    if [ "$rc" -ne "$expect_rc" ]; then ok=0; fi
    if [ -e "$state/outside_adb.log" ]; then ok=0; fi
    case "$name" in
      inner_success)
        grep -q '^stop_status=0' "$case_dir/docs/evidence/ts3-body-$STAMP-r21/run_utc.txt" || ok=0
        grep -q '^end_utc=' "$case_dir/docs/evidence/ts3-body-$STAMP-r21/run_utc.txt" || ok=0
        grep -q '^body_run$' "$state/body_calls.log" || ok=0
        [ "$(grep -c '^body_run$' "$state/body_calls.log")" -eq 1 ] || ok=0
        grep -q '^gate_with$' "$state/gate_calls.log" || ok=0
        [ -s "$case_dir/docs/evidence/ts3-body-$STAMP-r21/top-resumed.txt" ] || ok=0
        grep -q 'HELD project=hexatrain-ts3rev2' "$case_dir/docs/evidence/ts3-body-$STAMP-r21/gate_status.txt" || ok=0
        grep -q '^IDENTITY_OK=PASS' "$case_dir/docs/evidence/ts3-body-$STAMP-r21/identity.txt" || ok=0
        ;;
      prior_session)
        [ ! -e "$state/gate_calls.log" ] || ok=0
        grep -q 'prior session' "$out" || ok=0
        ;;
      missing_pass)
        grep -q 'missing committed Phase B PASS' "$out" || ok=0
        grep -q '^stop_status=91' "$case_dir/docs/evidence/ts3-body-$STAMP-r21/run_utc.txt" || ok=0
        [ -e "$state/body_calls.log" ] && ok=0
        ;;
      gate_fail)
        grep -q '^gate_failure_rc=76' "$case_dir/docs/evidence/ts3-body-$STAMP-r21/gate_failure.txt" || ok=0
        grep -q '^stop_status=76' "$case_dir/docs/evidence/ts3-body-$STAMP-r21/run_utc.txt" || ok=0
        [ -e "$state/adb.log" ] && ok=0
        [ -e "$state/body_calls.log" ] && ok=0
        ;;
      wrong_owner)
        grep -q 'lock ownership' "$out" || ok=0
        grep -q '^stop_status=15' "$case_dir/docs/evidence/ts3-body-$STAMP-r21/run_utc.txt" || ok=0
        [ -e "$state/body_calls.log" ] && ok=0
        ;;
      null_resumed|empty_resumed|missing_monitor)
        grep -q '^stop_status=6' "$case_dir/docs/evidence/ts3-body-$STAMP-r21/run_utc.txt" || ok=0
        grep -q 'top-resumed content missing/null' "$out" || ok=0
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
run_case missing_pass 4 || fails=$((fails+1))
run_case gate_fail 4 || fails=$((fails+1))
run_case wrong_owner 4 || fails=$((fails+1))
run_case null_resumed 4 || fails=$((fails+1))
run_case empty_resumed 4 || fails=$((fails+1))
run_case missing_monitor 4 || fails=$((fails+1))

# Double entry: second run in the same tree must stop at prior-run exclusion.
case_dir="$BASE/inner_success"; state="$BASE/inner_success.state"
(
  cd "$case_dir" || exit 1
  env PATH="$case_dir/mockbin:$PATH" \
      TS3_GATE="$case_dir/mockbin/gate.sh" \
      MOCK_STATE_DIR="$state" \
      MOCK_SERIAL="$SERIAL" \
      bash "$case_dir/scripts/run_ts3_rev2_1_body.sh"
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
mkdir -p "$case_dir/docs/evidence/ts3-body-$STAMP-r21/.gate-claimed" "$case_dir/docs/evidence/ts3-body-$STAMP-r21/.session-claimed"
echo "tok" > "$case_dir/docs/evidence/ts3-body-$STAMP-r21/.gate-claimed/token"
(
  cd "$case_dir" || exit 1
  env PATH="$case_dir/mockbin:$PATH" \
      TS3_GATE="$case_dir/mockbin/gate.sh" \
      MOCK_STATE_DIR="$state" \
      MOCK_SERIAL="$SERIAL" \
      TS3_BODY_INSIDE_GATE=1 \
      TS3_BODY_CLAIM_TOKEN="tok" \
      bash "$case_dir/scripts/run_ts3_rev2_1_body.sh"
) > "$BASE/inner_double.out" 2>&1
rc=$?
if [ "$rc" -eq 4 ] && grep -q 'session already used' "$BASE/inner_double.out" &&
   grep -q '^stop_status=93' "$case_dir/docs/evidence/ts3-body-$STAMP-r21/run_utc.txt"; then
    echo "mock_case_inner_double_entry=PASS (rc=$rc)"
else
    echo "mock_case_inner_double_entry=FAIL (rc=$rc)"
    fails=$((fails+1))
fi

if [ "$fails" -eq 0 ]; then
    echo "mock_harness=PASS"
    exit 0
fi
echo "mock_harness=FAIL fails=$fails"
exit 1