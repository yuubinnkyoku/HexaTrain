#!/bin/bash
# B3+R2 ts-3 rev4.3 runner-only 24-step rectangular training-step closed-loop probe
# (Mode 54, ffn_w1 [64,128] then ffn_w2 [128,64]) — schema 0x0C2A5019, stamp 0x0C2A6016.
#
# Binding pre-registration: docs/hmx-v81-ts3-rev4-device-prereg.md.
# Registration rev4.3 (runner-only, preserves rev4.2): same stamp/schema
# (0x0C2A6016 / 0x0C2A5019), same fixtures/predictions/bands and identical
# rev4 binaries (build 0); rev4.2 and earlier registrations, evidence, runners
# and claims remain untouched.  New evidence dir (r43), new claim markers, new
# gate project (hexatrain-ts3rev43) and new private paths.  Lock ownership is
# pinned to the actual parent gate PID ($PPID of this direct Git Bash child),
# the exact ownerid and the project read from the local gate lock file
# ($GATE_DIR/.lock) and every inner adb call goes through one checked wrapper
# (gadb) that re-reads the local lock fields immediately before the command;
# a mismatch fails closed (no adb), invalidates the session and finish never
# touches the device.  gate status is never invoked.  The monitor stop uses
# the rev4.1 stop-flag mechanism (no kill $MON).
# One gate acquisition, one session, one identity call, ONE body run, retry 0.
# All adb calls use -s "$EP" and are made only while the gate is held. The
# owner target serial is pinned by SHA-256 of its ASCII bytes (no newline);
# the raw serial and endpoint never appear in the repository or evidence.
#
# Invocation (after Phase B PASS and with standing approval in force):
#
#   bash scripts/run_ts3_rev4_3_body.sh > docs/evidence/ts3-body-0x0C2A6016-r43/session.txt 2>&1
#
# Revision 4.3: the script first performs the mechanical argument self-check
# and immutable digest checks WITHOUT acquiring the gate.  The committed Phase
# B PASS is then verified BEFORE any claim or gate call, and verified again
# inside the gate.  The gate is always /d/npu-gate/gate.sh (no env override)
# and is run as a CHILD (never exec), so gate acquisition failure is recorded
# by the outer process.  Every exit path (including gate failure) writes stop
# evidence; the gate log is printed for the operator on success and on stops.
set -u
set -o pipefail
export MSYS_NO_PATHCONV=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WT="$(cd "$SCRIPT_DIR/.." && pwd -W 2>/dev/null || pwd)"
STAMP="0x0C2A6016"
SKEL="$WT/build/d8skel/ts3-rev4-body-r1.so"
HOSTEXE="$WT/build/n1host/ts3rev4/hexatrain_hmx_acc_residual_test"
STUB="$WT/build/n1host/libhexatrain_hmx_acc_residual.so"
EXPECT_SHA="e68f30c69de2d8c70c123b0f88b121ff20e18186c6ca6c97759c00c4043ab8a7"
EXPECT_HOST_SHA="ccc794eb687743fe1f8489801419541366b75a91f877a2728790b705e3cddf29"
EXPECT_STUB_SHA="045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1"
PARSER="$SCRIPT_DIR/ts3_top_resumed_parser.sh"
EXPECT_PARSER_SHA="9d180edfce8df0aaa1095f31f6b8a7ff1ad05ba4952f060715bfad4f34b3a9db"
EVID="$WT/docs/evidence/ts3-body-$STAMP-r43"
DEVDIR="/data/local/tmp/ts3rev4"
DEV_EVID="$DEVDIR/evidence/ts3-body-$STAMP-r43"
PROJECT="hexatrain-ts3rev43"
OWNER_SERIAL_SHA="9a0a31113f392038ea998ba828c8f430edc672839741c2036ae6b7aae03da443"
GATE="/d/npu-gate/gate.sh"
GATE_DIR="$(dirname "$GATE")"
LOCK_DIR="$GATE_DIR/.lock"
PRIVATE_DIR="$WT/build/ts3-rev43-private"
LOCK_LOST_FILE="$PRIVATE_DIR/lock-lost"
INSIDE_GATE="${TS3_BODY_INSIDE_GATE:-0}"
# Inherited EP/SER must never be used for cleanup before this process owns the
# endpoint; unset them before any exit handler can run.
unset EP SER
OWNED=0
PINNED_PID=""
PINNED_OWNERID=""
PINNED_PROJECT="$PROJECT"
IN_FINISH=0
# Registered monitor parser (digest-checked in the hash preflight above).
# shellcheck source=ts3_top_resumed_parser.sh
source "$PARSER"

# Serial hash of an ASCII string with no trailing newline.
sha256_ascii() {
    printf '%s' "$1" | sha256sum | cut -d ' ' -f1
}

# Write the section-6 evidence files on every inner exit path.
finish() {
    local rc="$1"
    trap - EXIT
    # A lock ownership loss invalidates the session.
    if [ -e "${LOCK_LOST_FILE:-}" ]; then rc=15; fi
    # Never kill the monitor: if this exit path happens while the background
    # loop is still alive, set the stop flag and wait for the in-flight sample
    # to finish so no top-resumed record is lost.
    if [ "${MON_DONE:-1}" = "0" ] && [ -n "${STOP_FLAG:-}" ]; then
        : > "$STOP_FLAG" 2>/dev/null || true
        wait "${MON:-}" 2>/dev/null || true
        rm -f "$STOP_FLAG" 2>/dev/null || true
    fi
    # Cleanup device read only when the local lock ownership pin still holds;
    # gadb re-reads the lock fields immediately before the command and
    # refuses on mismatch, so no device access happens after a loss.
    IN_FINISH=1
    if [ "$OWNED" = "1" ] && [ -n "${EP:-}" ] && lock_pin_ok; then
        gadb -s "$EP" shell "ls -la $DEV_EVID" > "$EVID/device_dir.txt" 2>&1 || true
    fi
    if [ -e "${LOCK_LOST_FILE:-}" ]; then rc=15; fi
    ownership_append_finish
    {
        echo "end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "stop_status=$rc"
    } >> "$EVID/run_utc.txt" 2>/dev/null || true
    echo "evidence_files:"
    ls -la "$EVID" 2>/dev/null || true
    echo "gate_log=$EVID/gate.log"
    echo "TS3_BODY_SESSION_COMPLETE STOP_STATUS=$rc"
    if [ "$rc" -ne 0 ]; then exit 4; fi
    exit 0
}

finish_on_exit() {
    local rc=$?
    trap - EXIT
    finish "$rc"
}

# Local-file lock ownership pin: the gate writes project/pid/ownerid into
# $GATE_DIR/.lock while holding the lock.  No gate status / adb call is made
# here; this is a pure file read.
lock_pin_ok() {
    local lp lpid lown
    [ -d "$LOCK_DIR" ] || return 1
    [ -n "${PINNED_PID:-}" ] || return 1
    [ -n "${PINNED_OWNERID:-}" ] || return 1
    lp=$(cat "$LOCK_DIR/project" 2>/dev/null | tr -d '\r\n')
    lpid=$(cat "$LOCK_DIR/pid" 2>/dev/null | tr -d '\r\n')
    lown=$(cat "$LOCK_DIR/ownerid" 2>/dev/null | tr -d '\r\n')
    [ "$lp" = "$PINNED_PROJECT" ] && [ "$lpid" = "$PINNED_PID" ] && [ "$lown" = "$PINNED_OWNERID" ]
}

# One checked wrapper for every inner adb call (including the monitor and the
# finish cleanup).  It re-reads the local lock fields immediately before the
# command and fails closed (no adb) on any mismatch.
gadb() {
    local lp lpid lown
    if [ -z "${PINNED_PID:-}" ] || [ -z "${PINNED_OWNERID:-}" ]; then
        : > "${LOCK_LOST_FILE:-/dev/null}" 2>/dev/null || true
        echo "TS3_BODY_STOP lock ownership not pinned before adb" >&2
        if [ "${IN_FINISH:-0}" = "1" ]; then return 70; fi
        exit 70
    fi
    lp=$(cat "$LOCK_DIR/project" 2>/dev/null | tr -d '\r\n')
    lpid=$(cat "$LOCK_DIR/pid" 2>/dev/null | tr -d '\r\n')
    lown=$(cat "$LOCK_DIR/ownerid" 2>/dev/null | tr -d '\r\n')
    if [ "$lp" != "$PINNED_PROJECT" ] || [ "$lpid" != "$PINNED_PID" ] || [ "$lown" != "$PINNED_OWNERID" ]; then
        : > "${LOCK_LOST_FILE:-/dev/null}" 2>/dev/null || true
        echo "TS3_BODY_STOP lock ownership lost before adb" >&2
        if [ "${IN_FINISH:-0}" = "1" ]; then return 70; fi
        exit 70
    fi
    command adb "$@"
}

# Sanitized ownership booleans (no raw pid/ownerid/identifiers).
ownership_booleans() {
    local lp lpid lown
    lp=$(cat "$LOCK_DIR/project" 2>/dev/null | tr -d '\r\n')
    lpid=$(cat "$LOCK_DIR/pid" 2>/dev/null | tr -d '\r\n')
    lown=$(cat "$LOCK_DIR/ownerid" 2>/dev/null | tr -d '\r\n')
    echo "lock_dir_present=$([ -d "$LOCK_DIR" ] && echo 1 || echo 0)"
    echo "lock_project_matches=$([ "$lp" = "$PINNED_PROJECT" ] && echo 1 || echo 0)"
    echo "lock_pid_matches_parent=$([ -n "$PINNED_PID" ] && [ "$lpid" = "$PINNED_PID" ] && echo 1 || echo 0)"
    echo "lock_ownerid_matches_pinned=$([ -n "$PINNED_OWNERID" ] && [ "$lown" = "$PINNED_OWNERID" ] && echo 1 || echo 0)"
    echo "lock_ownerid_matches_parent_pid=$([ -n "$PINNED_PID" ] && printf '%s' "$lown" | grep -Eq "^${PINNED_PID}\\.[0-9]+\$" && echo 1 || echo 0)"
    echo "ownership_ok=$([ -e "${LOCK_LOST_FILE:-}" ] && echo 0 || echo 1)"
}

ownership_append_finish() {
    [ -n "${EVID:-}" ] || return 0
    {
        echo "finish_lock_pin_ok=$(lock_pin_ok && echo 1 || echo 0)"
        echo "finish_lock_lost_marker=$([ -e "${LOCK_LOST_FILE:-}" ] && echo 1 || echo 0)"
    } >> "$EVID/ownership.txt" 2>/dev/null || true
}

require_committed_pass() {
    RECORD="docs/evidence/ts3-body-$STAMP-r43/PREVALIDATION.md"
    [ "$(git -C "$WT" branch --show-current)" = "codex/hmx-ts3-rev42-20270102" ] &&
        git -C "$WT" show "HEAD:$RECORD" | grep -Fx 'phase_b=PASS' >/dev/null &&
        git -C "$WT" diff --quiet HEAD -- scripts/run_ts3_rev4_3_body.sh "$RECORD" || {
        echo "TS3_BODY_STOP missing committed Phase B PASS"
        return 1
    }
}

# ---------------------------------------------------------------------------
# Outer process: argument preflight, immutable hash checks, committed PASS
# check (before any claim or gate), prior-run exclusion, claim token, and
# gate as a child process.
# ---------------------------------------------------------------------------
if [ "$INSIDE_GATE" != "1" ]; then
    CHECK_FILE="$SCRIPT_DIR/run_ts3_rev4_3_body.sh"
    RUN_COUNT=$(grep -Ec '^[[:space:]]*gadb .*\./hexatrain_hmx_acc_residual_test 6 54"' "$CHECK_FILE" || true)
    RUN_LINE=$(grep -nE '^[[:space:]]*gadb .*\./hexatrain_hmx_acc_residual_test 6 54"' "$CHECK_FILE" | head -n 1 || true)
    BAD_LINE=$(grep -nE '^[[:space:]]*(g?adb) .*hexatrain_hmx_acc_residual_test 6 (5[0123]|49)"' "$CHECK_FILE" | head -n 1 || true)
    ALL_RUNS=$(grep -Ec '^[[:space:]]*(g?adb) .*\./hexatrain_hmx_acc_residual_test ' "$CHECK_FILE" || true)
    DIRECT_ADB=$(grep -Ec '^[[:space:]]*adb ' "$CHECK_FILE" || true)
    if [ "$ALL_RUNS" -eq 2 ] && [ "$RUN_COUNT" -eq 1 ] && [ -n "$RUN_LINE" ] && [ -z "$BAD_LINE" ] && [ "$DIRECT_ADB" -eq 0 ]; then
        echo "ts3_runner_preflight=PASS"
        echo "ts3_runner_preflight_expected=./hexatrain_hmx_acc_residual_test 6 54"
        echo "ts3_runner_preflight_checked_line=$RUN_LINE"
        echo "ts3_runner_preflight_old_mode_arguments=absent"
        if [ "${TS3_BODY_PREFLIGHT_ONLY:-0}" = "1" ]; then
            echo "ts3_runner_preflight_only=1 (gate skipped)"
            exit 0
        fi
        for DIGEST in "$EXPECT_SHA" "$EXPECT_HOST_SHA" "$EXPECT_STUB_SHA" "$EXPECT_PARSER_SHA"; do
            if ! printf '%s' "$DIGEST" | grep -Eq '^[0-9a-f]{64}$' || \
               printf '%s' "$DIGEST" | grep -q '^0\{64\}$'; then
                echo "ts3_runner_hash_preflight=FAIL (missing or malformed offline build hash)"
                echo "TS3_BODY_STOP expected digests must be fixed before gate acquisition"
                exit 92
            fi
        done
        for FILE in "$SKEL" "$HOSTEXE" "$STUB" "$PARSER"; do
            case "$FILE" in
                "$SKEL") WANT="$EXPECT_SHA" ;;
                "$HOSTEXE") WANT="$EXPECT_HOST_SHA" ;;
                "$STUB") WANT="$EXPECT_STUB_SHA" ;;
                "$PARSER") WANT="$EXPECT_PARSER_SHA" ;;
            esac
            [ "$(sha256sum "$FILE" | cut -d ' ' -f1)" = "$WANT" ] || exit 92
        done
        echo "ts3_runner_hash_preflight=PASS"
        # Committed Phase B PASS must be verified BEFORE any claim or gate call.
        require_committed_pass || exit 91
        echo "TS3_BODY_PHASE_B_COMMITTED_OK"
        # Outer prior-run exclusion (separate from the inner committed PASS check).
        if [ -e "$EVID/run_utc.txt" ] || [ -e "$EVID/body-stdout.txt" ] ||
           [ -d "$EVID/.gate-claimed" ] || [ -d "$EVID/.session-claimed" ]; then
            echo "TS3_BODY_STOP prior session or claim exists"
            exit 91
        fi
        mkdir -p "$EVID" || exit 93
        mkdir "$EVID/.gate-claimed" || exit 93
        TOKEN="$(printf '%s' "$(date -u +%s%N)-$$-$RANDOM-$RANDOM-$RANDOM" | sha256sum | cut -c1-32)"
        printf '%s\n' "$TOKEN" > "$EVID/.gate-claimed/token" || exit 93
        echo "TS3_BODY_CLAIM_OK"
        export TS3_BODY_INSIDE_GATE=1
        export TS3_BODY_CLAIM_TOKEN="$TOKEN"
        GLOG="$EVID/gate.log"
        bash "$GATE" with --project "$PROJECT" --min-mem 1 -- \
            bash "$CHECK_FILE" "$@" > "$GLOG" 2>&1
        GATE_RC=$?
        echo "gate_log=$GLOG"
        cat "$GLOG" 2>/dev/null || true
        if [ -e "$EVID/run_utc.txt" ]; then
            # The inner process ran and recorded its own stop status.
            printf 'gate_exit_rc=%s\n' "$GATE_RC" > "$EVID/gate_exit_rc.txt" 2>/dev/null || true
            exit "$GATE_RC"
        fi
        # Gate failed before the inner process could record evidence.
        {
            echo "gate_failure_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
            echo "gate_failure_rc=$GATE_RC"
        } > "$EVID/gate_failure.txt" 2>/dev/null || true
        {
            echo "start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
            echo "stamp=$STAMP"
            echo "gate_failure_rc=$GATE_RC"
            echo "stop_status=$GATE_RC"
        } > "$EVID/run_utc.txt" 2>/dev/null || true
        echo "TS3_BODY_GATE_FAILED rc=$GATE_RC"
        echo "TS3_BODY_SESSION_COMPLETE STOP_STATUS=$GATE_RC"
        exit 4
    fi
    echo "ts3_runner_preflight=FAIL"
    echo "ts3_runner_preflight_expected=./hexatrain_hmx_acc_residual_test 6 54"
    echo "ts3_runner_preflight_match_count=$RUN_COUNT"
    echo "ts3_runner_preflight_checked_line=$RUN_LINE"
    echo "ts3_runner_preflight_old_mode_line=$BAD_LINE"
    echo "TS3_BODY_STOP argument preflight failed; gate was not acquired"
    exit 90
fi

# ---------------------------------------------------------------------------
# Inner process (inside the gate).  Everything below writes evidence on every
# exit path; no adb call is made outside the held gate.
# ---------------------------------------------------------------------------
trap finish_on_exit EXIT

echo "=== 0a. committed PASS, claim token and single-use session ==="
require_committed_pass || finish 91
echo "TS3_BODY_PHASE_B_COMMITTED_OK"
[ -d "$EVID/.gate-claimed" ] || finish 93
[ -f "$EVID/.gate-claimed/token" ] || finish 93
[ -n "${TS3_BODY_CLAIM_TOKEN:-}" ] || finish 93
if [ "$(cat "$EVID/.gate-claimed/token")" != "$TS3_BODY_CLAIM_TOKEN" ]; then
    echo "TS3_BODY_STOP claim token mismatch"
    finish 93
fi
echo "TS3_BODY_CLAIM_TOKEN_OK"
mkdir "$EVID/.session-claimed" || { echo "TS3_BODY_STOP session already used"; finish 93; }
{
    echo "start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "stamp=$STAMP"
} > "$EVID/run_utc.txt"

echo "=== 0b. lock ownership pin (local lock file, parent gate PID, no gate status) ==="
LOCK_PROJECT=$(cat "$LOCK_DIR/project" 2>/dev/null | tr -d '\r\n')
LOCK_PID=$(cat "$LOCK_DIR/pid" 2>/dev/null | tr -d '\r\n')
LOCK_OWNERID=$(cat "$LOCK_DIR/ownerid" 2>/dev/null | tr -d '\r\n')
# Pin the actual parent gate PID ($PPID of this direct Git Bash child), the
# exact ownerid and the project.  Fail closed on any mismatch.
PINNED_PROJECT="$PROJECT"
PINNED_PID="$PPID"
PINNED_OWNERID="$LOCK_OWNERID"
mkdir -p "$PRIVATE_DIR" 2>/dev/null || true
rm -f "$LOCK_LOST_FILE" 2>/dev/null || true
{
    echo "parent_pid_nonempty=$([ -n "$PINNED_PID" ] && echo 1 || echo 0)"
    ownership_booleans
} > "$EVID/ownership.txt" 2>/dev/null || true
echo "lock_dir_present=$([ -d "$LOCK_DIR" ] && echo 1 || echo 0) lock_project_matches=$([ "$LOCK_PROJECT" = "$PINNED_PROJECT" ] && echo 1 || echo 0) lock_pid_matches_parent=$([ -n "$PINNED_PID" ] && [ "$LOCK_PID" = "$PINNED_PID" ] && echo 1 || echo 0) lock_ownerid_nonempty=$([ -n "$LOCK_OWNERID" ] && echo 1 || echo 0) lock_ownerid_matches_parent_pid=$(printf '%s' "$LOCK_OWNERID" | grep -Eq "^${PINNED_PID}\\.[0-9]+\$" && echo 1 || echo 0)"
if [ -z "$PINNED_PID" ] || [ -z "$LOCK_OWNERID" ] || [ "$LOCK_PROJECT" != "$PINNED_PROJECT" ] ||
   [ "$LOCK_PID" != "$PINNED_PID" ] ||
   ! printf '%s' "$LOCK_OWNERID" | grep -Eq "^${PINNED_PID}\\.[0-9]+\$" ||
   ! lock_pin_ok; then
    echo "TS3_BODY_STOP lock ownership pin mismatch via local lock file"
    finish 15
fi
OWNED=1
echo "TS3_BODY_LOCK_OK"

echo "=== 0. adb server (inside the gate) ==="
gadb start-server >/dev/null 2>&1 || true
ADB_OK=0
for i in 1 2 3 4 5; do
    if gadb devices >/dev/null 2>&1; then ADB_OK=1; echo "adb_server=OK attempt=$i"; break; fi
    sleep 3
done
if [ "$ADB_OK" -ne 1 ]; then
    echo "TS3_BODY_STOP adb server unavailable"
    finish 14
fi

echo "=== 1. Tier 2 identity (owner serial pinned by SHA-256) ==="
INVENTORY=$(gadb devices | tr -d '\r') || finish 10
mapfile -t ONLINE < <(awk '$2=="device" {print $1}' <<< "$INVENTORY" | LC_ALL=C sort)
[ "${#ONLINE[@]}" -gt 0 ] || finish 10
SER=
EP=
for CANDIDATE in "${ONLINE[@]}"; do
    ID=$(gadb -s "$CANDIDATE" shell getprop ro.serialno | tr -d '\r') || finish 10
    BOOT=$(gadb -s "$CANDIDATE" shell getprop ro.boot.serialno | tr -d '\r') || finish 10
    QEMU=$(gadb -s "$CANDIDATE" shell getprop ro.kernel.qemu | tr -d '\r') || finish 10
    if [ -z "$ID" ] || [ -z "$BOOT" ] || [ -n "$QEMU" ] ||
       [ "$(sha256_ascii "$ID")" != "$OWNER_SERIAL_SHA" ] ||
       [ "$(sha256_ascii "$BOOT")" != "$OWNER_SERIAL_SHA" ]; then
        echo "TS3_BODY_STOP ambiguous identity, emulator or non-owner serial"
        finish 10
    fi
    if [ -n "$SER" ] && [ "$SER" != "$ID" ]; then
        echo "TS3_BODY_STOP ambiguous identity"
        finish 10
    fi
    SER=$ID
    EP=$CANDIDATE
done
[ -n "$EP" ] || finish 10
[ "${#ONLINE[@]}" -eq 1 ] || { echo "TS3_BODY_STOP expected exactly one pinned owner endpoint"; finish 10; }
echo "TS3_BODY_DEVICE_OK online_endpoints=${#ONLINE[@]} serial_pin=owner_sha256_match"

echo "=== 1b. host memory pre-flight ==="
MEMAVAIL_KB=$(gadb -s "$EP" shell "grep MemAvailable /proc/meminfo" | awk '{print $2}' | tr -d '\r')
echo "mem_available_kb=$MEMAVAIL_KB"
if ! [[ "$MEMAVAIL_KB" =~ ^[0-9]+$ ]] || [ "$MEMAVAIL_KB" -lt 1048576 ]; then
    echo "TS3_BODY_STOP memory pressure, MemAvailable=${MEMAVAIL_KB}kB < 1 GB"
    finish 13
fi
echo "TS3_BODY_MEM_OK"

# Fail closed if the Android app, instrumentation or another RPC probe is live.
PROCS=$(gadb -s "$EP" shell ps -A -o NAME | tr -d '\r') || finish 14
if ! grep -qx 'init' <<< "$PROCS" ||
   grep -Eq 'com.yuubinnkyoku.phonelm|hexatrain_hmx|phonelm' <<< "$PROCS"; then
    echo "TS3_BODY_STOP active process or unreadable process list"
    finish 14
fi
echo "TS3_BODY_ACTIVE_RUN_CLEAR"
echo "=== 2. deploy ==="
gadb -s "$EP" shell "mkdir -p $DEVDIR $DEV_EVID" || finish 11
gadb -s "$EP" push "$SKEL" "$DEVDIR/libhexatrain_hmx_acc_residual_skel.so" 2>&1 | tail -1 || finish 11
gadb -s "$EP" push "$STUB" "$DEVDIR/libhexatrain_hmx_acc_residual.so" 2>&1 | tail -1 || finish 11
gadb -s "$EP" push "$HOSTEXE" "$DEVDIR/hexatrain_hmx_acc_residual_test" 2>&1 | tail -1 || finish 11
if [ -e "$LOCK_LOST_FILE" ]; then echo "TS3_BODY_STOP lock ownership lost during deploy"; finish 15; fi
gadb -s "$EP" shell "chmod 755 $DEVDIR/hexatrain_hmx_acc_residual_test"

echo "=== 3. digest ==="
GOT=$(gadb -s "$EP" shell "sha256sum $DEVDIR/libhexatrain_hmx_acc_residual_skel.so" | awk '{print $1}' | tr -d '\r')
echo "device_sha256=$GOT"
echo "expected_sha256=$EXPECT_SHA"
if [ "$GOT" != "$EXPECT_SHA" ]; then
    echo "TS3_BODY_STOP digest mismatch"
    finish 11
fi
GOTH=$(gadb -s "$EP" shell "sha256sum $DEVDIR/hexatrain_hmx_acc_residual_test" | awk '{print $1}' | tr -d '\r')
GOTS=$(gadb -s "$EP" shell "sha256sum $DEVDIR/libhexatrain_hmx_acc_residual.so" | awk '{print $1}' | tr -d '\r')
echo "device_host_sha256=$GOTH expected=$EXPECT_HOST_SHA"
echo "device_stub_sha256=$GOTS expected=$EXPECT_STUB_SHA"
if [ "$GOTH" != "$EXPECT_HOST_SHA" ] || [ "$GOTS" != "$EXPECT_STUB_SHA" ]; then
    echo "TS3_BODY_STOP host/stub digest mismatch"
    finish 11
fi
echo "TS3_BODY_DIGEST_OK"

echo "=== 4. identity ==="
gadb -s "$EP" shell "cd $DEVDIR && LD_LIBRARY_PATH=$DEVDIR ADSP_LIBRARY_PATH=$DEVDIR ./hexatrain_hmx_acc_residual_test 6 30 -strict-build-id" > "$EVID/identity.txt" 2>&1
IDRC=$?
cat "$EVID/identity.txt"
if [ $IDRC -ne 0 ]; then
    echo "TS3_BODY_STOP identity rc=$IDRC"
    finish 12
fi
if ! grep -q "^IDENTITY_OK=PASS" "$EVID/identity.txt"; then
    echo "TS3_BODY_STOP identity did not report PASS"
    finish 12
fi
if ! grep -q "build_id_status=MATCH" "$EVID/identity.txt"; then
    echo "TS3_BODY_STOP build_id_status is not MATCH"
    finish 12
fi
echo "TS3_BODY_IDENTITY_OK"

# Recheck the pinned serial on both properties immediately before the body.
echo "=== 4b. serial pin recheck before body ==="
SER2=$(gadb -s "$EP" shell getprop ro.serialno | tr -d '\r') || finish 10
BOOT2=$(gadb -s "$EP" shell getprop ro.boot.serialno | tr -d '\r') || finish 10
if [ -z "$SER2" ] || [ -z "$BOOT2" ] ||
   [ "$(sha256_ascii "$SER2")" != "$OWNER_SERIAL_SHA" ] ||
   [ "$(sha256_ascii "$BOOT2")" != "$OWNER_SERIAL_SHA" ] ||
   [ "$SER2" != "$SER" ]; then
    echo "TS3_BODY_STOP serial pin recheck failed"
    finish 10
fi
echo "TS3_BODY_SERIAL_RECHECK_OK"

echo "=== 5. TS-3 rev4.3 body (q=6, mode=54), one run, no retry ==="
F="$EVID/body-stdout.txt"
TR="$EVID/top-resumed.txt"
RAW="$PRIVATE_DIR/dumpsys-raw.txt"
STOP_FLAG="$PRIVATE_DIR/monitor.stop"
mkdir -p "$PRIVATE_DIR" 2>/dev/null || true
rm -f "$STOP_FLAG"
: > "$TR"
: > "$RAW"
# Sample one top-resumed observation.  The adb command status and the parser
# status are kept separately; raw device text goes ONLY to the ignored private
# file and never into the committed evidence.
# Record format: <utc>|<OK or ERR:reason>|<adb_rc>|<user>|<component>
sample_once() {
    local ts out rc parsed prc status user comp
    ts=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    out=$(gadb -s "$EP" shell dumpsys activity activities 2>&1)
    rc=$?
    {
        printf '=== ts=%s adb_rc=%s ===\n' "$ts" "$rc"
        printf '%s\n' "$out"
    } >> "$RAW" 2>/dev/null || true
    if [ "$rc" -ne 0 ]; then
        printf '%s|ERR:adb_rc_%s|%s||\n' "$ts" "$rc" "$rc" >> "$TR"
        return 0
    fi
    parsed=$(parse_top_resumed "$out")
    prc=$?
    if [ "$prc" -ne 0 ] || [ "${parsed%%|*}" != "OK" ]; then
        status="${parsed#ERR|}"
        printf '%s|ERR:%s|%s||\n' "$ts" "$status" "$rc" >> "$TR"
        return 0
    fi
    user=$(printf '%s' "$parsed" | cut -d'|' -f2)
    comp=$(printf '%s' "$parsed" | cut -d'|' -f3)
    printf '%s|OK|%s|%s|%s\n' "$ts" "$rc" "$user" "$comp" >> "$TR"
    return 0
}
# Synchronous first sample before the body, validated before the body starts.
# The start timestamp of this first sample is the anchor for the 2-second
# cadence: the next sample is due at first_start + 2 s, so a slow first
# dumpsys does not create a 4-second gap.
FIRST_START_NS=$(date +%s%N)
sample_once
FIRST_LINE=$(head -n 1 "$TR" 2>/dev/null)
FIRST_STATUS=$(printf '%s' "$FIRST_LINE" | cut -d'|' -f2)
FIRST_COMP=$(printf '%s' "$FIRST_LINE" | cut -d'|' -f5)
FIRST_PKG="${FIRST_COMP%%/*}"
if [ -z "$FIRST_LINE" ] || [ "$FIRST_STATUS" != "OK" ] ||
   [ -z "$FIRST_COMP" ] || [ "$FIRST_COMP" = "$FIRST_PKG" ] ||
   [ -z "$FIRST_PKG" ]; then
    echo "TS3_BODY_STOP first top-resumed sample invalid before body"
    STOP_STATUS=6
    printf '%s  ts3-rev4-body-r1.so\n' "$GOT" > "$EVID/skel.sha256"
    finish "$STOP_STATUS"
fi
echo "TS3_BODY_FOCUS_BASELINE package=$FIRST_PKG"
# Foreground monitor: 2-second cadence scheduled against sample start
# timestamps (not sleep-plus-work), single-pass parser.  Raw device text is
# written only to the ignored private raw file.
# The background loop is never killed: it checks the stop flag between samples
# (at the top of the loop after the previous sample and again after the sleep
# before starting a sample), so an in-flight sample_once always runs to
# completion and appends its top-resumed record before the loop exits.
MON_DONE=0
(
  last_start_ns=$FIRST_START_NS
  while true; do
    [ -e "$STOP_FLAG" ] && break
    due_ns=$(( last_start_ns + 2000000000 ))
    now_ns=$(date +%s%N)
    if [ "$due_ns" -gt "$now_ns" ]; then
      wait_s=$(awk -v d="$due_ns" -v n="$now_ns" 'BEGIN { printf "%.3f", (d - n) / 1000000000 }')
      sleep "$wait_s" 2>/dev/null || true
    fi
    [ -e "$STOP_FLAG" ] && break
    last_start_ns=$(date +%s%N)
    sample_once
  done
) &
MON=$!
BODY_START=$(date -u +%Y-%m-%dT%H:%M:%SZ)
gadb -s "$EP" shell "cd $DEVDIR && LD_LIBRARY_PATH=$DEVDIR ADSP_LIBRARY_PATH=$DEVDIR ./hexatrain_hmx_acc_residual_test 6 54" > "$F" 2>&1
RC=$?
BODY_END=$(date -u +%Y-%m-%dT%H:%M:%SZ)
: > "$STOP_FLAG"
wait $MON 2>/dev/null || true
MON_DONE=1
rm -f "$STOP_FLAG" 2>/dev/null || true
if [ -e "$LOCK_LOST_FILE" ]; then echo "TS3_BODY_STOP lock ownership lost during body"; finish 15; fi
sample_once
if [ -e "$LOCK_LOST_FILE" ]; then echo "TS3_BODY_STOP lock ownership lost before final sample"; finish 15; fi
printf '%s\n' "$BODY_START" > "$EVID/body_start_utc.txt"
printf '%s\n' "$BODY_END" > "$EVID/body_end_utc.txt"
echo "TS3_BODY_TOP_RESUMED records=$(wc -l < "$TR") file=$TR"
echo "TS3_BODY_RUN rc=$RC file=$F"
grep '^ts3_' "$F" | grep -v '^ts3_slots=' | grep -v '^ts3_meta=' | sed 's/^/TS3_BODY_/' || true
grep "^ts3_slots=" "$F" | sed 's/^ts3_slots=//' | tr -d '\r' > "$EVID/body-slots.csv" || true
grep "^ts3_meta=" "$F" | sed 's/^ts3_meta=//' | tr -d '\r' > "$EVID/body-meta.csv" || true

STOP_STATUS=0
# Resumed content, focus takeover and 2-second continuity validation,
# including coverage of the body start and end timestamps.  Every sample must
# be OK (adb command success + parse success), same package as the pre-body
# baseline (focus_takeover_count must be 0), with <= 3 s gaps.
TR_OK=1
TR_STAT=$(awk -F'|' -v bstart="$BODY_START" -v bend="$BODY_END" -v expected_pkg="$FIRST_PKG" '
  function epoch(s,   cmd, t) {
    cmd = "date -u -d " s " +%s"
    cmd | getline t
    close(cmd)
    return t
  }
  BEGIN { prev = -1; n = 0; bad = 0; first = -1; last = -1; takeover = 0 }
  {
    if (NF != 5) { bad = 1; next }
    if ($2 != "OK") { bad = 1; next }
    if ($3 !~ /^[0-9]+$/) { bad = 1 }
    if ($4 == "" || $5 == "") { bad = 1 }
    comp = $5
    pkg = comp
    sub(/\/.*/, "", pkg)
    if (comp !~ /\// || pkg == "" || pkg == comp) { bad = 1 }
    if (pkg != expected_pkg) { takeover++ }
    t = epoch($1)
    if (t !~ /^[0-9]+$/) { bad = 1 }
    if (n == 0) first = t
    if (prev >= 0 && t - prev > 3) { bad = 1 }
    if (prev >= 0 && t - prev < 0) { bad = 1 }
    prev = t
    last = t
    n++
  }
  END {
    bs = epoch(bstart); be = epoch(bend)
    if (bs !~ /^[0-9]+$/ || be !~ /^[0-9]+$/) { bad = 1 }
    if (n < 2) { bad = 1 }
    if (first < 0 || last < 0) { bad = 1 }
    if (first > bs) { bad = 1 }
    if (last < be) { bad = 1 }
    if (takeover != 0) { bad = 1 }
    printf "%d %d %d %d\n", n, takeover, bad, first
  }
' "$TR")
set -- $TR_STAT
TR_N=${1:-0}; TR_TAKEOVER=${2:-0}; TR_BAD=${3:-1}
echo "TS3_BODY_MONITOR_SAMPLES n=$TR_N focus_takeover_count=$TR_TAKEOVER"
if [ "$TR_BAD" -ne 0 ]; then
    TR_OK=0
fi
if [ "$TR_OK" -ne 1 ]; then
    echo "TS3_BODY_STOP top-resumed content/adb/parse/takeover or 2s coverage broken"
    STOP_STATUS=6
fi
if [ "$STOP_STATUS" -ne 0 ]; then :
elif ! awk -F, 'NF != 1179648 {exit 1} END {if (NR != 1) exit 1}' "$EVID/body-slots.csv" ||
   ! awk -F, 'NF != 1024 {exit 1} END {if (NR != 1) exit 1}' "$EVID/body-meta.csv"; then
    echo "TS3_BODY_STOP B3_R2_RECT_TRAINSTEP_CONTRACT_FAILED incomplete capture"
    STOP_STATUS=5
elif [ $RC -ne 0 ]; then
    echo "TS3_BODY_STOP body returned rc=$RC; the budget has no retry"
    STOP_STATUS=1
elif ! grep -q "^ts3_contract=PASS" "$F"; then
    echo "TS3_BODY_STOP B3_R2_RECT_TRAINSTEP_CONTRACT_FAILED"
    STOP_STATUS=2
else
    LABEL=$(sed -n 's/^ts3_label=//p' "$F" | head -1 | tr -d '\r')
    case "$LABEL" in
        B3_R2_RECT_TRAINSTEP_OUT_OF_BAND|B3_R2_RECT_TRAINSTEP_WITHIN_PREREG_BAND) ;;
        B3_R2_RECT_TRAINSTEP_CONTRACT_FAILED)
            echo "TS3_BODY_STOP contract label $LABEL"
            STOP_STATUS=2
            ;;
        *)
            echo "TS3_BODY_STOP label '$LABEL' is not a registered terminal class"
            STOP_STATUS=3
            ;;
    esac
fi

printf '%s  ts3-rev4-body-r1.so\n' "$GOT" > "$EVID/skel.sha256"
if [ -e "$LOCK_LOST_FILE" ]; then
    echo "TS3_BODY_STOP lock ownership lost; session invalid"
    finish 15
fi
finish "$STOP_STATUS"