#!/bin/bash
# loss1d-2 rev6 runner (runner-only fix; NOT a retry of r1/rev2 builds): single
# gated HMX B3/R2 NS5 replay of 12 frozen inputs (Mode 56, schema 0x0C2A501B,
# stamp 0x0C2A6018).  Same pinned Mode56 skel/host binaries, fixtures and
# protocol as rev2; fresh rev6 evidence/claim/project/private/devdir paths.
# Fix: identity success uses the versioned shared pure strict identity
# classifier v2 (scripts/loss1d2_identity_helpers_v2.py): explicit allowlist
# of the actual host mode-30 identity lines, each exactly once with expected
# values (q6 mode30 arch81 revision3, both stamps, status MATCH); rejects
# unknown/duplicate/missing lines, signed-negative or standalone status tokens.
# Binding preregistration: docs/hmx-v81-loss1d-2-device-prereg-rev6.md (rev6 runner-only).
#
# Binding pre-registration: docs/hmx-v81-loss1d-2-device-prereg-rev6.md (rev6 runner-only).
# New dedicated branch codex/hmx-loss1d-2-20270102; loss-1c capture-1..11 and
# loss-1c capture-1..11 and ts-3 rev1..rev4.3 and loss1d-1 registrations, evidence, runners and claims remain untouched.
# New rev6 evidence dir, new claim markers, new gate project (hexatrain-loss1d2rev6) and
# new private paths.  Lock ownership is
# pinned to the actual parent gate PID ($PPID of this direct Git Bash child),
# the exact ownerid and the project read from the local gate lock file
# ($GATE_DIR/.lock) and every inner adb call goes through one checked wrapper
# (gadb) that re-reads the local lock fields immediately before the command;
# a mismatch fails closed (no adb), invalidates the session and finish never
# touches the device.  gate status is never invoked.  The monitor stop uses
# the stop-flag mechanism (no kill $MON).
# One gate acquisition, one session, one identity call, ONE body run, retry 0.
# All adb calls use -s "$EP" and are made only while the gate is held. The
# owner target serial is pinned by SHA-256 of its ASCII bytes (no newline);
# the raw serial and endpoint never appear in the repository or evidence.
#
# Invocation (after Phase B PASS and with standing approval in force):
#
#   bash scripts/run_loss1d2_body.sh > docs/evidence/loss1d2-body-0x0C2A6018/session.txt 2>&1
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
# WT is the repo root in Windows drive form (pwd -W at the repo root), used for
# the Windows `python` invocation so the path is accepted with
# MSYS_NO_PATHCONV=1.  No POSIX fallback: a non-drive form stops.
cd "$SCRIPT_DIR/.." || { echo "LOSS1D2REV6_STOP cannot enter repo root"; exit 92; }
WT="$(pwd -W 2>/dev/null)" || WT=""
if ! printf '%s' "$WT" | grep -Eq '^[A-Za-z]:/'; then
    echo "LOSS1D2REV6_STOP WT is not a Windows drive form"
    exit 92
fi
STAMP="0x0C2A6018"
BRANCH="codex/hmx-loss1d-2-20270102"
SKEL="$WT/build/d8skel/loss1d2-body-r1.so"
HOSTEXE="$WT/build/n1host/loss1d2-rev2/hexatrain_hmx_acc_residual_test"
STUB="$WT/build/n1host/libhexatrain_hmx_acc_residual.so"
EXPECT_SHA="0c426abf09b7e1ca3a249595d8f066188408c7c78cbc5a00ec68bb85b3bf08db"
EXPECT_HOST_SHA="251df05145cdc2ac1bb38b3b67c460d8e3abf056ab113d3747c56f25a83f76dc"
EXPECT_STUB_SHA="045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1"
PARSER="$SCRIPT_DIR/ts3_top_resumed_parser.sh"
EXPECT_PARSER_SHA="9d180edfce8df0aaa1095f31f6b8a7ff1ad05ba4952f060715bfad4f34b3a9db"
REPORT_PARSER="$WT/scripts/loss1d2_parse_report.py"
EXPECT_REPORT_PARSER_SHA="eb64128d0fd308ab59f3bbb672746d7ce62754911b03049de2a8f7f34a2d1481"
HELPERS="$WT/scripts/loss1d2_active_helpers.py"
EXPECT_HELPERS_SHA="debe305f20425c4ceb804560a6b4dce15127090d7f5e2106c3e0ea72d53edca4"
IDENTITY_HELPERS="$WT/scripts/loss1d2_identity_helpers_v2.py"
EXPECT_IDENTITY_HELPERS_SHA="6603d893cc9a4d974ba53700f6651effb1bda978390d3c5132775fa3344fdd06"
# Prior mode55 (loss1d-1) build hashes that must NEVER be reused for mode56:
MODE55_SKEL_SHA="9054f7dc7a7dcd2cfa64cba2d74f53f8ac25a5e9d0a497f6d28f17b2090a3385"
MODE55_HOST_SHA="3c932a99a68aead369a9cc5b985c599e465dba7b104c662627f2dbc2ff551ad8"
EVID="$WT/docs/evidence/loss1d2-rev6-body-$STAMP"
DEVDIR="/data/local/tmp/loss1d2rev6"
DEV_EVID="$DEVDIR/evidence/loss1d2-rev6-body-$STAMP"
PROJECT="hexatrain-loss1d2rev6"
OWNER_SERIAL_SHA="9a0a31113f392038ea998ba828c8f430edc672839741c2036ae6b7aae03da443"
GATE="/d/npu-gate/gate.sh"
GATE_DIR="$(dirname "$GATE")"
LOCK_DIR="$GATE_DIR/.lock"
PRIVATE_DIR="$WT/build/loss1d2-rev6-private"
LOCK_LOST_FILE="$PRIVATE_DIR/lock-lost"
INSIDE_GATE="${LOSS1D2REV6_INSIDE_GATE:-0}"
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
        echo "end_utc=$(TZ=UTC printf '%(%Y-%m-%dT%H:%M:%SZ)T' "$(printf '%(%s)T' -1)")"
        echo "stop_status=$rc"
    } >> "$EVID/run_utc.txt" 2>/dev/null || true
    echo "evidence_files:"
    ls -la "$EVID" 2>/dev/null || true
    echo "gate_log=$EVID/gate.log"
    echo "LOSS1D2REV6_SESSION_COMPLETE STOP_STATUS=$rc"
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
# Bash-builtin lock field reader (no cat/tr subprocesses on the hot path).
# Reads the COMPLETE raw file with the `read` builtin; a NUL byte makes
# `read -d ''` return 0, only a normal EOF (rc=1) is accepted.  The file must
# be a readable regular non-symlink, non-empty, without CR or multiline.
lock_read_field() {
    local path="$1" content="" rrc=0
    LOCK_FIELD_VALUE=""
    [ -f "$path" ] || return 1
    [ ! -L "$path" ] || return 1
    [ -r "$path" ] || return 1
    IFS= read -r -d '' content < "$path"; rrc=$?
    [ "$rrc" -eq 1 ] || return 1
    [ -n "$content" ] || return 1
    case "$content" in
        *$'\r'*) return 1 ;;
    esac
    content="${content%$'\n'}"
    case "$content" in
        *$'\n'*) return 1 ;;
    esac
    [ -n "$content" ] || return 1
    LOCK_FIELD_VALUE="$content"
    return 0
}

lock_pin_ok() {
    local lp lpid lown
    [ -d "$LOCK_DIR" ] || return 1
    [ -n "${PINNED_PID:-}" ] || return 1
    [ -n "${PINNED_OWNERID:-}" ] || return 1
    if lock_read_field "$LOCK_DIR/project"; then lp="$LOCK_FIELD_VALUE"; else lp=""; fi
    if lock_read_field "$LOCK_DIR/pid"; then lpid="$LOCK_FIELD_VALUE"; else lpid=""; fi
    if lock_read_field "$LOCK_DIR/ownerid"; then lown="$LOCK_FIELD_VALUE"; else lown=""; fi
    [ "$lp" = "$PINNED_PROJECT" ] && [ "$lpid" = "$PINNED_PID" ] && [ "$lown" = "$PINNED_OWNERID" ]
}

# One checked wrapper for every inner adb call (including the monitor and the
# finish cleanup).  It re-reads the local lock fields immediately before the
# command and fails closed (no adb) on any mismatch.
# Pure dispatch predicate: sticky loss marker + exact three pins.  Returns 0
# only when NO loss marker exists and all three lock fields exactly match the
# pinned values.  The marker is checked before pins AND after pins (a
# concurrent loss can never be undone by a later pin restoration).  Never
# clears the marker.  No adb, no gate status.
gadb_precheck() {
    local lp lpid lown
    if [ -e "${LOCK_LOST_FILE:-}" ]; then return 2; fi
    if [ -z "${PINNED_PID:-}" ] || [ -z "${PINNED_OWNERID:-}" ]; then return 3; fi
    if lock_read_field "$LOCK_DIR/project"; then lp="$LOCK_FIELD_VALUE"; else lp=""; fi
    if lock_read_field "$LOCK_DIR/pid"; then lpid="$LOCK_FIELD_VALUE"; else lpid=""; fi
    if lock_read_field "$LOCK_DIR/ownerid"; then lown="$LOCK_FIELD_VALUE"; else lown=""; fi
    if [ "$lp" != "$PINNED_PROJECT" ] || [ "$lpid" != "$PINNED_PID" ] || [ "$lown" != "$PINNED_OWNERID" ]; then
        return 4
    fi
    if [ -e "${LOCK_LOST_FILE:-}" ]; then return 2; fi
    return 0
}

gadb() {
    local prc=0
    gadb_precheck || prc=$?
    if [ "$prc" -eq 2 ]; then
        : > "${LOCK_LOST_FILE:-/dev/null}" 2>/dev/null || true
        echo "LOSS1D2REV6_STOP sticky lock loss marker present before adb" >&2
        if [ "${IN_FINISH:-0}" = "1" ]; then return 70; fi
        exit 70
    fi
    if [ "$prc" -eq 3 ]; then
        : > "${LOCK_LOST_FILE:-/dev/null}" 2>/dev/null || true
        echo "LOSS1D2REV6_STOP lock ownership not pinned before adb" >&2
        if [ "${IN_FINISH:-0}" = "1" ]; then return 70; fi
        exit 70
    fi
    if [ "$prc" -ne 0 ]; then
        : > "${LOCK_LOST_FILE:-/dev/null}" 2>/dev/null || true
        echo "LOSS1D2REV6_STOP lock ownership lost before adb" >&2
        if [ "${IN_FINISH:-0}" = "1" ]; then return 70; fi
        exit 70
    fi
    command adb "$@"
}

# Sanitized ownership booleans (no raw pid/ownerid/identifiers).
ownership_booleans() {
    local lp lpid lown
    if lock_read_field "$LOCK_DIR/project"; then lp="$LOCK_FIELD_VALUE"; else lp=""; fi
    if lock_read_field "$LOCK_DIR/pid"; then lpid="$LOCK_FIELD_VALUE"; else lpid=""; fi
    if lock_read_field "$LOCK_DIR/ownerid"; then lown="$LOCK_FIELD_VALUE"; else lown=""; fi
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
    RECORD="docs/evidence/loss1d2-rev6-body-0x0C2A6018/PHASE_B.md"
    [ "$(git -C "$WT" branch --show-current)" = "$BRANCH" ] &&
        git -C "$WT" show "HEAD:$RECORD" | grep -Fx 'phase_b=PASS' >/dev/null &&
        git -C "$WT" diff --quiet HEAD -- scripts/run_loss1d2_rev6_body.sh "$RECORD" || {
        echo "LOSS1D2REV6_STOP missing committed Phase B PASS"
        return 1
    }
}

# ---------------------------------------------------------------------------
# Outer process: argument preflight, immutable hash checks, committed PASS
# check (before any claim or gate), prior-run exclusion, claim token, and
# gate as a child process.
# ---------------------------------------------------------------------------
if [ "$INSIDE_GATE" != "1" ]; then
    CHECK_FILE="$SCRIPT_DIR/run_loss1d2_rev6_body.sh"
    RUN_COUNT=$(grep -Ec '^[[:space:]]*gadb .*\./hexatrain_hmx_acc_residual_test 6 56"' "$CHECK_FILE" || true)
    RUN_LINE=$(grep -nE '^[[:space:]]*gadb .*\./hexatrain_hmx_acc_residual_test 6 56"' "$CHECK_FILE" | head -n 1 || true)
    BAD_LINE=$(grep -nE '^[[:space:]]*(g?adb) .*hexatrain_hmx_acc_residual_test 6 (5[0-5]|49)"' "$CHECK_FILE" | head -n 1 || true)
    ALL_RUNS=$(grep -Ec '^[[:space:]]*(g?adb) .*\./hexatrain_hmx_acc_residual_test ' "$CHECK_FILE" || true)
    DIRECT_ADB=$(grep -Ec '^[[:space:]]*adb ' "$CHECK_FILE" || true)
    if [ "$ALL_RUNS" -eq 2 ] && [ "$RUN_COUNT" -eq 1 ] && [ -n "$RUN_LINE" ] && [ -z "$BAD_LINE" ] && [ "$DIRECT_ADB" -eq 0 ]; then
        echo "loss1d2rev6_runner_preflight=PASS"
        echo "loss1d2rev6_runner_preflight_expected=./hexatrain_hmx_acc_residual_test 6 56"
        echo "loss1d2rev6_runner_preflight_checked_line=$RUN_LINE"
        echo "loss1d2rev6_runner_preflight_old_mode_arguments=absent"
        if [ "${LOSS1D2REV6_PREFLIGHT_ONLY:-0}" = "1" ]; then
            echo "loss1d2rev6_runner_preflight_only=1 (gate skipped)"
            exit 0
        fi
        for DIGEST in "$EXPECT_SHA" "$EXPECT_HOST_SHA" "$EXPECT_STUB_SHA" "$EXPECT_PARSER_SHA" "$EXPECT_REPORT_PARSER_SHA" "$EXPECT_HELPERS_SHA" "$EXPECT_IDENTITY_HELPERS_SHA"; do
            if ! printf '%s' "$DIGEST" | grep -Eq '^[0-9a-f]{64}$' || \
               printf '%s' "$DIGEST" | grep -q '^0\{64\}$'; then
                echo "loss1d2rev6_runner_hash_preflight=FAIL (missing or malformed offline build hash)"
                echo "LOSS1D2REV6_STOP expected digests must be fixed before gate acquisition"
                exit 92
            fi
        done
        if [ "$EXPECT_SHA" = "$MODE55_SKEL_SHA" ] || [ "$EXPECT_HOST_SHA" = "$MODE55_HOST_SHA" ]; then
            echo "loss1d2rev6_runner_hash_preflight=FAIL (stale mode55 build hash; actual mode56 build required)"
            exit 92
        fi
        for FILE in "$SKEL" "$HOSTEXE" "$STUB" "$PARSER" "$REPORT_PARSER" "$HELPERS" "$IDENTITY_HELPERS"; do
            case "$FILE" in
                "$SKEL") WANT="$EXPECT_SHA" ;;
                "$HOSTEXE") WANT="$EXPECT_HOST_SHA" ;;
                "$STUB") WANT="$EXPECT_STUB_SHA" ;;
                "$PARSER") WANT="$EXPECT_PARSER_SHA" ;;
                "$REPORT_PARSER") WANT="$EXPECT_REPORT_PARSER_SHA" ;;
                "$HELPERS") WANT="$EXPECT_HELPERS_SHA" ;;
                "$IDENTITY_HELPERS") WANT="$EXPECT_IDENTITY_HELPERS_SHA" ;;
            esac
            [ "$(sha256sum "$FILE" | cut -d ' ' -f1)" = "$WANT" ] || exit 92
        done
        echo "loss1d2rev6_runner_hash_preflight=PASS"
        # Committed Phase B PASS must be verified BEFORE any claim or gate call.
        require_committed_pass || exit 91
        echo "LOSS1D2REV6_PHASE_B_COMMITTED_OK"
        # Outer prior-run exclusion (separate from the inner committed PASS check).
        if [ -e "$EVID/run_utc.txt" ] || [ -e "$EVID/body-stdout.txt" ] ||
           [ -d "$EVID/.gate-claimed" ] || [ -d "$EVID/.session-claimed" ]; then
            echo "LOSS1D2REV6_STOP prior session or claim exists"
            exit 91
        fi
        mkdir -p "$EVID" || exit 93
        mkdir "$EVID/.gate-claimed" || exit 93
        TOKEN="$(printf '%s' "$(date -u +%s%N)-$$-$RANDOM-$RANDOM-$RANDOM" | sha256sum | cut -c1-32)"
        printf '%s\n' "$TOKEN" > "$EVID/.gate-claimed/token" || exit 93
        echo "LOSS1D2REV6_CLAIM_OK"
        export LOSS1D2REV6_INSIDE_GATE=1
        export LOSS1D2REV6_CLAIM_TOKEN="$TOKEN"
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
        echo "LOSS1D2REV6_GATE_FAILED rc=$GATE_RC"
        echo "LOSS1D2REV6_SESSION_COMPLETE STOP_STATUS=$GATE_RC"
        exit 4
    fi
    echo "loss1d2rev6_runner_preflight=FAIL"
    echo "loss1d2rev6_runner_preflight_expected=./hexatrain_hmx_acc_residual_test 6 56"
    echo "loss1d2rev6_runner_preflight_match_count=$RUN_COUNT"
    echo "loss1d2rev6_runner_preflight_checked_line=$RUN_LINE"
    echo "loss1d2rev6_runner_preflight_old_mode_line=$BAD_LINE"
    echo "LOSS1D2REV6_STOP argument preflight failed; gate was not acquired"
    exit 90
fi

# ---------------------------------------------------------------------------
# Inner process (inside the gate).  Everything below writes evidence on every
# exit path; no adb call is made outside the held gate.
# ---------------------------------------------------------------------------
trap finish_on_exit EXIT

echo "=== 0a. committed PASS, claim token and single-use session ==="
require_committed_pass || finish 91
echo "LOSS1D2REV6_PHASE_B_COMMITTED_OK"
[ -d "$EVID/.gate-claimed" ] || finish 93
[ -f "$EVID/.gate-claimed/token" ] || finish 93
[ -n "${LOSS1D2REV6_CLAIM_TOKEN:-}" ] || finish 93
if [ "$(cat "$EVID/.gate-claimed/token")" != "$LOSS1D2REV6_CLAIM_TOKEN" ]; then
    echo "LOSS1D2REV6_STOP claim token mismatch"
    finish 93
fi
echo "LOSS1D2REV6_CLAIM_TOKEN_OK"
mkdir "$EVID/.session-claimed" || { echo "LOSS1D2REV6_STOP session already used"; finish 93; }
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
# A prior sticky loss marker is never cleared: stale private state is rejected.
if [ -e "$LOCK_LOST_FILE" ]; then
    echo "LOSS1D2REV6_STOP stale private lock-lost marker present"
    finish 15
fi
{
    echo "parent_pid_nonempty=$([ -n "$PINNED_PID" ] && echo 1 || echo 0)"
    ownership_booleans
} > "$EVID/ownership.txt" 2>/dev/null || true
echo "lock_dir_present=$([ -d "$LOCK_DIR" ] && echo 1 || echo 0) lock_project_matches=$([ "$LOCK_PROJECT" = "$PINNED_PROJECT" ] && echo 1 || echo 0) lock_pid_matches_parent=$([ -n "$PINNED_PID" ] && [ "$LOCK_PID" = "$PINNED_PID" ] && echo 1 || echo 0) lock_ownerid_nonempty=$([ -n "$LOCK_OWNERID" ] && echo 1 || echo 0) lock_ownerid_matches_parent_pid=$(printf '%s' "$LOCK_OWNERID" | grep -Eq "^${PINNED_PID}\\.[0-9]+\$" && echo 1 || echo 0)"
if [ -z "$PINNED_PID" ] || [ -z "$LOCK_OWNERID" ] || [ "$LOCK_PROJECT" != "$PINNED_PROJECT" ] ||
   [ "$LOCK_PID" != "$PINNED_PID" ] ||
   ! printf '%s' "$LOCK_OWNERID" | grep -Eq "^${PINNED_PID}\\.[0-9]+\$" ||
   ! lock_pin_ok; then
    echo "LOSS1D2REV6_STOP lock ownership pin mismatch via local lock file"
    finish 15
fi
OWNED=1
echo "LOSS1D2REV6_LOCK_OK"

echo "=== 0. adb server (inside the gate) ==="
gadb start-server >/dev/null 2>&1 || true
ADB_OK=0
for i in 1 2 3 4 5; do
    if gadb devices >/dev/null 2>&1; then ADB_OK=1; echo "adb_server=OK attempt=$i"; break; fi
    sleep 3
done
if [ "$ADB_OK" -ne 1 ]; then
    echo "LOSS1D2REV6_STOP adb server unavailable"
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
        echo "LOSS1D2REV6_STOP ambiguous identity, emulator or non-owner serial"
        finish 10
    fi
    if [ -n "$SER" ] && [ "$SER" != "$ID" ]; then
        echo "LOSS1D2REV6_STOP ambiguous identity"
        finish 10
    fi
    SER=$ID
    EP=$CANDIDATE
done
[ -n "$EP" ] || finish 10
[ "${#ONLINE[@]}" -eq 1 ] || { echo "LOSS1D2REV6_STOP expected exactly one pinned owner endpoint"; finish 10; }
echo "LOSS1D2REV6_DEVICE_OK online_endpoints=${#ONLINE[@]} serial_pin=owner_sha256_match"

echo "=== 1b. host memory pre-flight ==="
MEMAVAIL_KB=$(gadb -s "$EP" shell "grep MemAvailable /proc/meminfo" | awk '{print $2}' | tr -d '\r')
echo "mem_available_kb=$MEMAVAIL_KB"
if ! [[ "$MEMAVAIL_KB" =~ ^[0-9]+$ ]] || [ "$MEMAVAIL_KB" -lt 1048576 ]; then
    echo "LOSS1D2REV6_STOP memory pressure, MemAvailable=${MEMAVAIL_KB}kB < 1 GB"
    finish 13
fi
echo "LOSS1D2REV6_MEM_OK"

# Fail closed if the Android app, instrumentation or another RPC probe is live.
# Uses the shared pure production classifier (scripts/loss1d2_active_helpers.py).
PROCS=$(gadb -s "$EP" shell ps -A -o NAME | tr -d '\r') || { echo "LOSS1D2REV6_STOP process list unreadable"; finish 14; }
printf '%s\n' "$PROCS" > "$PRIVATE_DIR/procs.txt" || finish 14
case "$(python "$HELPERS" procs "$PRIVATE_DIR/procs.txt" 2>&1 | tr -d '\r')" in
    CLEAR) : ;;
    ACTIVE) echo "LOSS1D2REV6_STOP active process present"; finish 14 ;;
    *) echo "LOSS1D2REV6_STOP active process state unknown"; finish 14 ;;
esac
# pidof: exact single PIDOF_RC frame; rc 1 + no pids -> ABSENT; anything else
# (duplicate/conflicting rc, pids with rc 1, extra text, timeout) -> stop.
for P in com.yuubinnkyoku.phonelm com.yuubinnkyoku.phonelm.test; do
    PIDOUT=$(gadb -s "$EP" shell "pidof $P; echo PIDOF_RC=\$?" | tr -d '\r') || { echo "LOSS1D2REV6_STOP pidof transport error for $P"; finish 14; }
    printf '%s\n' "$PIDOUT" > "$PRIVATE_DIR/pidof.txt" || finish 14
    case "$(python "$HELPERS" pidof "$PRIVATE_DIR/pidof.txt" 2>&1 | tr -d '\r')" in
        ABSENT) : ;;
        ACTIVE) echo "LOSS1D2REV6_STOP active process present for $P"; finish 14 ;;
        *) echo "LOSS1D2REV6_STOP pidof unknown result for $P"; finish 14 ;;
    esac
done
# Services: anchored ACTIVITY MANAGER SERVICES header; reject Permission Denial
# / error / exception / timeout / truncation; ServiceRecord/packageName -> stop.
SERVICES=$(gadb -s "$EP" shell "dumpsys activity services com.yuubinnkyoku.phonelm" 2>&1 | tr -d '\r') || { echo "LOSS1D2REV6_STOP services unreadable"; finish 14; }
printf '%s\n' "$SERVICES" > "$PRIVATE_DIR/services.txt" || finish 14
case "$(python "$HELPERS" services "$PRIVATE_DIR/services.txt" com.yuubinnkyoku.phonelm 2>&1 | tr -d '\r')" in
    CLEAR) : ;;
    ACTIVE) echo "LOSS1D2REV6_STOP active app service present"; finish 14 ;;
    *) echo "LOSS1D2REV6_STOP services output unrecognized or error (unknown)"; finish 14 ;;
esac
echo "LOSS1D2REV6_ACTIVE_RUN_CLEAR"
echo "=== 2. deploy ==="
gadb -s "$EP" shell "mkdir -p $DEVDIR $DEV_EVID" || finish 11
gadb -s "$EP" push "$SKEL" "$DEVDIR/libhexatrain_hmx_acc_residual_skel.so" 2>&1 | tail -1 || finish 11
gadb -s "$EP" push "$STUB" "$DEVDIR/libhexatrain_hmx_acc_residual.so" 2>&1 | tail -1 || finish 11
gadb -s "$EP" push "$HOSTEXE" "$DEVDIR/hexatrain_hmx_acc_residual_test" 2>&1 | tail -1 || finish 11
if [ -e "$LOCK_LOST_FILE" ]; then echo "LOSS1D2REV6_STOP lock ownership lost during deploy"; finish 15; fi
gadb -s "$EP" shell "chmod 755 $DEVDIR/hexatrain_hmx_acc_residual_test" || { echo "LOSS1D2REV6_STOP chmod failed"; finish 11; }

echo "=== 3. digest ==="
GOT=$(gadb -s "$EP" shell "sha256sum $DEVDIR/libhexatrain_hmx_acc_residual_skel.so" | awk '{print $1}' | tr -d '\r')
echo "device_sha256=$GOT"
echo "expected_sha256=$EXPECT_SHA"
if [ "$GOT" != "$EXPECT_SHA" ]; then
    echo "LOSS1D2REV6_STOP digest mismatch"
    finish 11
fi
GOTH=$(gadb -s "$EP" shell "sha256sum $DEVDIR/hexatrain_hmx_acc_residual_test" | awk '{print $1}' | tr -d '\r')
GOTS=$(gadb -s "$EP" shell "sha256sum $DEVDIR/libhexatrain_hmx_acc_residual.so" | awk '{print $1}' | tr -d '\r')
echo "device_host_sha256=$GOTH expected=$EXPECT_HOST_SHA"
echo "device_stub_sha256=$GOTS expected=$EXPECT_STUB_SHA"
if [ "$GOTH" != "$EXPECT_HOST_SHA" ] || [ "$GOTS" != "$EXPECT_STUB_SHA" ]; then
    echo "LOSS1D2REV6_STOP host/stub digest mismatch"
    finish 11
fi
echo "LOSS1D2REV6_DIGEST_OK"

echo "=== 4. identity ==="
gadb -s "$EP" shell "cd $DEVDIR && LD_LIBRARY_PATH=$DEVDIR ADSP_LIBRARY_PATH=$DEVDIR ./hexatrain_hmx_acc_residual_test 6 30 -strict-build-id" > "$EVID/identity.txt" 2>&1
IDRC=$?
cat "$EVID/identity.txt"
if [ $IDRC -ne 0 ]; then
    echo "LOSS1D2REV6_STOP identity rc=$IDRC"
    finish 12
fi
# Strict identity success: the shared pure identity classifier verifies the
# unique complete build line (both expected stamp values + status MATCH),
# dsp_identity=MATCH, IDENTITY_OK=PASS, identity_status=0; rejects
# contradictory / duplicate / absent lines (CRLF normalized).
IDCLASS=$(python "$IDENTITY_HELPERS" "$EVID/identity.txt" "$STAMP" 2>&1 | tr -d '\r')
IDCLSRC=$?
if [ "$IDCLSRC" -ne 0 ] || [ "$IDCLASS" != "PASS" ]; then
    echo "LOSS1D2REV6_STOP identity classifier: $IDCLASS"
    finish 12
fi
echo "LOSS1D2REV6_IDENTITY_OK"

# Recheck the pinned serial on both properties immediately before the body.
echo "=== 4b. serial pin recheck before body ==="
SER2=$(gadb -s "$EP" shell getprop ro.serialno | tr -d '\r') || finish 10
BOOT2=$(gadb -s "$EP" shell getprop ro.boot.serialno | tr -d '\r') || finish 10
if [ -z "$SER2" ] || [ -z "$BOOT2" ] ||
   [ "$(sha256_ascii "$SER2")" != "$OWNER_SERIAL_SHA" ] ||
   [ "$(sha256_ascii "$BOOT2")" != "$OWNER_SERIAL_SHA" ] ||
   [ "$SER2" != "$SER" ]; then
    echo "LOSS1D2REV6_STOP serial pin recheck failed"
    finish 10
fi
echo "LOSS1D2REV6_SERIAL_RECHECK_OK"

echo "=== 5. loss1d-2 body (q=6, mode=56), one run, no retry ==="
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
utc_iso_us() {
    local us="$1" sec frac
    sec=$(( us / 1000000 ))
    frac=$(( us % 1000000 ))
    TZ=UTC printf '%(%Y-%m-%dT%H:%M:%S)T' "$sec"
    printf '.%06dZ' "$frac"
}

now_us_from() {
    local rt="$1"
    case "$rt" in
        [0-9]*.[0-9][0-9][0-9][0-9][0-9][0-9]|[0-9]*,[0-9][0-9][0-9][0-9][0-9][0-9]) ;;
        *) return 1 ;;
    esac
    rt="${rt//[.,]/}"
    case "$rt" in
        ''|*[!0-9]*) return 1 ;;
    esac
    if [ "$rt" -le 0 ] 2>/dev/null; then return 1; fi
    printf '%s' "$rt"
    return 0
}

now_us() {
    now_us_from "${EPOCHREALTIME:-}"
}

sample_once() {
    local us ts out rc parsed prc status user comp rest
    us=$(now_us) || return 1
    ts=$(utc_iso_us "$us")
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
    IFS='|' read -r _ user comp rest <<< "$parsed"
    printf '%s|OK|%s|%s|%s\n' "$ts" "$rc" "$user" "$comp" >> "$TR"
    return 0
}
# Synchronous first sample before the body, validated before the body starts.
# The start timestamp of this first sample is the anchor for the 2-second
# cadence: the next sample is due at first_start + 2 s, so a slow first
# dumpsys does not create a 4-second gap.
FIRST_START_US=$(now_us) || { echo "LOSS1D2REV6_STOP invalid EPOCHREALTIME at first sample"; finish 6; }
sample_once || { echo "LOSS1D2REV6_STOP first sample timing invalid"; finish 6; }
FIRST_LINE=""
IFS= read -r FIRST_LINE < "$TR" || true
FIRST_STATUS=""; FIRST_COMP=""
if [ -n "$FIRST_LINE" ]; then
    IFS='|' read -r _ FIRST_STATUS _ _ FIRST_COMP _ <<< "$FIRST_LINE"
fi
FIRST_PKG="${FIRST_COMP%%/*}"
if [ -z "$FIRST_LINE" ] || [ "$FIRST_STATUS" != "OK" ] ||
   [ -z "$FIRST_COMP" ] || [ "$FIRST_COMP" = "$FIRST_PKG" ] ||
   [ -z "$FIRST_PKG" ]; then
    echo "LOSS1D2REV6_STOP first top-resumed sample invalid before body"
    STOP_STATUS=6
    printf '%s  loss1d2-body-r1.so\n' "$GOT" > "$EVID/skel.sha256"
    finish "$STOP_STATUS"
fi
echo "LOSS1D2REV6_FOCUS_BASELINE package=$FIRST_PKG"
# Foreground monitor: 2-second cadence scheduled against sample start
# timestamps (not sleep-plus-work), single-pass parser.  Raw device text is
# written only to the ignored private raw file.
# The background loop is never killed: it checks the stop flag between samples
# (at the top of the loop after the previous sample and again after the sleep
# before starting a sample), so an in-flight sample_once always runs to
# completion and appends its top-resumed record before the loop exits.
MON_DONE=0
(
  last_start_us=$FIRST_START_US
  while true; do
    [ -e "$STOP_FLAG" ] && break
    due_us=$(( last_start_us + 2000000 ))
    now_now_us=$(now_us) || break
    if [ "$due_us" -gt "$now_now_us" ]; then
      wait_us=$(( due_us - now_now_us ))
      sleep_s=$(printf '%d.%06d' $(( wait_us / 1000000 )) $(( wait_us % 1000000 )))
      sleep "$sleep_s" 2>/dev/null || true
    fi
    [ -e "$STOP_FLAG" ] && break
    last_start_us=$(now_us) || break
    sample_once || break
  done
) &
MON=$!
BODY_START_US=$(now_us) || { echo "LOSS1D2REV6_STOP invalid EPOCHREALTIME at body start"; finish 6; }
BODY_START=$(utc_iso_us "$BODY_START_US")
gadb -s "$EP" shell "cd $DEVDIR && LD_LIBRARY_PATH=$DEVDIR ADSP_LIBRARY_PATH=$DEVDIR ./hexatrain_hmx_acc_residual_test 6 56" > "$F" 2>&1
RC=$?
BODY_END_US=$(now_us) || { echo "LOSS1D2REV6_STOP invalid EPOCHREALTIME at body end"; finish 6; }
if [ "$BODY_END_US" -lt "$BODY_START_US" ]; then
    echo "LOSS1D2REV6_STOP body end timestamp precedes start"
    finish 6
fi
BODY_END=$(utc_iso_us "$BODY_END_US")
: > "$STOP_FLAG"
wait $MON 2>/dev/null || true
MON_DONE=1
rm -f "$STOP_FLAG" 2>/dev/null || true
if [ -e "$LOCK_LOST_FILE" ]; then echo "LOSS1D2REV6_STOP lock ownership lost during body"; finish 15; fi
sample_once
if [ -e "$LOCK_LOST_FILE" ]; then echo "LOSS1D2REV6_STOP lock ownership lost before final sample"; finish 15; fi
printf '%s\n' "$BODY_START" > "$EVID/body_start_utc.txt"
printf '%s\n' "$BODY_END" > "$EVID/body_end_utc.txt"
echo "LOSS1D2REV6_TOP_RESUMED records=$(wc -l < "$TR") file=$TR"
echo "LOSS1D2REV6_RUN rc=$RC file=$F"
grep '^loss1d2_' "$F" | grep -v '^loss1d2_slots=' | grep -v '^loss1d2_meta=' | sed 's/^/LOSS1D2REV6_/' || true
grep "^loss1d2_slots=" "$F" | sed 's/^loss1d2_slots=//' | tr -d '\r' > "$EVID/body-slots.csv" || true
grep "^loss1d2_meta=" "$F" | sed 's/^loss1d2_meta=//' | tr -d '\r' > "$EVID/body-meta.csv" || true

STOP_STATUS=0
# Resumed content, focus takeover and 2-second continuity validation,
# including coverage of the body start and end timestamps.  Every sample must
# be OK (adb command success + parse success), same package as the pre-body
# baseline (focus_takeover_count must be 0), with <= 3 s gaps.
TR_OK=1
# Pure-bash monitor decision: subsecond UTC timestamps, 2 s target, EVERY
# interval <= 3000000 us, no time regression, coverage of body start/end,
# focus takeover 0, n >= 2, OK line rc exactly 0.
iso_to_epoch_us() {
    local s="$1" base frac="" y mo d h mi se
    case "$s" in
        [0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]T[0-9][0-9]:[0-9][0-9]:[0-9][0-9]Z) base="${s%Z}"; frac="000000" ;;
        [0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]T[0-9][0-9]:[0-9][0-9]:[0-9][0-9].[0-9][0-9][0-9][0-9][0-9][0-9]Z)
            base="${s%Z}"; frac="${base##*.}"; base="${base%.*}" ;;
        *) return 1 ;;
    esac
    y="${base%%-*}"; rest="${base#*-}"
    mo="${rest%%-*}"; rest="${rest#*-}"
    d="${rest%%T*}"; rest="${rest#*T}"
    h="${rest%%:*}"; rest="${rest#*:}"
    mi="${rest%%:*}"; se="${rest#*:}"
    y=$((10#$y)); mo=$((10#$mo)); d=$((10#$d)); h=$((10#$h)); mi=$((10#$mi)); se=$((10#$se)); frac=$((10#$frac))
    local a=$(( (14 - mo) / 12 ))
    local yy=$(( y + 4800 - a ))
    local mm=$(( mo + 12 * a - 3 ))
    local jdn=$(( d + (153 * mm + 2) / 5 + 365 * yy + yy / 4 - yy / 100 + yy / 400 - 32045 ))
    local days=$(( jdn - 2440588 ))
    local secs=$(( days * 86400 + h * 3600 + mi * 60 + se ))
    printf '%s' $(( secs * 1000000 + frac ))
    return 0
}
monitor_decision() {
    local tr="$1" bstart_us="$2" bend_us="$3" expected_pkg="$4"
    local line n=0 bad=0 takeover=0 first=-1 last=-1 prev=-1
    local ts st rc user comp pkg t_us
    local -a f
    while IFS= read -r line; do
        [ -n "$line" ] || continue
        IFS='|' read -r -a f <<< "$line"
        if [ "${#f[@]}" -ne 5 ]; then bad=1; continue; fi
        ts="${f[0]}"; st="${f[1]}"; rc="${f[2]}"; user="${f[3]}"; comp="${f[4]}"
        if [ "$st" != "OK" ]; then bad=1; continue; fi
        if [ "$rc" != "0" ]; then bad=1; fi
        if [ -z "$user" ] || [ -z "$comp" ]; then bad=1; fi
        pkg="${comp%%/*}"
        if [ "$comp" = "$pkg" ] || [ -z "$pkg" ]; then bad=1; fi
        if [ "$pkg" != "$expected_pkg" ]; then takeover=$((takeover + 1)); fi
        if ! t_us=$(iso_to_epoch_us "$ts"); then bad=1; t_us=-1; fi
        if [ "$n" -eq 0 ]; then first="$t_us"; fi
        if [ "$prev" -ge 0 ]; then
            if [ "$t_us" -lt "$prev" ]; then bad=1; fi
            if [ $(( t_us - prev )) -gt 3000000 ]; then bad=1; fi
        fi
        prev="$t_us"; last="$t_us"; n=$((n + 1))
    done < "$tr"
    if [ "$n" -lt 2 ]; then bad=1; fi
    if [ "$first" -lt 0 ] || [ "$last" -lt 0 ]; then bad=1; fi
    if [ "$bend_us" -lt "$bstart_us" ]; then bad=1; fi
    if [ "$first" -gt "$bstart_us" ]; then bad=1; fi
    if [ "$last" -lt "$bend_us" ]; then bad=1; fi
    if [ "$takeover" -ne 0 ]; then bad=1; fi
    TR_N="$n"; TR_TAKEOVER="$takeover"; TR_BAD="$bad"
}
BODY_START_US="${BODY_START_US:-0}"
BODY_END_US="${BODY_END_US:-0}"
TR_N=0; TR_TAKEOVER=0; TR_BAD=1
monitor_decision "$TR" "$BODY_START_US" "$BODY_END_US" "$FIRST_PKG"
echo "LOSS1D2REV6_MONITOR_SAMPLES n=$TR_N focus_takeover_count=$TR_TAKEOVER body_start_us=$BODY_START_US body_end_us=$BODY_END_US"
if [ "$TR_BAD" -ne 0 ]; then
    TR_OK=0
fi
if [ "$TR_OK" -ne 1 ]; then
    echo "LOSS1D2REV6_STOP top-resumed content/adb/parse/takeover or 2s coverage broken"
    STOP_STATUS=6
fi
if [ "$STOP_STATUS" -ne 0 ]; then :
elif [ $RC -ne 0 ]; then
    echo "LOSS1D2REV6_STOP body returned rc=$RC; the budget has no retry"
    STOP_STATUS=1
else
    # One pure exact parser (scripts/loss1d2_parse_report.py) shared by the
    # runner and the offline tests: unique contract/label/verdict, label ==
    # verdict, full slots (196608) and meta (1024) lengths, 12 case summaries;
    # malformed fails closed.
    PARSED=$(python "$REPORT_PARSER" "$F" 2>&1)
    PRC=$?
    if [ $PRC -ne 0 ]; then
        echo "LOSS1D2REV6_STOP malformed report: $PARSED"
        echo "LOSS1D2REV6_STOP LOSS1D_NS5_CONTRACT_FAILED"
        STOP_STATUS=2
    else
        echo "LOSS1D2REV6_PARSED $PARSED"
        PCONTRACT=$(printf '%s\n' "$PARSED" | sed -n 's/.*contract=\([^ ]*\).*/\1/p')
        PLABEL=$(printf '%s\n' "$PARSED" | sed -n 's/.*label=\([^ ]*\).*/\1/p')
        if [ "$PCONTRACT" != "PASS" ]; then
            echo "LOSS1D2REV6_STOP LOSS1D_NS5_CONTRACT_FAILED"
            STOP_STATUS=2
        else
            case "$PLABEL" in
                LOSS1D_NS5_OUT_OF_SET|LOSS1D_NS5_WITHIN_PREREG_BAND) ;;
                LOSS1D_NS5_CONTRACT_FAILED)
                    echo "LOSS1D2REV6_STOP contract label $PLABEL"
                    STOP_STATUS=2
                    ;;
                *)
                    echo "LOSS1D2REV6_STOP label '$PLABEL' is not a registered terminal class"
                    STOP_STATUS=3
                    ;;
            esac
        fi
    fi
fi

printf '%s  loss1d2-body-r1.so\n' "$GOT" > "$EVID/skel.sha256"
if [ -e "$LOCK_LOST_FILE" ]; then
    echo "LOSS1D2REV6_STOP lock ownership lost; session invalid"
    finish 15
fi
finish "$STOP_STATUS"