#!/bin/bash
# loss-1c capture-1: isolated headless runner for the fixed synthetic QNN HTP
# backward -> production HVX 8-worker Original Muon + Aux Adam capture.
#
# Registration: docs/evidence/loss1c-capture1/README.md (Phase A, offline only).
# The runner inherits the rev4.3 safety model:
#   - one real literal gate acquisition (/d/npu-gate/gate.sh --min-mem 1,
#     no env override, run as a CHILD), gate status never invoked;
#   - every ADB call (including cleanup and the monitor) goes through the
#     checked `gadb` wrapper that re-reads the local gate lock
#     (project / pid / ownerid) immediately before the command and fails
#     closed (no ADB) on any mismatch; lock ownership is pinned to the parent
#     gate PID ($PPID), the exact ownerid and the project before any ADB call;
#   - owner serial dual pin (ro.serialno and ro.boot.serialno SHA-256), one
#     identity check, no standalone status/mem gate command;
#   - committed Phase B PASS verified before any claim/gate call and again
#     inside the gate; one-shot claim token and single-use session markers;
#   - immutable SHA-256 pins: APKs, monitor parser, offline validator, QAIRT
#     QNN/HVX audit reports (bound to the audited APK hashes);
#   - active run fail-closed BEFORE install (app/test process, services,
#     headless status, top activity);
#   - standard `adb install -r -t` only when idle and compatible; installed
#     APK hashes verified (pm path + sha256sum) before instrumentation;
#   - one instrumentation invocation of exactly one test
#     com.yuubinnkyoku.phonelm.Loss1cHeadlessCaptureTest#fixedSyntheticQnnHtpBackwardToHvx8WorkerCapture,
#     retry 0;
#   - top-resumed monitor: 2 s cadence anchored at first-sample start, stop
#     flag (no kill), max gap 3 s, focus takeover 0, coverage of start/end;
#   - capture detection: pre/post diff of the app-private no_backup/loss1c
#     listing via `run-as`; exactly one NEW UUID; binary-safe export of ONLY
#     manifest.json and the 60 fixed expected files to the ignored
#     build/private-data/loss1c-device/<uuid>; unsafe paths, stale and
#     duplicate captures are rejected;
#   - genuine instrumentation completion: exactly one test, no failures, and
#     the offline validator (pinned digest) validates the exported manifest
#     and 60 LE tensors;
#   - contract-only terminal: LOSS1C_CAPTURE_SUPPORTED or
#     LOSS1C_CAPTURE_CONTRACT_FAILED; infrastructure problems are BLOCKED.
#     No accuracy claim and no numeric acceptance band; independent replay
#     happens after capture;
#   - sanitized stop evidence is written on every failure path.
#
# Invocation (after Phase B PASS and with standing approval in force):
#
#   bash scripts/run_loss1c_capture1.sh > docs/evidence/loss1c-capture1/session.txt 2>&1
#
# No UI/permissions/data deletion/force-stop/uninstall/downgrade is performed.
set -u
set -o pipefail
export MSYS_NO_PATHCONV=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WT="$(cd "$SCRIPT_DIR/.." && pwd -W 2>/dev/null || pwd)"
BRANCH="codex/hmx-loss1c-20270102"
RECORD="docs/evidence/loss1c-capture1/PHASE_B.md"
EVID="$WT/docs/evidence/loss1c-capture1"
PARSER="$SCRIPT_DIR/ts3_top_resumed_parser.sh"
EXPECT_PARSER_SHA="9d180edfce8df0aaa1095f31f6b8a7ff1ad05ba4952f060715bfad4f34b3a9db"
VALIDATOR="$SCRIPT_DIR/validate_loss1c_capture.py"
EXPECT_VALIDATOR_SHA="e0ebc29982c57d30d1fa89b714df481c3fd476d7e5a8bcc3075d9f96471b00cd"
APK="$WT/app/build/outputs/apk/debug/app-debug.apk"
TEST_APK="$WT/app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk"
EXPECT_APK_SHA="63f8b755da439c600dfb3532a8c380429a133646ecef62c7699fe6a7281da7a5"
EXPECT_TEST_SHA="ba234c888bac6359a251be87e4fffc1ae945f0acc94992e3f0e8cf79a416a65e"
QNN_AUDIT="$WT/build/reports/qnn-apk-audit-2.48.txt"
EXPECT_QNN_AUDIT_SHA="58af05c262373761f77347d15f42d47d2116a2511faa2614a3eb4e597863a850"
HVX_AUDIT="$WT/build/reports/hvx-apk-audit.txt"
EXPECT_HVX_AUDIT_SHA="240e413ec7da362be5aa405d9a2fd8d42ae8c0b52501fb3856154e97fe63a9f9"
LOSS1A_MANIFEST="$WT/build/private-data/loss1a/manifest.json"
EXPORT_ROOT="$WT/build/private-data/loss1c-device"
PROJECT="hexatrain-loss1c-capture1"
OWNER_SERIAL_SHA="9a0a31113f392038ea998ba828c8f430edc672839741c2036ae6b7aae03da443"
GATE="/d/npu-gate/gate.sh"
GATE_DIR="$(dirname "$GATE")"
LOCK_DIR="$GATE_DIR/.lock"
PRIVATE_DIR="$WT/build/loss1c-capture1-private"
LOCK_LOST_FILE="$PRIVATE_DIR/lock-lost"
INSIDE_GATE="${LOSS1C_CAPTURE1_INSIDE_GATE:-0}"
PACKAGE="com.yuubinnkyoku.phonelm"
TEST_PACKAGE="com.yuubinnkyoku.phonelm.test"
INSTRUMENTATION="androidx.test.runner.AndroidJUnitRunner"
TEST_CLASS="com.yuubinnkyoku.phonelm.Loss1cHeadlessCaptureTest#fixedSyntheticQnnHtpBackwardToHvx8WorkerCapture"
CAPTURE_ROOT="no_backup/loss1c"
EXPECTED_CAPTURE_FILES="step1.pre_w.wq.f32 step1.pre_w.wk.f32 step1.pre_w.wv.f32 step1.pre_w.wo.f32 step1.pre_w.ffn_w1.f32 step1.pre_w.ffn_w2.f32 step1.pre_momentum.wq.f32 step1.pre_momentum.wk.f32 step1.pre_momentum.wv.f32 step1.pre_momentum.wo.f32 step1.pre_momentum.ffn_w1.f32 step1.pre_momentum.ffn_w2.f32 step1.gradient.wq.f32 step1.gradient.wk.f32 step1.gradient.wv.f32 step1.gradient.wo.f32 step1.gradient.ffn_w1.f32 step1.gradient.ffn_w2.f32 step1.post_w.wq.f32 step1.post_w.wk.f32 step1.post_w.wv.f32 step1.post_w.wo.f32 step1.post_w.ffn_w1.f32 step1.post_w.ffn_w2.f32 step1.post_momentum.wq.f32 step1.post_momentum.wk.f32 step1.post_momentum.wv.f32 step1.post_momentum.wo.f32 step1.post_momentum.ffn_w1.f32 step1.post_momentum.ffn_w2.f32 step2.pre_w.wq.f32 step2.pre_w.wk.f32 step2.pre_w.wv.f32 step2.pre_w.wo.f32 step2.pre_w.ffn_w1.f32 step2.pre_w.ffn_w2.f32 step2.pre_momentum.wq.f32 step2.pre_momentum.wk.f32 step2.pre_momentum.wv.f32 step2.pre_momentum.wo.f32 step2.pre_momentum.ffn_w1.f32 step2.pre_momentum.ffn_w2.f32 step2.gradient.wq.f32 step2.gradient.wk.f32 step2.gradient.wv.f32 step2.gradient.wo.f32 step2.gradient.ffn_w1.f32 step2.gradient.ffn_w2.f32 step2.post_w.wq.f32 step2.post_w.wk.f32 step2.post_w.wv.f32 step2.post_w.wo.f32 step2.post_w.ffn_w1.f32 step2.post_w.ffn_w2.f32 step2.post_momentum.wq.f32 step2.post_momentum.wk.f32 step2.post_momentum.wv.f32 step2.post_momentum.wo.f32 step2.post_momentum.ffn_w1.f32 step2.post_momentum.ffn_w2.f32"
# Inherited EP/SER must never be used for cleanup before this process owns the
# endpoint; unset them before any exit handler can run.
unset EP SER
OWNED=0
PINNED_PID=""
PINNED_OWNERID=""
PINNED_PROJECT="$PROJECT"
IN_FINISH=0
# shellcheck source=ts3_top_resumed_parser.sh
source "$PARSER"

sha256_ascii() {
    printf '%s' "$1" | sha256sum | cut -d ' ' -f1
}

sha256_file() {
    sha256sum "$1" 2>/dev/null | cut -d ' ' -f1
}

# Write sanitized stop evidence on every inner exit path.
finish() {
    local rc="$1"
    trap - EXIT
    if [ -e "${LOCK_LOST_FILE:-}" ]; then rc=15; fi
    if [ "${MON_DONE:-1}" = "0" ] && [ -n "${STOP_FLAG:-}" ]; then
        : > "$STOP_FLAG" 2>/dev/null || true
        wait "${MON:-}" 2>/dev/null || true
        rm -f "$STOP_FLAG" 2>/dev/null || true
    fi
    IN_FINISH=1
    if [ "$OWNED" = "1" ] && [ -n "${EP:-}" ] && lock_pin_ok; then
        # Read-only post listing of the app-private capture root; no install,
        # deletion, force-stop or uninstall is ever performed here.
        gadb -s "$EP" shell "run-as $PACKAGE ls -1 $CAPTURE_ROOT" > "$EVID/post_capture_listing.txt" 2>&1 || true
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
    echo "LOSS1C_CAPTURE1_SESSION_COMPLETE STOP_STATUS=$rc"
    if [ "$rc" -ne 0 ]; then exit 4; fi
    exit 0
}

finish_on_exit() {
    local rc=$?
    trap - EXIT
    finish "$rc"
}

# Local-file lock ownership pin (pure file read; no gate status / adb).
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

# One checked wrapper for every inner adb call (including cleanup and the
# monitor).  Re-reads the local lock fields immediately before the command and
# fails closed (no adb) on any mismatch.
gadb() {
    local lp lpid lown
    if [ -z "${PINNED_PID:-}" ] || [ -z "${PINNED_OWNERID:-}" ]; then
        : > "${LOCK_LOST_FILE:-/dev/null}" 2>/dev/null || true
        echo "LOSS1C_CAPTURE1_STOP lock ownership not pinned before adb" >&2
        if [ "${IN_FINISH:-0}" = "1" ]; then return 70; fi
        exit 70
    fi
    lp=$(cat "$LOCK_DIR/project" 2>/dev/null | tr -d '\r\n')
    lpid=$(cat "$LOCK_DIR/pid" 2>/dev/null | tr -d '\r\n')
    lown=$(cat "$LOCK_DIR/ownerid" 2>/dev/null | tr -d '\r\n')
    if [ "$lp" != "$PINNED_PROJECT" ] || [ "$lpid" != "$PINNED_PID" ] || [ "$lown" != "$PINNED_OWNERID" ]; then
        : > "${LOCK_LOST_FILE:-/dev/null}" 2>/dev/null || true
        echo "LOSS1C_CAPTURE1_STOP lock ownership lost before adb" >&2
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
    [ "$(git -C "$WT" branch --show-current)" = "$BRANCH" ] &&
        git -C "$WT" show "HEAD:$RECORD" | grep -Fx 'phase_b=PASS' >/dev/null &&
        git -C "$WT" diff --quiet HEAD -- scripts/run_loss1c_capture1.sh "$RECORD" || {
        echo "LOSS1C_CAPTURE1_STOP missing committed Phase B PASS"
        return 1
    }
}

# Export ONLY the fixed manifest and the 60 expected .f32 files of one capture
# UUID from the app-private no_backup/loss1c/<uuid> directory.  Binary-safe
# (exec-out), unsafe paths rejected, stale/duplicate UUIDs rejected.
export_capture() {
    local uuid="$1" dest="$2" name listing
    if ! printf '%s' "$uuid" | grep -Eq '^run-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'; then
        echo "LOSS1C_CAPTURE1_STOP unsafe capture uuid"
        return 1
    fi
    if [ -e "$dest" ]; then
        echo "LOSS1C_CAPTURE1_STOP capture destination already exists (duplicate/stale)"
        return 1
    fi
    listing=$(gadb -s "$EP" shell "run-as $PACKAGE ls -1 $CAPTURE_ROOT/$uuid" | tr -d '\r') || return 1
    if printf '%s\n' "$listing" | grep -Eq '(^|/)(\.\.|\.)|[^A-Za-z0-9._-]'; then
        echo "LOSS1C_CAPTURE1_STOP unsafe path in capture listing"
        return 1
    fi
    local listed manifest_ok=0 count=0
    while IFS= read -r name; do
        [ -z "$name" ] && continue
        count=$((count + 1))
        case "$name" in
            manifest.json) manifest_ok=1 ;;
            *)
                case " $EXPECTED_CAPTURE_FILES " in
                    *" $name "*) ;;
                    *) echo "LOSS1C_CAPTURE1_STOP unexpected capture file: $name"; return 1 ;;
                esac
                ;;
        esac
    done <<< "$listing"
    if [ "$manifest_ok" -ne 1 ] || [ "$count" -ne 61 ]; then
        echo "LOSS1C_CAPTURE1_STOP capture listing incomplete (files=$count)"
        return 1
    fi
    mkdir -p "$dest" || return 1
    gadb -s "$EP" exec-out "run-as $PACKAGE cat $CAPTURE_ROOT/$uuid/manifest.json" > "$dest/manifest.json" || return 1
    for name in $EXPECTED_CAPTURE_FILES; do
        gadb -s "$EP" exec-out "run-as $PACKAGE cat $CAPTURE_ROOT/$uuid/$name" > "$dest/$name" || return 1
    done
    return 0
}

# ---------------------------------------------------------------------------
# Outer process: argument preflight, immutable hash checks, committed PASS
# check (before any claim or gate), prior-run exclusion, claim token, and
# gate as a child process.
# ---------------------------------------------------------------------------
if [ "$INSIDE_GATE" != "1" ]; then
    CHECK_FILE="$SCRIPT_DIR/run_loss1c_capture1.sh"
    RUN_COUNT=$(grep -Ec '^[[:space:]]*gadb .*am instrument .*Loss1cHeadlessCaptureTest#fixedSyntheticQnnHtpBackwardToHvx8WorkerCapture' "$CHECK_FILE" || true)
    ALL_RUNS=$(grep -Ec '^[[:space:]]*(g?adb) .*am instrument' "$CHECK_FILE" || true)
    DIRECT_ADB=$(grep -Ec '^[[:space:]]*adb ' "$CHECK_FILE" || true)
    GATE_STATUS=$(grep -v '^[[:space:]]*#' "$CHECK_FILE" | grep -Ec 'gate\.sh.*[[:space:]](status|mem)([[:space:]]|$)' || true)
    KILL_MON=$(grep -v '^[[:space:]]*#' "$CHECK_FILE" | grep -Ec 'kill[[:space:]]+\$?\{?MON' || true)
    if [ "$ALL_RUNS" -eq 1 ] && [ "$RUN_COUNT" -eq 1 ] && [ "$DIRECT_ADB" -eq 0 ] &&
       [ "$GATE_STATUS" -eq 0 ] && [ "$KILL_MON" -eq 0 ]; then
        echo "loss1c_runner_preflight=PASS"
        echo "loss1c_runner_preflight_expected=$TEST_CLASS"
        if [ "${LOSS1C_CAPTURE1_PREFLIGHT_ONLY:-0}" = "1" ]; then
            echo "loss1c_runner_preflight_only=1 (gate skipped)"
            exit 0
        fi
        for DIGEST in "$EXPECT_APK_SHA" "$EXPECT_TEST_SHA" "$EXPECT_PARSER_SHA" "$EXPECT_VALIDATOR_SHA" "$EXPECT_QNN_AUDIT_SHA" "$EXPECT_HVX_AUDIT_SHA"; do
            if ! printf '%s' "$DIGEST" | grep -Eq '^[0-9a-f]{64}$' || \
               printf '%s' "$DIGEST" | grep -q '^0\{64\}$'; then
                echo "loss1c_runner_hash_preflight=FAIL (missing or malformed pinned hash)"
                echo "LOSS1C_CAPTURE1_STOP expected digests must be fixed before gate acquisition"
                exit 92
            fi
        done
        for PAIR in "$APK:$EXPECT_APK_SHA" "$TEST_APK:$EXPECT_TEST_SHA" "$PARSER:$EXPECT_PARSER_SHA" "$VALIDATOR:$EXPECT_VALIDATOR_SHA" "$QNN_AUDIT:$EXPECT_QNN_AUDIT_SHA" "$HVX_AUDIT:$EXPECT_HVX_AUDIT_SHA"; do
            FILE="${PAIR%%:*}"
            WANT="${PAIR##*:}"
            [ -f "$FILE" ] || { echo "loss1c_runner_hash_preflight=FAIL missing $FILE"; exit 92; }
            [ "$(sha256_file "$FILE")" = "$WANT" ] || { echo "loss1c_runner_hash_preflight=FAIL mismatch $FILE"; exit 92; }
        done
        # QAIRT audit binding: the audit reports must be SUCCESS and bound to
        # the pinned APK hashes and the pinned QAIRT build id.
        grep -qx "apk_sha256=$EXPECT_APK_SHA" "$QNN_AUDIT" || exit 92
        grep -qx "status=SUCCESS" "$QNN_AUDIT" || exit 92
        grep -qx "qairt_build_id=2.48.40.260702151143" "$QNN_AUDIT" || exit 92
        grep -qx "apk_sha256=$EXPECT_APK_SHA" "$HVX_AUDIT" || exit 92
        grep -qx "test_apk_sha256=$EXPECT_TEST_SHA" "$HVX_AUDIT" || exit 92
        grep -qx "status=SUCCESS" "$HVX_AUDIT" || exit 92
        echo "loss1c_runner_hash_preflight=PASS"
        require_committed_pass || exit 91
        echo "LOSS1C_CAPTURE1_PHASE_B_COMMITTED_OK"
        if [ -e "$EVID/run_utc.txt" ] || [ -d "$EVID/.gate-claimed" ] || [ -d "$EVID/.session-claimed" ]; then
            echo "LOSS1C_CAPTURE1_STOP prior session or claim exists"
            exit 91
        fi
        mkdir -p "$EVID" || exit 93
        mkdir "$EVID/.gate-claimed" || exit 93
        TOKEN="$(printf '%s' "$(date -u +%s%N)-$$-$RANDOM-$RANDOM-$RANDOM" | sha256sum | cut -c1-32)"
        printf '%s\n' "$TOKEN" > "$EVID/.gate-claimed/token" || exit 93
        echo "LOSS1C_CAPTURE1_CLAIM_OK"
        export LOSS1C_CAPTURE1_INSIDE_GATE=1
        export LOSS1C_CAPTURE1_CLAIM_TOKEN="$TOKEN"
        GLOG="$EVID/gate.log"
        bash "$GATE" with --project "$PROJECT" --min-mem 1 -- \
            bash "$CHECK_FILE" "$@" > "$GLOG" 2>&1
        GATE_RC=$?
        echo "gate_log=$GLOG"
        cat "$GLOG" 2>/dev/null || true
        if [ -e "$EVID/run_utc.txt" ]; then
            printf 'gate_exit_rc=%s\n' "$GATE_RC" > "$EVID/gate_exit_rc.txt" 2>/dev/null || true
            exit "$GATE_RC"
        fi
        {
            echo "gate_failure_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
            echo "gate_failure_rc=$GATE_RC"
        } > "$EVID/gate_failure.txt" 2>/dev/null || true
        {
            echo "start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
            echo "gate_failure_rc=$GATE_RC"
            echo "stop_status=$GATE_RC"
        } > "$EVID/run_utc.txt" 2>/dev/null || true
        echo "LOSS1C_CAPTURE1_GATE_FAILED rc=$GATE_RC"
        echo "LOSS1C_CAPTURE1_SESSION_COMPLETE STOP_STATUS=$GATE_RC"
        exit 4
    fi
    echo "loss1c_runner_preflight=FAIL"
    echo "loss1c_runner_preflight_expected=$TEST_CLASS"
    echo "loss1c_runner_preflight_match_count=$RUN_COUNT"
    echo "loss1c_runner_preflight_all_runs=$ALL_RUNS"
    echo "loss1c_runner_preflight_direct_adb=$DIRECT_ADB"
    echo "loss1c_runner_preflight_gate_status=$GATE_STATUS"
    echo "loss1c_runner_preflight_kill_mon=$KILL_MON"
    echo "LOSS1C_CAPTURE1_STOP argument preflight failed; gate was not acquired"
    exit 90
fi

# ---------------------------------------------------------------------------
# Inner process (inside the gate).  Every exit path writes evidence; no adb
# call is made outside the held gate.
# ---------------------------------------------------------------------------
trap finish_on_exit EXIT

echo "=== 0a. committed PASS, claim token and single-use session ==="
require_committed_pass || finish 91
echo "LOSS1C_CAPTURE1_PHASE_B_COMMITTED_OK"
[ -d "$EVID/.gate-claimed" ] || finish 93
[ -f "$EVID/.gate-claimed/token" ] || finish 93
[ -n "${LOSS1C_CAPTURE1_CLAIM_TOKEN:-}" ] || finish 93
if [ "$(cat "$EVID/.gate-claimed/token")" != "$LOSS1C_CAPTURE1_CLAIM_TOKEN" ]; then
    echo "LOSS1C_CAPTURE1_STOP claim token mismatch"
    finish 93
fi
echo "LOSS1C_CAPTURE1_CLAIM_TOKEN_OK"
mkdir "$EVID/.session-claimed" || { echo "LOSS1C_CAPTURE1_STOP session already used"; finish 93; }
{
    echo "start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "test_class=$TEST_CLASS"
} > "$EVID/run_utc.txt"

echo "=== 0b. lock ownership pin (local lock file, parent gate PID, no gate status) ==="
LOCK_PROJECT=$(cat "$LOCK_DIR/project" 2>/dev/null | tr -d '\r\n')
LOCK_PID=$(cat "$LOCK_DIR/pid" 2>/dev/null | tr -d '\r\n')
LOCK_OWNERID=$(cat "$LOCK_DIR/ownerid" 2>/dev/null | tr -d '\r\n')
PINNED_PROJECT="$PROJECT"
PINNED_PID="$PPID"
PINNED_OWNERID="$LOCK_OWNERID"
mkdir -p "$PRIVATE_DIR" 2>/dev/null || true
rm -f "$LOCK_LOST_FILE" 2>/dev/null || true
{
    echo "parent_pid_nonempty=$([ -n "$PINNED_PID" ] && echo 1 || echo 0)"
    ownership_booleans
} > "$EVID/ownership.txt" 2>/dev/null || true
if [ -z "$PINNED_PID" ] || [ -z "$LOCK_OWNERID" ] || [ "$LOCK_PROJECT" != "$PINNED_PROJECT" ] ||
   [ "$LOCK_PID" != "$PINNED_PID" ] ||
   ! printf '%s' "$LOCK_OWNERID" | grep -Eq "^${PINNED_PID}\\.[0-9]+\$" ||
   ! lock_pin_ok; then
    echo "LOSS1C_CAPTURE1_STOP lock ownership pin mismatch via local lock file"
    finish 15
fi
OWNED=1
echo "LOSS1C_CAPTURE1_LOCK_OK"

echo "=== 0. adb server (inside the gate) ==="
gadb start-server >/dev/null 2>&1 || true
ADB_OK=0
for i in 1 2 3 4 5; do
    if gadb devices >/dev/null 2>&1; then ADB_OK=1; echo "adb_server=OK attempt=$i"; break; fi
    sleep 3
done
if [ "$ADB_OK" -ne 1 ]; then
    echo "LOSS1C_CAPTURE1_STOP adb server unavailable"
    finish 14
fi

echo "=== 1. owner serial dual pin + identity check (single command) ==="
INVENTORY=$(gadb devices | tr -d '\r') || finish 10
mapfile -t ONLINE < <(awk '$2=="device" {print $1}' <<< "$INVENTORY" | LC_ALL=C sort)
[ "${#ONLINE[@]}" -gt 0 ] || finish 10
[ "${#ONLINE[@]}" -eq 1 ] || { echo "LOSS1C_CAPTURE1_STOP expected exactly one pinned owner endpoint"; finish 10; }
EP="${ONLINE[0]}"
IDENT=$(gadb -s "$EP" shell "getprop ro.serialno; getprop ro.boot.serialno; getprop ro.product.cpu.abi; getprop ro.build.version.sdk" | tr -d '\r') || finish 10
mapfile -t IDLINES <<< "$IDENT"
SER="${IDLINES[0]:-}"
BOOT="${IDLINES[1]:-}"
ABI="${IDLINES[2]:-}"
SDK="${IDLINES[3]:-}"
if [ -z "$SER" ] || [ -z "$BOOT" ] ||
   [ "$(sha256_ascii "$SER")" != "$OWNER_SERIAL_SHA" ] ||
   [ "$(sha256_ascii "$BOOT")" != "$OWNER_SERIAL_SHA" ] ||
   [ "$ABI" != "arm64-v8a" ] || ! printf '%s' "$SDK" | grep -Eq '^[0-9]+$' || [ "$SDK" -lt 26 ]; then
    echo "LOSS1C_CAPTURE1_STOP identity check failed"
    finish 10
fi
echo "LOSS1C_CAPTURE1_DEVICE_OK online_endpoints=${#ONLINE[@]} serial_pin=owner_sha256_dual_match abi=$ABI sdk=$SDK"

echo "=== 1b. memory pre-flight (in-gate /proc/meminfo) ==="
MEMAVAIL_KB=$(gadb -s "$EP" shell "grep MemAvailable /proc/meminfo" | awk '{print $2}' | tr -d '\r')
echo "mem_available_kb=$MEMAVAIL_KB"
if ! [[ "$MEMAVAIL_KB" =~ ^[0-9]+$ ]] || [ "$MEMAVAIL_KB" -lt 1048576 ]; then
    echo "LOSS1C_CAPTURE1_STOP memory pressure, MemAvailable=${MEMAVAIL_KB}kB < 1 GB"
    finish 13
fi
echo "LOSS1C_CAPTURE1_MEM_OK"

echo "=== 2. active run fail-closed BEFORE install (process/service/headless/top) ==="
PROCS=$(gadb -s "$EP" shell ps -A -o NAME | tr -d '\r') || finish 14
if ! grep -qx 'init' <<< "$PROCS" ||
   grep -Eq 'com\.yuubinnkyoku\.phonelm|hexatrain_hmx|phonelm' <<< "$PROCS"; then
    echo "LOSS1C_CAPTURE1_STOP active process or unreadable process list"
    finish 14
fi
for P in "$PACKAGE" "$TEST_PACKAGE"; do
    PID=$(gadb -s "$EP" shell "pidof $P" 2>/dev/null | tr -d '\r')
    if [ -n "$PID" ]; then
        echo "LOSS1C_CAPTURE1_STOP active process present for $P"
        finish 14
    fi
done
SERVICES=$(gadb -s "$EP" shell "dumpsys activity services $PACKAGE" 2>&1 | tr -d '\r') || finish 14
if printf '%s' "$SERVICES" | grep -Eq "(ServiceRecord\{[^}]*\\b$PACKAGE/|^[[:space:]]*packageName=$PACKAGE([[:space:]]|$))"; then
    echo "LOSS1C_CAPTURE1_STOP active app service present"
    finish 14
fi
TOP=$(gadb -s "$EP" shell "dumpsys activity activities" 2>&1 | tr -d '\r') || finish 14
if printf '%s' "$TOP" | grep -Eq "topResumedActivity=.*[[:space:]]$PACKAGE/"; then
    echo "LOSS1C_CAPTURE1_STOP app is the top activity"
    finish 14
fi
STATUS_JSON=$(gadb -s "$EP" shell "run-as $PACKAGE cat files/headless/status.json" 2>/dev/null | tr -d '\r')
if [ -n "$STATUS_JSON" ] && printf '%s' "$STATUS_JSON" | grep -Eq '"status"[[:space:]]*:[[:space:]]*"(STARTING|RUNNING)"'; then
    echo "LOSS1C_CAPTURE1_STOP active headless status"
    finish 14
fi
echo "LOSS1C_CAPTURE1_ACTIVE_RUN_CLEAR"

echo "=== 3. install (standard install -r -t only; idle verified above) ==="
gadb -s "$EP" install -r -t "$APK" > "$EVID/install-app.txt" 2>&1
IARC=$?
gadb -s "$EP" install -r -t "$TEST_APK" > "$EVID/install-test.txt" 2>&1
ITRC=$?
if [ "$IARC" -ne 0 ] || [ "$ITRC" -ne 0 ] || ! grep -q 'Success' "$EVID/install-app.txt" || ! grep -q 'Success' "$EVID/install-test.txt"; then
    echo "LOSS1C_CAPTURE1_STOP install failed app_rc=$IARC test_rc=$ITRC"
    finish 11
fi
echo "LOSS1C_CAPTURE1_INSTALL_OK"

echo "=== 3b. verify installed APK hashes before instrumentation ==="
APP_PATH=$(gadb -s "$EP" shell "pm path $PACKAGE" | tr -d '\r' | head -n 1 | sed 's/^package://')
TEST_PATH=$(gadb -s "$EP" shell "pm path $TEST_PACKAGE" | tr -d '\r' | head -n 1 | sed 's/^package://')
if [ -z "$APP_PATH" ] || [ -z "$TEST_PATH" ]; then
    echo "LOSS1C_CAPTURE1_STOP installed APK path unavailable"
    finish 11
fi
INST_APP_SHA=$(gadb -s "$EP" shell "sha256sum $APP_PATH" | awk '{print $1}' | tr -d '\r')
INST_TEST_SHA=$(gadb -s "$EP" shell "sha256sum $TEST_PATH" | awk '{print $1}' | tr -d '\r')
echo "installed_app_sha256=$INST_APP_SHA expected=$EXPECT_APK_SHA"
echo "installed_test_sha256=$INST_TEST_SHA expected=$EXPECT_TEST_SHA"
if [ "$INST_APP_SHA" != "$EXPECT_APK_SHA" ] || [ "$INST_TEST_SHA" != "$EXPECT_TEST_SHA" ]; then
    echo "LOSS1C_CAPTURE1_STOP installed APK hash mismatch"
    finish 11
fi
echo "LOSS1C_CAPTURE1_INSTALLED_HASH_OK"

echo "=== 4. pre-capture listing (private no_backup/loss1c) ==="
PRE_LIST=$(gadb -s "$EP" shell "run-as $PACKAGE ls -1 $CAPTURE_ROOT" 2>/dev/null | tr -d '\r') || PRE_LIST=""
: > "$EVID/pre_capture_listing.txt"
if [ -n "$PRE_LIST" ]; then
    printf '%s\n' "$PRE_LIST" > "$EVID/pre_capture_listing.txt"
fi
echo "pre_capture_entries=$(printf '%s\n' "$PRE_LIST" | grep -c . || true)"

echo "=== 5. instrumentation (one exact class#method, retry 0) ==="
F="$EVID/instrumentation-stdout.txt"
TR="$EVID/top-resumed.txt"
RAW="$PRIVATE_DIR/dumpsys-raw.txt"
STOP_FLAG="$PRIVATE_DIR/monitor.stop"
mkdir -p "$PRIVATE_DIR" 2>/dev/null || true
rm -f "$STOP_FLAG"
: > "$TR"
: > "$RAW"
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
FIRST_START_NS=$(date +%s%N)
sample_once
FIRST_LINE=$(head -n 1 "$TR" 2>/dev/null)
FIRST_STATUS=$(printf '%s' "$FIRST_LINE" | cut -d'|' -f2)
FIRST_COMP=$(printf '%s' "$FIRST_LINE" | cut -d'|' -f5)
FIRST_PKG="${FIRST_COMP%%/*}"
if [ -z "$FIRST_LINE" ] || [ "$FIRST_STATUS" != "OK" ] ||
   [ -z "$FIRST_COMP" ] || [ "$FIRST_COMP" = "$FIRST_PKG" ] || [ -z "$FIRST_PKG" ]; then
    echo "LOSS1C_CAPTURE1_STOP first top-resumed sample invalid before instrumentation"
    finish 6
fi
echo "LOSS1C_CAPTURE1_FOCUS_BASELINE package=$FIRST_PKG"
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
gadb -s "$EP" shell "am instrument -w -r -e class com.yuubinnkyoku.phonelm.Loss1cHeadlessCaptureTest#fixedSyntheticQnnHtpBackwardToHvx8WorkerCapture $TEST_PACKAGE/$INSTRUMENTATION" > "$F" 2>&1
RC=$?
BODY_END=$(date -u +%Y-%m-%dT%H:%M:%SZ)
: > "$STOP_FLAG"
wait $MON 2>/dev/null || true
MON_DONE=1
rm -f "$STOP_FLAG" 2>/dev/null || true
if [ -e "$LOCK_LOST_FILE" ]; then echo "LOSS1C_CAPTURE1_STOP lock ownership lost during instrumentation"; finish 15; fi
sample_once
if [ -e "$LOCK_LOST_FILE" ]; then echo "LOSS1C_CAPTURE1_STOP lock ownership lost before final sample"; finish 15; fi
printf '%s\n' "$BODY_START" > "$EVID/instrumentation_start_utc.txt"
printf '%s\n' "$BODY_END" > "$EVID/instrumentation_end_utc.txt"
echo "LOSS1C_CAPTURE1_TOP_RESUMED records=$(wc -l < "$TR") file=$TR"
echo "LOSS1C_CAPTURE1_RUN rc=$RC file=$F"
grep -E '^(INSTRUMENTATION_|OK \(|FAILURES|Tests run|test=|tests=|failures=)' "$F" | sed 's/^/LOSS1C_CAPTURE1_INSTR_/' || true

STOP_STATUS=0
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
echo "LOSS1C_CAPTURE1_MONITOR_SAMPLES n=$TR_N focus_takeover_count=$TR_TAKEOVER"
if [ "$TR_BAD" -ne 0 ]; then
    echo "LOSS1C_CAPTURE1_STOP top-resumed content/adb/parse/takeover or 2s coverage broken"
    STOP_STATUS=6
fi

echo "=== 6. post-capture listing and exactly-one NEW UUID diff ==="
POST_LIST=$(gadb -s "$EP" shell "run-as $PACKAGE ls -1 $CAPTURE_ROOT" 2>/dev/null | tr -d '\r') || POST_LIST=""
: > "$EVID/post_capture_listing.txt"
if [ -n "$POST_LIST" ]; then
    printf '%s\n' "$POST_LIST" > "$EVID/post_capture_listing.txt"
fi
NEW_LIST=$(comm -13 <(printf '%s\n' "$PRE_LIST" | LC_ALL=C sort -u) <(printf '%s\n' "$POST_LIST" | LC_ALL=C sort -u) | grep -v '^$' || true)
NEW_COUNT=$(printf '%s\n' "$NEW_LIST" | grep -c . || true)
if [ "$NEW_COUNT" -ne 1 ]; then
    echo "LOSS1C_CAPTURE1_STOP expected exactly one new capture uuid, got $NEW_COUNT"
    finish 7
fi
NEW_UUID="$NEW_LIST"
echo "LOSS1C_CAPTURE1_CAPTURE_UUID=$NEW_UUID"
if [ "$STOP_STATUS" -ne 0 ]; then
    finish "$STOP_STATUS"
fi

echo "=== 7. instrumentation completion (exactly one test, no failures) ==="
INSTR_OK=0
# Raw (-r) mode prints a start bundle (STATUS_CODE 1) and an end bundle
# (STATUS_CODE 0) per test: exactly one test means one start, one pass, zero
# failures, and every class/method line is the exact registered test.
CLASS_COUNT=$(grep -c 'INSTRUMENTATION_STATUS: class=com\.yuubinnkyoku\.phonelm\.Loss1cHeadlessCaptureTest' "$F" || true)
CLASS_OTHER=$(grep -c '^INSTRUMENTATION_STATUS: class=' "$F" || true)
METHOD_COUNT=$(grep -c 'INSTRUMENTATION_STATUS: test=fixedSyntheticQnnHtpBackwardToHvx8WorkerCapture' "$F" || true)
METHOD_OTHER=$(grep -c '^INSTRUMENTATION_STATUS: test=' "$F" || true)
START_COUNT=$(grep -c '^INSTRUMENTATION_STATUS_CODE: 1' "$F" || true)
PASS_COUNT=$(grep -c '^INSTRUMENTATION_STATUS_CODE: 0' "$F" || true)
FAIL_STATUS_COUNT=$(grep -c '^INSTRUMENTATION_STATUS_CODE: -2' "$F" || true)
OK_LINE=$(grep -c 'OK (1 test)' "$F" || true)
FAIL_LINE=$(grep -c 'FAILURES!!!' "$F" || true)
FAILED_COUNT=$(grep -c '^INSTRUMENTATION_FAILED' "$F" || true)
CODE_LINE=$(grep -c '^INSTRUMENTATION_CODE: -1' "$F" || true)
if [ "$RC" -eq 0 ] && [ "$CLASS_COUNT" -ge 1 ] && [ "$CLASS_COUNT" -eq "$CLASS_OTHER" ] &&
   [ "$METHOD_COUNT" -ge 1 ] && [ "$METHOD_COUNT" -eq "$METHOD_OTHER" ] &&
   [ "$START_COUNT" -eq 1 ] && [ "$PASS_COUNT" -eq 1 ] && [ "$FAIL_STATUS_COUNT" -eq 0 ] &&
   [ "$OK_LINE" -eq 1 ] && [ "$FAIL_LINE" -eq 0 ] && [ "$FAILED_COUNT" -eq 0 ] && [ "$CODE_LINE" -eq 1 ]; then
    INSTR_OK=1
fi
if [ "$INSTR_OK" -ne 1 ]; then
    echo "LOSS1C_CAPTURE1_STOP instrumentation did not complete exactly one test cleanly (rc=$RC class=$CLASS_COUNT/$CLASS_OTHER method=$METHOD_COUNT/$METHOD_OTHER start=$START_COUNT pass=$PASS_COUNT failstatus=$FAIL_STATUS_COUNT ok=$OK_LINE failures=$FAIL_LINE failed=$FAILED_COUNT code=$CODE_LINE)"
    finish 1
fi
echo "LOSS1C_CAPTURE1_INSTRUMENTATION_OK"

echo "=== 8. binary-safe export of the fixed manifest and 60 files ==="
EXPORT_DIR="$EXPORT_ROOT/$NEW_UUID"
if [ -e "$EXPORT_DIR" ]; then
    echo "LOSS1C_CAPTURE1_STOP export destination already exists (stale/duplicate)"
    finish 8
fi
if ! export_capture "$NEW_UUID" "$EXPORT_DIR"; then
    echo "LOSS1C_CAPTURE1_STOP capture export failed"
    finish 8
fi
echo "LOSS1C_CAPTURE1_EXPORT_OK dest=$EXPORT_DIR"
echo "export_manifest_sha256=$(sha256_file "$EXPORT_DIR/manifest.json")"

echo "=== 9. offline contract validator (contract-only terminal) ==="
if [ ! -f "$LOSS1A_MANIFEST" ]; then
    echo "LOSS1C_CAPTURE1_STOP loss-1a reference manifest missing"
    echo "LOSS1C_CAPTURE1_TERMINAL=BLOCKED"
    finish 2
fi
VALIDATION_OUT="$PRIVATE_DIR/validation.txt"
python "$VALIDATOR" --capture-dir "$EXPORT_DIR" --loss1a-manifest "$LOSS1A_MANIFEST" --report "$PRIVATE_DIR/validation.json" > "$VALIDATION_OUT" 2>&1
VRC=$?
cat "$VALIDATION_OUT"
if [ "$VRC" -eq 0 ] && grep -qx 'terminal=LOSS1C_CAPTURE_SUPPORTED' "$VALIDATION_OUT"; then
    TERMINAL="LOSS1C_CAPTURE_SUPPORTED"
    STOP_STATUS=0
elif grep -qx 'terminal=LOSS1C_CAPTURE_CONTRACT_FAILED' "$VALIDATION_OUT"; then
    TERMINAL="LOSS1C_CAPTURE_CONTRACT_FAILED"
    STOP_STATUS=2
else
    TERMINAL="BLOCKED"
    STOP_STATUS=2
fi
echo "LOSS1C_CAPTURE1_TERMINAL=$TERMINAL"
if [ -e "$LOCK_LOST_FILE" ]; then
    echo "LOSS1C_CAPTURE1_STOP lock ownership lost; session invalid"
    finish 15
fi
finish "$STOP_STATUS"
