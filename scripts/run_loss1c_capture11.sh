#!/bin/bash
# loss-1c capture-1: isolated headless runner for the fixed synthetic QNN HTP
# backward -> production HVX 8-worker Original Muon + Aux Adam capture.
#
# Registration: docs/evidence/loss1c-capture11/README.md (Phase A, offline only).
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
#     build/private-data/loss1c-device-c11/<uuid>; unsafe paths, stale and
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
#   bash scripts/run_loss1c_capture11.sh > docs/evidence/loss1c-capture11/session.txt 2>&1
#
# No UI/permissions/data deletion/force-stop/uninstall/downgrade is performed.
set -u
set -o pipefail
export MSYS_NO_PATHCONV=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# WT is the repo root in Windows drive form (pwd -W at the repo root), used for
# the Windows `python` invocations (helper/validator) so the paths are accepted
# by the Windows Python executable.  No fallback: a non-drive form stops.
cd "$SCRIPT_DIR/.." || { echo "LOSS1C_CAPTURE11_STOP cannot enter repo root"; exit 92; }
WT="$(pwd -W 2>/dev/null)" || WT=""
if ! printf '%s' "$WT" | grep -Eq '^[A-Za-z]:/'; then
    echo "LOSS1C_CAPTURE11_STOP WT is not a Windows drive form"
    exit 92
fi
BRANCH="codex/hmx-loss1c-capture7-20270102"
RECORD="docs/evidence/loss1c-capture11/PHASE_B.md"
EVID="$WT/docs/evidence/loss1c-capture11"
PARSER="$SCRIPT_DIR/ts3_top_resumed_parser.sh"
EXPECT_PARSER_SHA="9d180edfce8df0aaa1095f31f6b8a7ff1ad05ba4952f060715bfad4f34b3a9db"
VALIDATOR="$WT/scripts/validate_loss1c_capture_v2.py"
EXPECT_VALIDATOR_SHA="22591bc623cd0bb96eb3344b3ab26cada7b24a67c957ab9753b7a7068d20956a"
HELPERS="$WT/scripts/loss1c_capture_helpers_v2.py"
EXPECT_HELPERS_SHA="6070859adcc5692b61d60d33961936cbeb57ce38c56acb926e9238442f20d72e"
APK="$WT/app/build/outputs/apk/debug/app-debug.apk"
TEST_APK="$WT/app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk"
EXPECT_APK_SHA="7be487a81ad3c528cd297fe3d36f0d93134a3115114790f4cd8b025e2cd9872b"
EXPECT_TEST_SHA="3be4dfe5d738afed2be5993fae99da974461562ed458e2623133db2e97ec40ae"
QNN_AUDIT="$WT/build/reports/qnn-apk-audit-2.48.txt"
EXPECT_QNN_AUDIT_SHA="3b2ed1571657df8683a9e27ad94c127e9e9a89997ddc0b02690cc75a4c010abf"
HVX_AUDIT="$WT/build/reports/hvx-apk-audit.txt"
EXPECT_HVX_AUDIT_SHA="45e4b66136c9b0ae2281f0c23902086a9838065de69e35f9e5b44b171cdb5397"
LOSS1A_MANIFEST="$WT/build/private-data/loss1a/manifest.json"
EXPECT_LOSS1A_MANIFEST_SHA="d212bd257fc28fa08f613942dadf7f997547c045499032fc7b6ca4a39d6764b0"
EXPORT_ROOT="$WT/build/private-data/loss1c-device-c11"
PROJECT="hexatrain-loss1c-capture11"
OWNER_SERIAL_SHA="9a0a31113f392038ea998ba828c8f430edc672839741c2036ae6b7aae03da443"
GATE="/d/npu-gate/gate.sh"
GATE_DIR="$(dirname "$GATE")"
LOCK_DIR="$GATE_DIR/.lock"
PRIVATE_DIR="$WT/build/loss1c-capture11-private"
LOCK_LOST_FILE="$PRIVATE_DIR/lock-lost"
INSIDE_GATE="${LOSS1C_CAPTURE11_INSIDE_GATE:-0}"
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

# Explicit hash check (no "PAIR%%:*" truncation: Windows drive paths contain a
# colon, so the path and the digest are passed as separate arguments).
check_hash() {
    local file="$1" want="$2"
    [ -f "$file" ] || { echo "loss1c_runner_hash_preflight=FAIL missing $file"; return 1; }
    [ "$(sha256_file "$file")" = "$want" ] || { echo "loss1c_runner_hash_preflight=FAIL mismatch $file"; return 1; }
    return 0
}

# Run the shared pure-Python helper decision module.
helper() {
    # The helper also reconfigures stdout to LF at source; strip CR defensively
    # so a Windows multiline CR can never survive command substitution.
    python "$HELPERS" "$@" | tr -d '\r'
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
    # No device read or write of any kind happens in finish: the wrong device,
    # a failed identity check or a lost lock must never produce device traffic
    # or overwrite the recorded evidence.
    if [ -e "${LOCK_LOST_FILE:-}" ]; then rc=15; fi
    ownership_append_finish
    {
        echo "end_utc=$(TZ=UTC printf '%(%Y-%m-%dT%H:%M:%SZ)T' "$(printf '%(%s)T' -1)")"
        echo "stop_status=$rc"
    } >> "$EVID/run_utc.txt" 2>/dev/null || true
    echo "evidence_files:"
    ls -la "$EVID" 2>/dev/null || true
    echo "gate_log=$EVID/gate-log.txt"
    echo "LOSS1C_CAPTURE11_SESSION_COMPLETE STOP_STATUS=$rc"
    if [ "$rc" -ne 0 ]; then exit 4; fi
    exit 0
}

finish_on_exit() {
    local rc=$?
    trap - EXIT
    finish "$rc"
}

# Bash-builtin lock field reader (no cat/tr/grep subprocesses on the hot path).
# Reads the COMPLETE file with the `$(<file)` builtin; fails on missing,
# unreadable, empty or unexpected multiline content.  A single trailing
# newline is tolerated; any other newline / CR is rejected.
lock_read_field() {
    local path="$1" content="" rrc=0
    LOCK_FIELD_VALUE=""
    # Must be a readable regular file, never a symlink.
    [ -f "$path" ] || return 1
    [ ! -L "$path" ] || return 1
    [ -r "$path" ] || return 1
    # Read the COMPLETE raw file with the `read` builtin (until NUL).  A NUL
    # byte makes `read -d ''` return 0; only a normal EOF (rc=1) is accepted,
    # so a NUL suffix/trailing content is rejected (never a partial field).
    IFS= read -r -d '' content < "$path"; rrc=$?
    [ "$rrc" -eq 1 ] || return 1
    [ -n "$content" ] || return 1
    case "$content" in
        *$'\r'*) return 1 ;;
    esac
    # Only one trailing newline is allowed; after removing it, no newline may
    # remain (unexpected multiline).
    content="${content%$'\n'}"
    case "$content" in
        *$'\n'*) return 1 ;;
    esac
    [ -n "$content" ] || return 1
    LOCK_FIELD_VALUE="$content"
    return 0
}

# Local-file lock ownership pin (pure file read; no gate status / adb).
lock_pin_ok() {
    local lp lpid lown
    [ -d "$LOCK_DIR" ] || return 1
    [ -n "${PINNED_PID:-}" ] || return 1
    [ -n "${PINNED_OWNERID:-}" ] || return 1
    lock_read_field "$LOCK_DIR/project" || return 1
    lp="$LOCK_FIELD_VALUE"
    lock_read_field "$LOCK_DIR/pid" || return 1
    lpid="$LOCK_FIELD_VALUE"
    lock_read_field "$LOCK_DIR/ownerid" || return 1
    lown="$LOCK_FIELD_VALUE"
    [ "$lp" = "$PINNED_PROJECT" ] && [ "$lpid" = "$PINNED_PID" ] && [ "$lown" = "$PINNED_OWNERID" ]
}

# Pure dispatch predicate: sticky loss marker + exact three pins.  Returns 0
# only when NO loss marker exists and all three lock fields exactly match the
# pinned values.  Never clears the marker.  No adb, no gate status.
gadb_precheck() {
    local lp lpid lown
    # Sticky loss marker is enforced first and also after pins: a concurrent
    # loss can never be undone by a later pin restoration.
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

# One checked wrapper for every inner adb call (including cleanup and the
# monitor).  Re-checks the sticky loss marker and the local lock fields
# immediately before the command and fails closed (no adb) on any mismatch.
gadb() {
    local prc=0
    gadb_precheck || prc=$?
    if [ "$prc" -eq 2 ]; then
        : > "${LOCK_LOST_FILE:-/dev/null}" 2>/dev/null || true
        echo "LOSS1C_CAPTURE11_STOP sticky lock loss marker present before adb" >&2
        if [ "${IN_FINISH:-0}" = "1" ]; then return 70; fi
        exit 70
    fi
    if [ "$prc" -eq 3 ]; then
        : > "${LOCK_LOST_FILE:-/dev/null}" 2>/dev/null || true
        echo "LOSS1C_CAPTURE11_STOP lock ownership not pinned before adb" >&2
        if [ "${IN_FINISH:-0}" = "1" ]; then return 70; fi
        exit 70
    fi
    if [ "$prc" -ne 0 ]; then
        : > "${LOCK_LOST_FILE:-/dev/null}" 2>/dev/null || true
        echo "LOSS1C_CAPTURE11_STOP lock ownership lost before adb" >&2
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
    [ "$(git -C "$WT" branch --show-current)" = "$BRANCH" ] &&
        git -C "$WT" show "HEAD:$RECORD" | grep -Fx 'phase_b=PASS' >/dev/null &&
        git -C "$WT" diff --quiet HEAD -- scripts/run_loss1c_capture11.sh "$RECORD" || {
        echo "LOSS1C_CAPTURE11_STOP missing committed Phase B PASS"
        return 1
    }
}

# Export ONLY the fixed manifest and the 60 expected .f32 files of one capture
# UUID from the app-private no_backup/loss1c/<uuid> directory.  Binary-safe
# (exec-out), unsafe paths rejected, stale/duplicate UUIDs rejected.
export_capture() {
    local uuid="$1" dest="$2" name listing
    if ! printf '%s' "$uuid" | grep -Eq '^run-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$'; then
        echo "LOSS1C_CAPTURE11_STOP unsafe capture uuid"
        return 1
    fi
    if [ -e "$dest" ]; then
        echo "LOSS1C_CAPTURE11_STOP capture destination already exists (duplicate/stale)"
        return 1
    fi
    # Probe inside run-as sh: explicit DIR_MISSING sentinel, LIST_RC and
    # RUNAS_RC; `ls -l` may print a `total N` header which the helper accepts.
    listing=$(gadb -s "$EP" shell "run-as $PACKAGE sh -c 'if [ ! -d . ] || [ ! -x . ] || [ ! -r . ]; then echo CWD_INACCESSIBLE; elif [ -L $CAPTURE_ROOT ]; then echo PARENT_INACCESSIBLE; elif [ ! -d $CAPTURE_ROOT ] || [ ! -x $CAPTURE_ROOT ] || [ ! -r $CAPTURE_ROOT ]; then echo PARENT_INACCESSIBLE; elif [ -L $CAPTURE_ROOT/$uuid ]; then echo DIR_SYMLINK; elif [ ! -e $CAPTURE_ROOT/$uuid ]; then echo DIR_MISSING; elif [ ! -d $CAPTURE_ROOT/$uuid ] || [ ! -x $CAPTURE_ROOT/$uuid ] || [ ! -r $CAPTURE_ROOT/$uuid ]; then echo DIR_NOT_DIR; else ls -l $CAPTURE_ROOT/$uuid; printf \"LIST_RC=%s\\n\" \"\$?\"; fi' 2>&1; echo RUNAS_RC=\$?" 2>&1 | tr -d '\r') || return 1
    printf '%s\n' "$listing" > "$PRIVATE_DIR/capture-listing.txt" || { echo "LOSS1C_CAPTURE11_STOP capture listing input write failed"; return 1; }
    local cap_helper cap_status manifest_ok=0 count=0 name
    cap_helper=$(helper capture "$PRIVATE_DIR/capture-listing.txt")
    cap_status=$(printf '%s\n' "$cap_helper" | head -n 1)
    case "$cap_status" in
        OK) ;;
        *) echo "LOSS1C_CAPTURE11_STOP capture listing invalid ($cap_status)"; return 1 ;;
    esac
    while IFS= read -r name; do
        [ -z "$name" ] && continue
        count=$((count + 1))
        case "$name" in
            manifest.json) manifest_ok=1 ;;
            *)
                case " $EXPECTED_CAPTURE_FILES " in
                    *" $name "*) ;;
                    *) echo "LOSS1C_CAPTURE11_STOP unexpected capture file: $name"; return 1 ;;
                esac
                ;;
        esac
    done <<< "$(printf '%s\n' "$cap_helper" | sed -n 's/^FILE=//p')"
    if [ "$manifest_ok" -ne 1 ] || [ "$count" -ne 61 ]; then
        echo "LOSS1C_CAPTURE11_STOP capture listing incomplete (files=$count)"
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
    CHECK_FILE="$SCRIPT_DIR/run_loss1c_capture11.sh"
    RUN_COUNT=$(grep -Ec '^[[:space:]]*gadb .*am instrument .*Loss1cHeadlessCaptureTest#fixedSyntheticQnnHtpBackwardToHvx8WorkerCapture' "$CHECK_FILE" || true)
    ALL_RUNS=$(grep -Ec '^[[:space:]]*(g?adb) .*am instrument' "$CHECK_FILE" || true)
    DIRECT_ADB=$(grep -Ec '^[[:space:]]*adb ' "$CHECK_FILE" || true)
    GATE_STATUS=$(grep -v '^[[:space:]]*#' "$CHECK_FILE" | grep -Ec 'gate\.sh.*[[:space:]](status|mem)([[:space:]]|$)' || true)
    KILL_MON=$(grep -v '^[[:space:]]*#' "$CHECK_FILE" | grep -Ec 'kill[[:space:]]+\$?\{?MON' || true)
    if [ "$ALL_RUNS" -eq 1 ] && [ "$RUN_COUNT" -eq 1 ] && [ "$DIRECT_ADB" -eq 0 ] &&
       [ "$GATE_STATUS" -eq 0 ] && [ "$KILL_MON" -eq 0 ]; then
        echo "loss1c_runner_preflight=PASS"
        echo "loss1c_runner_preflight_expected=$TEST_CLASS"
        if [ "${LOSS1C_CAPTURE11_PREFLIGHT_ONLY:-0}" = "1" ]; then
            echo "loss1c_runner_preflight_only=1 (gate skipped)"
            exit 0
        fi
        for DIGEST in "$EXPECT_APK_SHA" "$EXPECT_TEST_SHA" "$EXPECT_PARSER_SHA" "$EXPECT_VALIDATOR_SHA" "$EXPECT_HELPERS_SHA" "$EXPECT_QNN_AUDIT_SHA" "$EXPECT_HVX_AUDIT_SHA" "$EXPECT_LOSS1A_MANIFEST_SHA"; do
            if ! printf '%s' "$DIGEST" | grep -Eq '^[0-9a-f]{64}$' || \
               printf '%s' "$DIGEST" | grep -q '^0\{64\}$'; then
                echo "loss1c_runner_hash_preflight=FAIL (missing or malformed pinned hash)"
                echo "LOSS1C_CAPTURE11_STOP expected digests must be fixed before gate acquisition"
                exit 92
            fi
        done
        check_hash "$APK" "$EXPECT_APK_SHA" || exit 92
        check_hash "$TEST_APK" "$EXPECT_TEST_SHA" || exit 92
        check_hash "$PARSER" "$EXPECT_PARSER_SHA" || exit 92
        check_hash "$VALIDATOR" "$EXPECT_VALIDATOR_SHA" || exit 92
        check_hash "$HELPERS" "$EXPECT_HELPERS_SHA" || exit 92
        check_hash "$QNN_AUDIT" "$EXPECT_QNN_AUDIT_SHA" || exit 92
        check_hash "$HVX_AUDIT" "$EXPECT_HVX_AUDIT_SHA" || exit 92
        check_hash "$LOSS1A_MANIFEST" "$EXPECT_LOSS1A_MANIFEST_SHA" || exit 92
        # QAIRT audit binding: raw hash was verified above; the normalized
        # (CRLF-stripped) report must be SUCCESS and bound to the pinned APK
        # hashes and the pinned QAIRT build id (helper handles CRLF).
        AUDIT_EXPECT="{\"apk_sha256\":\"$EXPECT_APK_SHA\",\"test_apk_sha256\":\"$EXPECT_TEST_SHA\",\"qairt_build_id\":\"2.48.40.260702151143\"}"
        [ "$(helper audit qnn "$AUDIT_EXPECT" "$QNN_AUDIT")" = "OK" ] || { echo "loss1c_runner_hash_preflight=FAIL qnn audit binding"; exit 92; }
        [ "$(helper audit hvx "$AUDIT_EXPECT" "$HVX_AUDIT")" = "OK" ] || { echo "loss1c_runner_hash_preflight=FAIL hvx audit binding"; exit 92; }
        echo "loss1c_runner_hash_preflight=PASS"
        require_committed_pass || exit 91
        echo "LOSS1C_CAPTURE11_PHASE_B_COMMITTED_OK"
        if [ -e "$EVID/run_utc.txt" ] || [ -d "$EVID/.gate-claimed" ] || [ -d "$EVID/.session-claimed" ]; then
            echo "LOSS1C_CAPTURE11_STOP prior session or claim exists"
            exit 91
        fi
        mkdir -p "$EVID" || exit 93
        mkdir "$EVID/.gate-claimed" || exit 93
        TOKEN="$(printf '%s' "$(date -u +%s%N)-$$-$RANDOM-$RANDOM-$RANDOM" | sha256sum | cut -c1-32)"
        printf '%s\n' "$TOKEN" > "$EVID/.gate-claimed/token" || exit 93
        echo "LOSS1C_CAPTURE11_CLAIM_OK"
        export LOSS1C_CAPTURE11_INSIDE_GATE=1
        export LOSS1C_CAPTURE11_CLAIM_TOKEN="$TOKEN"
        GLOG="$EVID/gate-log.txt"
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
        echo "LOSS1C_CAPTURE11_GATE_FAILED rc=$GATE_RC"
        echo "LOSS1C_CAPTURE11_SESSION_COMPLETE STOP_STATUS=$GATE_RC"
        exit 4
    fi
    echo "loss1c_runner_preflight=FAIL"
    echo "loss1c_runner_preflight_expected=$TEST_CLASS"
    echo "loss1c_runner_preflight_match_count=$RUN_COUNT"
    echo "loss1c_runner_preflight_all_runs=$ALL_RUNS"
    echo "loss1c_runner_preflight_direct_adb=$DIRECT_ADB"
    echo "loss1c_runner_preflight_gate_status=$GATE_STATUS"
    echo "loss1c_runner_preflight_kill_mon=$KILL_MON"
    echo "LOSS1C_CAPTURE11_STOP argument preflight failed; gate was not acquired"
    exit 90
fi

# ---------------------------------------------------------------------------
# Inner process (inside the gate).  Every exit path writes evidence; no adb
# call is made outside the held gate.
# ---------------------------------------------------------------------------
trap finish_on_exit EXIT

echo "=== 0a. committed PASS, claim token and single-use session ==="
require_committed_pass || finish 91
echo "LOSS1C_CAPTURE11_PHASE_B_COMMITTED_OK"
[ -d "$EVID/.gate-claimed" ] || finish 93
[ -f "$EVID/.gate-claimed/token" ] || finish 93
[ -n "${LOSS1C_CAPTURE11_CLAIM_TOKEN:-}" ] || finish 93
if [ "$(cat "$EVID/.gate-claimed/token")" != "$LOSS1C_CAPTURE11_CLAIM_TOKEN" ]; then
    echo "LOSS1C_CAPTURE11_STOP claim token mismatch"
    finish 93
fi
echo "LOSS1C_CAPTURE11_CLAIM_TOKEN_OK"
mkdir "$EVID/.session-claimed" || { echo "LOSS1C_CAPTURE11_STOP session already used"; finish 93; }
{
    echo "start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "test_class=$TEST_CLASS"
} > "$EVID/run_utc.txt"

echo "=== 0b. lock ownership pin (local lock file, parent gate PID, no gate status) ==="
LOCK_PROJECT=""; LOCK_PID=""; LOCK_OWNERID=""
if lock_read_field "$LOCK_DIR/project"; then LOCK_PROJECT="$LOCK_FIELD_VALUE"; fi
if lock_read_field "$LOCK_DIR/pid"; then LOCK_PID="$LOCK_FIELD_VALUE"; fi
if lock_read_field "$LOCK_DIR/ownerid"; then LOCK_OWNERID="$LOCK_FIELD_VALUE"; fi
PINNED_PROJECT="$PROJECT"
PINNED_PID="$PPID"
PINNED_OWNERID="$LOCK_OWNERID"
mkdir -p "$PRIVATE_DIR" 2>/dev/null || true
# A prior sticky loss marker is never cleared: stale private state is rejected.
if [ -e "$LOCK_LOST_FILE" ]; then
    echo "LOSS1C_CAPTURE11_STOP stale private lock-lost marker present"
    finish 15
fi
{
    echo "parent_pid_nonempty=$([ -n "$PINNED_PID" ] && echo 1 || echo 0)"
    ownership_booleans
} > "$EVID/ownership.txt" 2>/dev/null || true
if [ -z "$PINNED_PID" ] || [ -z "$LOCK_OWNERID" ] || [ "$LOCK_PROJECT" != "$PINNED_PROJECT" ] ||
   [ "$LOCK_PID" != "$PINNED_PID" ] ||
   [ "${LOCK_OWNERID#"${PINNED_PID}."}" = "$LOCK_OWNERID" ] ||
   [ -z "${LOCK_OWNERID#"${PINNED_PID}."}" ] ||
   ! printf '%s' "${LOCK_OWNERID#"${PINNED_PID}."}" | grep -Eq '^[0-9]+$' ||
   ! lock_pin_ok; then
    echo "LOSS1C_CAPTURE11_STOP lock ownership pin mismatch via local lock file"
    finish 15
fi
OWNED=1
echo "LOSS1C_CAPTURE11_LOCK_OK"

echo "=== 0. adb server (inside the gate) ==="
gadb start-server >/dev/null 2>&1 || true
ADB_OK=0
for i in 1 2 3 4 5; do
    if gadb devices >/dev/null 2>&1; then ADB_OK=1; echo "adb_server=OK attempt=$i"; break; fi
    sleep 3
done
if [ "$ADB_OK" -ne 1 ]; then
    echo "LOSS1C_CAPTURE11_STOP adb server unavailable"
    finish 14
fi

echo "=== 1. owner serial dual pin + identity check (single command) ==="
INVENTORY=$(gadb devices | tr -d '\r') || finish 10
mapfile -t ONLINE < <(awk '$2=="device" {print $1}' <<< "$INVENTORY" | LC_ALL=C sort)
[ "${#ONLINE[@]}" -gt 0 ] || finish 10
[ "${#ONLINE[@]}" -eq 1 ] || { echo "LOSS1C_CAPTURE11_STOP expected exactly one pinned owner endpoint"; finish 10; }
EP="${ONLINE[0]}"
# One identity check command: both serials, emulator flag, ABI and SDK.
identity_check() {
    local ident ser boot qemu abi sdk
    ident=$(gadb -s "$EP" shell "getprop ro.serialno; getprop ro.boot.serialno; getprop ro.kernel.qemu; getprop ro.product.cpu.abi; getprop ro.build.version.sdk" | tr -d '\r') || return 1
    mapfile -t IDLINES <<< "$ident"
    ser="${IDLINES[0]:-}"
    boot="${IDLINES[1]:-}"
    qemu="${IDLINES[2]:-}"
    abi="${IDLINES[3]:-}"
    sdk="${IDLINES[4]:-}"
    if [ -z "$ser" ] || [ -z "$boot" ] || [ -n "$qemu" ] ||
       [ "$(sha256_ascii "$ser")" != "$OWNER_SERIAL_SHA" ] ||
       [ "$(sha256_ascii "$boot")" != "$OWNER_SERIAL_SHA" ] ||
       [ "$abi" != "arm64-v8a" ] || ! printf '%s' "$sdk" | grep -Eq '^[0-9]+$' || [ "$sdk" -lt 26 ]; then
        return 1
    fi
    ID_ABI="$abi"
    ID_SDK="$sdk"
    return 0
}
if ! identity_check; then
    echo "LOSS1C_CAPTURE11_STOP identity check failed"
    finish 10
fi
echo "LOSS1C_CAPTURE11_DEVICE_OK online_endpoints=${#ONLINE[@]} serial_pin=owner_sha256_dual_match emulator_rejected=1 abi=$ID_ABI sdk=$ID_SDK"

echo "=== 1b. memory pre-flight (in-gate /proc/meminfo) ==="
MEMAVAIL_KB=$(gadb -s "$EP" shell "grep MemAvailable /proc/meminfo" | awk '{print $2}' | tr -d '\r')
echo "mem_available_kb=$MEMAVAIL_KB"
if ! [[ "$MEMAVAIL_KB" =~ ^[0-9]+$ ]] || [ "$MEMAVAIL_KB" -lt 1048576 ]; then
    echo "LOSS1C_CAPTURE11_STOP memory pressure, MemAvailable=${MEMAVAIL_KB}kB < 1 GB"
    finish 13
fi
echo "LOSS1C_CAPTURE11_MEM_OK"

echo "=== 2. active run fail-closed BEFORE install (process/service/headless/top) ==="
PROCS=$(gadb -s "$EP" shell ps -A -o NAME | tr -d '\r') || finish 14
if ! grep -qx 'init' <<< "$PROCS" ||
   grep -Eq 'com\.yuubinnkyoku\.phonelm|hexatrain_hmx|phonelm' <<< "$PROCS"; then
    echo "LOSS1C_CAPTURE11_STOP active process or unreadable process list"
    finish 14
fi
# pidof: remote rc is echoed explicitly (independent of adb exit propagation).
# The shared helper classifies: rc 0 with a pid -> ACTIVE; rc 1 empty ->
# ABSENT; anything else -> UNKNOWN -> stop.
for P in "$PACKAGE" "$TEST_PACKAGE"; do
    PIDOUT=$(gadb -s "$EP" shell "pidof $P; echo PIDOF_RC=\$?" | tr -d '\r') || { echo "LOSS1C_CAPTURE11_STOP pidof transport error for $P"; finish 14; }
    printf '%s\n' "$PIDOUT" > "$PRIVATE_DIR/pidof.txt" || { echo "LOSS1C_CAPTURE11_STOP pidof input write failed"; finish 14; }
    case "$(helper pidof "$PRIVATE_DIR/pidof.txt")" in
        ABSENT) : ;;
        ACTIVE) echo "LOSS1C_CAPTURE11_STOP active process present for $P"; finish 14 ;;
        *) echo "LOSS1C_CAPTURE11_STOP pidof unknown result for $P"; finish 14 ;;
    esac
done
# Services: readable, recognized header, no error text; active service -> stop.
SERVICES=$(gadb -s "$EP" shell "dumpsys activity services $PACKAGE" 2>&1 | tr -d '\r') || { echo "LOSS1C_CAPTURE11_STOP services unreadable"; finish 14; }
printf '%s\n' "$SERVICES" > "$PRIVATE_DIR/services.txt" || { echo "LOSS1C_CAPTURE11_STOP services input write failed"; finish 14; }
case "$(helper services "$PRIVATE_DIR/services.txt" "$PACKAGE")" in
    CLEAR) : ;;
    ACTIVE) echo "LOSS1C_CAPTURE11_STOP active app service present"; finish 14 ;;
    *) echo "LOSS1C_CAPTURE11_STOP services output unrecognized or error (unknown)"; finish 14 ;;
esac
# Top activity: validated through the pinned parser (incl. alternate fields).
TOP=$(gadb -s "$EP" shell "dumpsys activity activities" 2>&1 | tr -d '\r') || { echo "LOSS1C_CAPTURE11_STOP top activity unreadable"; finish 14; }
TOPPARSED=$(parse_top_resumed "$TOP")
TOPPRC=$?
if [ "$TOPPRC" -ne 0 ] || [ "${TOPPARSED%%|*}" != "OK" ]; then
    echo "LOSS1C_CAPTURE11_STOP top activity not validated (unknown)"
    finish 14
fi
TOPCOMP=$(printf '%s' "$TOPPARSED" | cut -d'|' -f3)
TOPPKG="${TOPCOMP%%/*}"
if [ "$TOPPKG" = "$PACKAGE" ] || [ "$TOPPKG" = "$TEST_PACKAGE" ]; then
    echo "LOSS1C_CAPTURE11_STOP app is the top activity"
    finish 14
fi
# Headless status: establish package presence from exact successful
# `pm list packages` output (absence requires a fully valid package list);
# reject errors.  The run-as sh probe emits explicit STATUS_PRESENT /
# STATUS_MISSING sentinels and RUNAS_RC so the 4096-byte space-padded JSON
# (no trailing newline) cannot concatenate with the rc line.
PKGOUT=$(gadb -s "$EP" shell "pm list packages" 2>&1 | tr -d '\r') || { echo "LOSS1C_CAPTURE11_STOP pm list packages transport error"; finish 14; }
printf '%s\n' "$PKGOUT" > "$PRIVATE_DIR/packages.txt" || { echo "LOSS1C_CAPTURE11_STOP packages input write failed"; finish 14; }
case "$(helper packages "$PRIVATE_DIR/packages.txt" "$PACKAGE")" in
    ABSENT) : ;;  # package absent -> no headless run
    PRESENT)
        # Probe inside run-as sh.  Requires a searchable/readable cwd and
        # accessible parents; rejects symlinks and nonregular entries; a
        # missing parent is accepted only when verified absent under the
        # accessible parent; cat failure is propagated via CAT_RC; the missing
        # frame is exactly two lines.  stderr is captured into the same stream.
        STATUS_OUT=$(gadb -s "$EP" shell "run-as $PACKAGE sh -c 'if [ ! -d . ] || [ ! -x . ] || [ ! -r . ]; then echo CWD_INACCESSIBLE; elif [ -L files ]; then echo PARENT_INACCESSIBLE; elif [ ! -e files ]; then echo PARENT_MISSING; elif [ ! -d files ] || [ ! -x files ] || [ ! -r files ]; then echo PARENT_INACCESSIBLE; elif [ -L files/headless ]; then echo PARENT_INACCESSIBLE; elif [ ! -e files/headless ]; then echo PARENT_MISSING; elif [ ! -d files/headless ] || [ ! -x files/headless ] || [ ! -r files/headless ]; then echo PARENT_INACCESSIBLE; elif [ -L files/headless/status.json ]; then echo STATUS_SYMLINK; elif [ ! -e files/headless/status.json ]; then echo STATUS_MISSING; elif [ ! -f files/headless/status.json ]; then echo STATUS_NOT_REGULAR; else cat files/headless/status.json; rc=\$?; printf \"\\nSTATUS_PRESENT\\nCAT_RC=%s\\n\" \"\$rc\"; fi' 2>&1; echo RUNAS_RC=\$?" 2>&1 | tr -d '\r') || { echo "LOSS1C_CAPTURE11_STOP status transport error"; finish 14; }
        printf '%s\n' "$STATUS_OUT" > "$PRIVATE_DIR/headless-status.txt" || { echo "LOSS1C_CAPTURE11_STOP status input write failed"; finish 14; }
        case "$(helper status "$PRIVATE_DIR/headless-status.txt")" in
            MISSING_STATUS|PARENT_MISSING) : ;;  # explicitly missing status/parent -> no headless run
            TERMINAL) : ;;
            ACTIVE) echo "LOSS1C_CAPTURE11_STOP active headless status"; finish 14 ;;
            *) echo "LOSS1C_CAPTURE11_STOP headless status unknown/invalid/run-as error"; finish 14 ;;
        esac
        ;;
    *) echo "LOSS1C_CAPTURE11_STOP pm list packages output unrecognized (unknown)"; finish 14 ;;
esac
echo "LOSS1C_CAPTURE11_ACTIVE_RUN_CLEAR"

echo "=== 3. install (standard install -r -t only; idle verified above) ==="
gadb -s "$EP" install -r -t "$APK" > "$EVID/install-app.txt" 2>&1
IARC=$?
if [ "$IARC" -ne 0 ] || ! grep -q 'Success' "$EVID/install-app.txt"; then
    echo "LOSS1C_CAPTURE11_STOP app install failed rc=$IARC (test APK not installed)"
    finish 11
fi
gadb -s "$EP" install -r -t "$TEST_APK" > "$EVID/install-test.txt" 2>&1
ITRC=$?
if [ "$ITRC" -ne 0 ] || ! grep -q 'Success' "$EVID/install-test.txt"; then
    echo "LOSS1C_CAPTURE11_STOP test install failed rc=$ITRC"
    finish 11
fi
echo "LOSS1C_CAPTURE11_INSTALL_OK"

echo "=== 3b. verify installed APK hashes before instrumentation ==="
APP_PATH=$(gadb -s "$EP" shell "pm path $PACKAGE" | tr -d '\r' | head -n 1 | sed 's/^package://')
TEST_PATH=$(gadb -s "$EP" shell "pm path $TEST_PACKAGE" | tr -d '\r' | head -n 1 | sed 's/^package://')
if [ -z "$APP_PATH" ] || [ -z "$TEST_PATH" ]; then
    echo "LOSS1C_CAPTURE11_STOP installed APK path unavailable"
    finish 11
fi
INST_APP_SHA=$(gadb -s "$EP" shell "sha256sum $APP_PATH" | awk '{print $1}' | tr -d '\r')
INST_TEST_SHA=$(gadb -s "$EP" shell "sha256sum $TEST_PATH" | awk '{print $1}' | tr -d '\r')
echo "installed_app_sha256=$INST_APP_SHA expected=$EXPECT_APK_SHA"
echo "installed_test_sha256=$INST_TEST_SHA expected=$EXPECT_TEST_SHA"
if [ "$INST_APP_SHA" != "$EXPECT_APK_SHA" ] || [ "$INST_TEST_SHA" != "$EXPECT_TEST_SHA" ]; then
    echo "LOSS1C_CAPTURE11_STOP installed APK hash mismatch"
    finish 11
fi
echo "LOSS1C_CAPTURE11_INSTALLED_HASH_OK"

echo "=== 4. pre-capture listing (private no_backup/loss1c) ==="
# The run-as sh probe checks the parent and root type (symlink rejected) and
# emits explicit ROOT_MISSING / ROOT_SYMLINK / ROOT_NOT_DIR sentinels, LIST_RC
# and RUNAS_RC.  The pre listing is validated BEFORE the body.
# no_backup may genuinely not exist before the first app launch; that is
# accepted as PARENT_MISSING only for pre and only when verified absent under
# the accessible cwd.  Any other inaccessible/nonregular/symlink state stops.
PRE_OUT=$(gadb -s "$EP" shell "run-as $PACKAGE sh -c 'if [ ! -d . ] || [ ! -x . ] || [ ! -r . ]; then echo CWD_INACCESSIBLE; elif [ -L no_backup ]; then echo PARENT_INACCESSIBLE; elif [ ! -e no_backup ]; then echo PARENT_MISSING; elif [ ! -d no_backup ] || [ ! -x no_backup ] || [ ! -r no_backup ]; then echo PARENT_INACCESSIBLE; elif [ -L no_backup/loss1c ]; then echo ROOT_SYMLINK; elif [ ! -e no_backup/loss1c ]; then echo ROOT_MISSING; elif [ ! -d no_backup/loss1c ] || [ ! -x no_backup/loss1c ] || [ ! -r no_backup/loss1c ]; then echo ROOT_NOT_DIR; else ls -1 no_backup/loss1c; printf \"LIST_RC=%s\\n\" \"\$?\"; fi' 2>&1; echo RUNAS_RC=\$?" 2>&1 | tr -d '\r') || { echo "LOSS1C_CAPTURE11_STOP pre listing transport error"; finish 8; }
printf '%s\n' "$PRE_OUT" > "$PRIVATE_DIR/pre-listing.txt" || { echo "LOSS1C_CAPTURE11_STOP pre listing input write failed"; finish 8; }
PRE_HELPER=$(helper root "$PRIVATE_DIR/pre-listing.txt" pre)
PRE_STATUS=$(printf '%s\n' "$PRE_HELPER" | head -n 1)
PRE_LIST=$(printf '%s\n' "$PRE_HELPER" | sed -n 's/^ENTRY=//p')
PRE_MISSING_ROOT=0
case "$PRE_STATUS" in
    OK)
        printf '%s\n' "$PRE_LIST" | grep -v '^$' > "$EVID/pre_capture_listing.txt" || true
        ;;
    MISSING_ROOT)
        PRE_MISSING_ROOT=1
        printf '# MISSING_ROOT\n' > "$EVID/pre_capture_listing.txt"
        ;;
    *)
        echo "LOSS1C_CAPTURE11_STOP pre listing invalid ($PRE_STATUS)"
        finish 8
        ;;
esac
echo "pre_capture_missing_root=$PRE_MISSING_ROOT pre_capture_entries=$(printf '%s\n' "$PRE_LIST" | grep -c . || true)"

echo "=== 4b. identity recheck before instrumentation ==="
if ! identity_check; then
    echo "LOSS1C_CAPTURE11_STOP identity recheck before instrumentation failed"
    finish 10
fi
echo "LOSS1C_CAPTURE11_IDENTITY_RECHECK_OK"

echo "=== 5. instrumentation (one exact class#method, retry 0) ==="
F="$EVID/instrumentation-stdout.txt"
FN="$EVID/instrumentation-stdout-norm.txt"
TR="$EVID/top-resumed.txt"
RAW="$PRIVATE_DIR/dumpsys-raw.txt"
STOP_FLAG="$PRIVATE_DIR/monitor.stop"
mkdir -p "$PRIVATE_DIR" 2>/dev/null || true
rm -f "$STOP_FLAG"
: > "$TR"
: > "$RAW"
# UTC timestamp with subsecond microseconds from EPOCHREALTIME (builtin
# integer arithmetic + builtin printf; no external date/awk on the hot path).
utc_iso_us() {
    local us="$1" sec frac
    sec=$(( us / 1000000 ))
    frac=$(( us % 1000000 ))
    TZ=UTC printf '%(%Y-%m-%dT%H:%M:%S)T' "$sec"
    printf '.%06dZ' "$frac"
}

now_us_from() {
    local rt="$1"
    # Require a valid, nonzero EPOCHREALTIME: digits with one decimal
    # separator, integer part > 0, exactly 6 fractional digits.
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
    # IFS read for the parsed fields (no cut subprocess).
    IFS='|' read -r _ user comp rest <<< "$parsed"
    printf '%s|OK|%s|%s|%s\n' "$ts" "$rc" "$user" "$comp" >> "$TR"
    return 0
}
FIRST_START_US=$(now_us) || { echo "LOSS1C_CAPTURE11_STOP invalid EPOCHREALTIME at first sample"; finish 6; }
sample_once || { echo "LOSS1C_CAPTURE11_STOP first sample timing invalid"; finish 6; }
FIRST_LINE=""
IFS= read -r FIRST_LINE < "$TR" || true
FIRST_STATUS=""; FIRST_COMP=""
if [ -n "$FIRST_LINE" ]; then
    IFS='|' read -r _ FIRST_STATUS _ _ FIRST_COMP _ <<< "$FIRST_LINE"
fi
FIRST_PKG="${FIRST_COMP%%/*}"
if [ -z "$FIRST_LINE" ] || [ "$FIRST_STATUS" != "OK" ] ||
   [ -z "$FIRST_COMP" ] || [ "$FIRST_COMP" = "$FIRST_PKG" ] || [ -z "$FIRST_PKG" ]; then
    echo "LOSS1C_CAPTURE11_STOP first top-resumed sample invalid before instrumentation"
    finish 6
fi
echo "LOSS1C_CAPTURE11_FOCUS_BASELINE package=$FIRST_PKG"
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
BODY_START_US=$(now_us) || { echo "LOSS1C_CAPTURE11_STOP invalid EPOCHREALTIME at body start"; finish 6; }
BODY_START=$(utc_iso_us "$BODY_START_US")
gadb -s "$EP" shell "am instrument -w -r -e class com.yuubinnkyoku.phonelm.Loss1cHeadlessCaptureTest#fixedSyntheticQnnHtpBackwardToHvx8WorkerCapture $TEST_PACKAGE/$INSTRUMENTATION" > "$F" 2>&1
RC=$?
BODY_END_US=$(now_us) || { echo "LOSS1C_CAPTURE11_STOP invalid EPOCHREALTIME at body end"; finish 6; }
if [ "$BODY_END_US" -lt "$BODY_START_US" ]; then
    echo "LOSS1C_CAPTURE11_STOP body end timestamp precedes start"
    finish 6
fi
BODY_END=$(utc_iso_us "$BODY_END_US")
: > "$STOP_FLAG"
wait $MON 2>/dev/null || true
MON_DONE=1
rm -f "$STOP_FLAG" 2>/dev/null || true
if [ -e "$LOCK_LOST_FILE" ]; then echo "LOSS1C_CAPTURE11_STOP lock ownership lost during instrumentation"; finish 15; fi
sample_once
if [ -e "$LOCK_LOST_FILE" ]; then echo "LOSS1C_CAPTURE11_STOP lock ownership lost before final sample"; finish 15; fi
printf '%s\n' "$BODY_START" > "$EVID/instrumentation_start_utc.txt"
printf '%s\n' "$BODY_END" > "$EVID/instrumentation_end_utc.txt"
# Normalize CRLF before any instrumentation output check.
tr -d '\r' < "$F" > "$FN" 2>/dev/null || { echo "LOSS1C_CAPTURE11_STOP cannot normalize instrumentation output"; finish 1; }
echo "LOSS1C_CAPTURE11_TOP_RESUMED records=$(wc -l < "$TR") file=$TR"
echo "LOSS1C_CAPTURE11_RUN rc=$RC file=$F"
grep -E '^(INSTRUMENTATION_|OK \(|FAILURES|Tests run|test=|tests=|failures=)' "$FN" | sed 's/^/LOSS1C_CAPTURE11_INSTR_/' || true

STOP_STATUS=0
# Pure-bash monitor decision (no external date/awk): subsecond UTC timestamps,
# 2 s target, EVERY interval <= 3000000 us, no time regression, coverage of
# body start/end, focus takeover 0, n >= 2.  Startup samples are never dropped.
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
        # OK line must carry rc exactly 0 (not merely numeric).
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
    TR_N="$n"; TR_TAKEOVER="$takeover"; TR_BAD="$bad"; TR_FIRST_US="$first"
}
# Parse an ISO UTC timestamp with optional subsecond fraction into epoch
# microseconds (pure bash integer arithmetic, days-from-civil).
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
BODY_START_US="${BODY_START_US:-0}"
BODY_END_US="${BODY_END_US:-0}"
TR_N=0; TR_TAKEOVER=0; TR_BAD=1; TR_FIRST_US=-1
monitor_decision "$TR" "$BODY_START_US" "$BODY_END_US" "$FIRST_PKG"
echo "LOSS1C_CAPTURE11_MONITOR_SAMPLES n=$TR_N focus_takeover_count=$TR_TAKEOVER first_start_us=$TR_FIRST_US body_start_us=$BODY_START_US body_end_us=$BODY_END_US"
if [ "$TR_BAD" -ne 0 ]; then
    echo "LOSS1C_CAPTURE11_STOP top-resumed content/adb/parse/takeover or 2s coverage broken"
    finish 6
fi

echo "=== 6. instrumentation completion (exactly one test, no failures) ==="
# Shared helper: anchored lines on CRLF-normalized output; any additional
# status/final code line (even -1/-3) fails.
INSTR_OUT=$(helper instrumentation "$FN" "$RC")
INSTR_VERDICT=$(printf '%s\n' "$INSTR_OUT" | head -n 1)
INSTR_COUNTS=$(printf '%s\n' "$INSTR_OUT" | sed -n '2p')
if [ "$INSTR_VERDICT" != "OK" ]; then
    echo "LOSS1C_CAPTURE11_STOP instrumentation did not complete exactly one test cleanly (rc=$RC $INSTR_COUNTS)"
    finish 1
fi
echo "LOSS1C_CAPTURE11_INSTRUMENTATION_OK"

echo "=== 7. post-capture listing and exactly-one NEW UUID diff ==="
# Post listing probe inside run-as sh (explicit sentinels, LIST_RC, RUNAS_RC).
POST_OUT=$(gadb -s "$EP" shell "run-as $PACKAGE sh -c 'if [ ! -d . ] || [ ! -x . ] || [ ! -r . ]; then echo CWD_INACCESSIBLE; elif [ -L no_backup ]; then echo PARENT_INACCESSIBLE; elif [ ! -e no_backup ]; then echo PARENT_MISSING; elif [ ! -d no_backup ] || [ ! -x no_backup ] || [ ! -r no_backup ]; then echo PARENT_INACCESSIBLE; elif [ -L no_backup/loss1c ]; then echo ROOT_SYMLINK; elif [ ! -e no_backup/loss1c ]; then echo ROOT_MISSING; elif [ ! -d no_backup/loss1c ] || [ ! -x no_backup/loss1c ] || [ ! -r no_backup/loss1c ]; then echo ROOT_NOT_DIR; else ls -1 no_backup/loss1c; printf \"LIST_RC=%s\\n\" \"\$?\"; fi' 2>&1; echo RUNAS_RC=\$?" 2>&1 | tr -d '\r') || { echo "LOSS1C_CAPTURE11_STOP post listing transport error"; finish 7; }
printf '%s\n' "$POST_OUT" > "$PRIVATE_DIR/post-listing.txt" || { echo "LOSS1C_CAPTURE11_STOP post listing input write failed"; finish 7; }
DIFF_OUT=$(helper diff "$PRIVATE_DIR/pre-listing.txt" "$PRIVATE_DIR/post-listing.txt")
DIFF_STATUS=$(printf '%s\n' "$DIFF_OUT" | head -n 1)
NEW_UUID=$(printf '%s\n' "$DIFF_OUT" | sed -n 's/^UUID=//p' | head -n 1)
POST_LIST=$(helper root "$PRIVATE_DIR/post-listing.txt" post | sed -n 's/^ENTRY=//p')
if [ "$DIFF_STATUS" != "OK" ] || [ -z "$NEW_UUID" ]; then
    echo "LOSS1C_CAPTURE11_STOP capture diff invalid ($DIFF_STATUS)"
    finish 7
fi
if [ -z "$POST_LIST" ]; then
    : > "$EVID/post_capture_listing.txt"
else
    printf '%s\n' "$POST_LIST" | grep -v '^$' > "$EVID/post_capture_listing.txt" || true
fi
echo "LOSS1C_CAPTURE11_CAPTURE_UUID=$NEW_UUID"

echo "=== 8. binary-safe export of the fixed manifest and 60 files ==="
EXPORT_DIR="$EXPORT_ROOT/$NEW_UUID"
if [ -e "$EXPORT_DIR" ]; then
    echo "LOSS1C_CAPTURE11_STOP export destination already exists (stale/duplicate)"
    finish 8
fi
if ! export_capture "$NEW_UUID" "$EXPORT_DIR"; then
    echo "LOSS1C_CAPTURE11_STOP capture export failed"
    finish 8
fi
echo "LOSS1C_CAPTURE11_EXPORT_OK dest=$EXPORT_DIR"
echo "export_manifest_sha256=$(sha256_file "$EXPORT_DIR/manifest.json")"

echo "=== 9. offline contract validator (contract-only terminal) ==="
if [ ! -f "$LOSS1A_MANIFEST" ] || [ "$(sha256_file "$LOSS1A_MANIFEST")" != "$EXPECT_LOSS1A_MANIFEST_SHA" ]; then
    echo "LOSS1C_CAPTURE11_STOP loss-1a reference manifest missing or hash mismatch"
    echo "LOSS1C_CAPTURE11_TERMINAL=BLOCKED"
    finish 2
fi
VALIDATION_OUT="$PRIVATE_DIR/validation.txt"
VALIDATION_NORM="$PRIVATE_DIR/validation-norm.txt"
python "$VALIDATOR" --capture-dir "$EXPORT_DIR" --loss1a-manifest "$LOSS1A_MANIFEST" --report "$PRIVATE_DIR/validation.json" > "$VALIDATION_OUT" 2>&1
VRC=$?
cat "$VALIDATION_OUT"
# Normalize CRLF from the Windows Python stdout before anchored greps.
tr -d '\r' < "$VALIDATION_OUT" > "$VALIDATION_NORM"
if [ "$VRC" -eq 0 ] && grep -qx 'terminal=LOSS1C_CAPTURE_SUPPORTED' "$VALIDATION_NORM"; then
    TERMINAL="LOSS1C_CAPTURE_SUPPORTED"
    STOP_STATUS=0
elif grep -qx 'terminal=LOSS1C_CAPTURE_CONTRACT_FAILED' "$VALIDATION_NORM"; then
    TERMINAL="LOSS1C_CAPTURE_CONTRACT_FAILED"
    STOP_STATUS=2
else
    TERMINAL="BLOCKED"
    STOP_STATUS=2
fi
echo "LOSS1C_CAPTURE11_TERMINAL=$TERMINAL"
if [ -e "$LOCK_LOST_FILE" ]; then
    echo "LOSS1C_CAPTURE11_STOP lock ownership lost; session invalid"
    finish 15
fi
finish "$STOP_STATUS"
