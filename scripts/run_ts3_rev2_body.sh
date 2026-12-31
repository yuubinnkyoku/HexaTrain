#!/bin/bash
# B3+R2 ts-3 rev2 24-step rectangular training-step closed-loop probe
# (Mode 54, ffn_w1 [64,128] then ffn_w2 [128,64]) — schema 0x0C2A5017, stamp 0x0C2A6014.
#
# Binding pre-registration: docs/hmx-v81-ts3-rev2-device-prereg.md.
# One gate acquisition, one session, one identity call, ONE body run, retry 0.
# All adb calls use -s "$EP". No adb call is made outside the gate.
# The owner target serial is pinned by SHA-256 of its ASCII bytes (no newline);
# the raw serial and endpoint never appear in the repository or evidence.
#
# Invocation (after Phase B PASS and with standing approval in force):
#
#   bash scripts/run_ts3_rev2_body.sh > docs/evidence/ts3-body-0x0C2A6014/session.txt 2>&1
#
# Revision 2: the script first performs the mechanical argument self-check
# WITHOUT acquiring the gate.  Only on PASS does it claim the evidence slot,
# verify the offline digests, and exec gate.sh inside the acquired gate.  The
# self-check output and checked line are in the same session log.  Do not wrap
# this script in another gate invocation.  No --timeout: block until acquired.
# Every exit path (including gate acquisition failure and stop rules) writes
# the section-6 evidence (D8 r2 lesson).
set -u
set -o pipefail
export MSYS_NO_PATHCONV=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WT="$(cd "$SCRIPT_DIR/.." && pwd -W 2>/dev/null || pwd)"
STAMP="0x0C2A6014"
SKEL="$WT/build/d8skel/ts3-rev2-body-r1.so"
HOSTEXE="$WT/build/n1host/ts3rev2/hexatrain_hmx_acc_residual_test"
STUB="$WT/build/n1host/libhexatrain_hmx_acc_residual.so"
EXPECT_SHA="0f25a8f96e2a8ddb8f52da59d53feb6fb415d1706362ac321b2b607608fba133"
EXPECT_HOST_SHA="2ce9e10ea4c9b1d833073bc120a2fb457e072cc28df97cd0d513279cf922982b"
EXPECT_STUB_SHA="045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1"
EVID="$WT/docs/evidence/ts3-body-$STAMP"
DEVDIR="/data/local/tmp/ts3rev2"
DEV_EVID="$DEVDIR/evidence/ts3-body-$STAMP"
PROJECT="hexatrain-ts3rev2"
OWNER_SERIAL_SHA="9a0a31113f392038ea998ba828c8f430edc672839741c2036ae6b7aae03da443"
GATE="/d/npu-gate/gate.sh"
EVIDENCE_OPENED=0

# Serial hash of an ASCII string with no trailing newline.
sha256_ascii() {
    printf '%s' "$1" | sha256sum | cut -d ' ' -f1
}

# Write the section-6 evidence files on every exit path.
finish() {
    local rc="$1"
    trap - EXIT
    if [ "$EVIDENCE_OPENED" = "1" ]; then
        {
            echo "end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
            echo "stop_status=$rc"
        } >> "$EVID/run_utc.txt" 2>/dev/null || true
        if [ -n "${EP:-}" ]; then
            adb -s "$EP" shell "ls -la $DEV_EVID" > "$EVID/device_dir.txt" 2>&1 || true
        fi
        bash "$GATE" status > "$EVID/gate_status.txt" 2>&1 || true
        echo "evidence_files:"
        ls -la "$EVID" 2>/dev/null || true
    fi
    echo "TS3_BODY_SESSION_COMPLETE STOP_STATUS=$rc"
    if [ "$rc" -ne 0 ]; then exit 4; fi
    exit 0
}

require_phase_b() {
    RECORD="docs/evidence/ts3-body-$STAMP/PREVALIDATION.md"
    [ "$(git -C "$WT" branch --show-current)" = "codex/hmx-ts3-rev2-20261231" ] &&
        git -C "$WT" show "HEAD:$RECORD" | grep -Fx 'phase_b=PASS' >/dev/null &&
        git -C "$WT" diff --quiet HEAD -- scripts/run_ts3_rev2_body.sh "$RECORD" &&
        [ ! -e "$EVID/run_utc.txt" ] && [ ! -e "$EVID/body-stdout.txt" ] || {
        echo "TS3_BODY_STOP missing committed Phase B PASS or prior session"
        exit 91
    }
}

if [ "${TS3_BODY_INSIDE_GATE:-0}" != "1" ]; then
    CHECK_FILE="$SCRIPT_DIR/run_ts3_rev2_body.sh"
    RUN_COUNT=$(grep -Ec '^[[:space:]]*adb .*\./hexatrain_hmx_acc_residual_test 6 54"' "$CHECK_FILE" || true)
    RUN_LINE=$(grep -nE '^[[:space:]]*adb .*\./hexatrain_hmx_acc_residual_test 6 54"' "$CHECK_FILE" | head -n 1 || true)
    BAD_LINE=$(grep -nE '^[[:space:]]*adb .*hexatrain_hmx_acc_residual_test 6 (5[0123]|49)"' "$CHECK_FILE" | head -n 1 || true)
    ALL_RUNS=$(grep -Ec '^[[:space:]]*adb .*\./hexatrain_hmx_acc_residual_test ' "$CHECK_FILE" || true)
    if [ "$ALL_RUNS" -eq 2 ] && [ "$RUN_COUNT" -eq 1 ] && [ -n "$RUN_LINE" ] && [ -z "$BAD_LINE" ]; then
        echo "ts3_runner_preflight=PASS"
        echo "ts3_runner_preflight_expected=./hexatrain_hmx_acc_residual_test 6 54"
        echo "ts3_runner_preflight_checked_line=$RUN_LINE"
        echo "ts3_runner_preflight_old_mode_arguments=absent"
        if [ "${TS3_BODY_PREFLIGHT_ONLY:-0}" = "1" ]; then
            echo "ts3_runner_preflight_only=1 (gate skipped)"
            exit 0
        fi
        require_phase_b
        for DIGEST in "$EXPECT_SHA" "$EXPECT_HOST_SHA" "$EXPECT_STUB_SHA"; do
            if ! printf '%s' "$DIGEST" | grep -Eq '^[0-9a-f]{64}$' || \
               printf '%s' "$DIGEST" | grep -q '^0\{64\}$'; then
                echo "ts3_runner_hash_preflight=FAIL (missing or malformed offline build hash)"
                echo "TS3_BODY_STOP expected digests must be fixed before gate acquisition"
                exit 92
            fi
        done
        for FILE in "$SKEL" "$HOSTEXE" "$STUB"; do
            case "$FILE" in
                "$SKEL") WANT="$EXPECT_SHA" ;;
                "$HOSTEXE") WANT="$EXPECT_HOST_SHA" ;;
                "$STUB") WANT="$EXPECT_STUB_SHA" ;;
            esac
            [ "$(sha256sum "$FILE" | cut -d ' ' -f1)" = "$WANT" ] || exit 92
        done
        echo "ts3_runner_hash_preflight=PASS"
        mkdir -p "$EVID" || exit 93
        mkdir "$EVID/.gate-claimed" || exit 93
        {
            echo "start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
            echo "stamp=$STAMP"
        } > "$EVID/run_utc.txt" || exit 93
        EVIDENCE_OPENED=1
        # Gate fail-closed: an unreadable gate or another owner's lock stops.
        GST=$(bash "$GATE" status 2>&1) || { echo "TS3_BODY_STOP gate status unreadable"; finish 16; }
        if printf '%s' "$GST" | grep -q '^lock: *HELD' && \
           ! printf '%s' "$GST" | grep -q "^lock: *HELD project=$PROJECT"; then
            echo "TS3_BODY_STOP gate held by another project"
            finish 16
        fi
        export TS3_BODY_INSIDE_GATE=1
        exec bash "$GATE" with --project "$PROJECT" --min-mem 1 -- \
            bash "$CHECK_FILE" "$@"
    fi
    echo "ts3_runner_preflight=FAIL"
    echo "ts3_runner_preflight_expected=./hexatrain_hmx_acc_residual_test 6 54"
    echo "ts3_runner_preflight_match_count=$RUN_COUNT"
    echo "ts3_runner_preflight_checked_line=$RUN_LINE"
    echo "ts3_runner_preflight_old_mode_line=$BAD_LINE"
    echo "TS3_BODY_STOP argument preflight failed; gate was not acquired"
    exit 90
fi

# Inside the gate.  Everything below writes evidence on every exit path.
EVIDENCE_OPENED=1
finish_on_exit() {
    local rc=$?
    trap - EXIT
    finish "$rc"
}
trap finish_on_exit EXIT

require_phase_b
[ -d "$EVID/.gate-claimed" ] || finish 93
mkdir "$EVID/.session-claimed" || finish 93

echo "=== 0b. lock ownership assertion ==="
OWNER=$(bash "$GATE" status 2>/dev/null \
        | sed -n 's/^lock: *HELD project=\([^ ]*\).*/\1/p' | head -1)
echo "lock_owner=$OWNER expected=$PROJECT"
if [ "$OWNER" != "$PROJECT" ]; then
    echo "TS3_BODY_STOP lock ownership stolen or unreadable"
    finish 15
fi
echo "TS3_BODY_LOCK_OK"

echo "=== 0. adb server (inside the gate) ==="
adb start-server >/dev/null 2>&1 || true
ADB_OK=0
for i in 1 2 3 4 5; do
    if adb devices >/dev/null 2>&1; then ADB_OK=1; echo "adb_server=OK attempt=$i"; break; fi
    sleep 3
done
if [ "$ADB_OK" -ne 1 ]; then
    echo "TS3_BODY_STOP adb server unavailable"
    finish 14
fi

echo "=== 1. Tier 2 identity (owner serial pinned by SHA-256) ==="
INVENTORY=$(adb devices | tr -d '\r') || finish 10
mapfile -t ONLINE < <(awk '$2=="device" {print $1}' <<< "$INVENTORY" | LC_ALL=C sort)
[ "${#ONLINE[@]}" -gt 0 ] || finish 10
SER=
EP=
for CANDIDATE in "${ONLINE[@]}"; do
    ID=$(adb -s "$CANDIDATE" shell getprop ro.serialno | tr -d '\r') || finish 10
    BOOT=$(adb -s "$CANDIDATE" shell getprop ro.boot.serialno | tr -d '\r') || finish 10
    QEMU=$(adb -s "$CANDIDATE" shell getprop ro.kernel.qemu | tr -d '\r') || finish 10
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
MEMAVAIL_KB=$(adb -s "$EP" shell "grep MemAvailable /proc/meminfo" | awk '{print $2}' | tr -d '\r')
echo "mem_available_kb=$MEMAVAIL_KB"
if ! [[ "$MEMAVAIL_KB" =~ ^[0-9]+$ ]] || [ "$MEMAVAIL_KB" -lt 1048576 ]; then
    echo "TS3_BODY_STOP memory pressure, MemAvailable=${MEMAVAIL_KB}kB < 1 GB"
    finish 13
fi
echo "TS3_BODY_MEM_OK"

# Fail closed if the Android app, instrumentation or another RPC probe is live.
PROCS=$(adb -s "$EP" shell ps -A -o NAME | tr -d '\r') || finish 14
if ! grep -qx 'init' <<< "$PROCS" ||
   grep -Eq 'com.yuubinnkyoku.phonelm|hexatrain_hmx|phonelm' <<< "$PROCS"; then
    echo "TS3_BODY_STOP active process or unreadable process list"
    finish 14
fi
echo "TS3_BODY_ACTIVE_RUN_CLEAR"
echo "=== 2. deploy ==="
adb -s "$EP" shell "mkdir -p $DEVDIR $DEV_EVID" || finish 11
adb -s "$EP" push "$SKEL" "$DEVDIR/libhexatrain_hmx_acc_residual_skel.so" 2>&1 | tail -1 || finish 11
adb -s "$EP" push "$STUB" "$DEVDIR/libhexatrain_hmx_acc_residual.so" 2>&1 | tail -1 || finish 11
adb -s "$EP" push "$HOSTEXE" "$DEVDIR/hexatrain_hmx_acc_residual_test" 2>&1 | tail -1 || finish 11
adb -s "$EP" shell "chmod 755 $DEVDIR/hexatrain_hmx_acc_residual_test"

echo "=== 3. digest ==="
GOT=$(adb -s "$EP" shell "sha256sum $DEVDIR/libhexatrain_hmx_acc_residual_skel.so" | awk '{print $1}' | tr -d '\r')
echo "device_sha256=$GOT"
echo "expected_sha256=$EXPECT_SHA"
if [ "$GOT" != "$EXPECT_SHA" ]; then
    echo "TS3_BODY_STOP digest mismatch"
    finish 11
fi
GOTH=$(adb -s "$EP" shell "sha256sum $DEVDIR/hexatrain_hmx_acc_residual_test" | awk '{print $1}' | tr -d '\r')
GOTS=$(adb -s "$EP" shell "sha256sum $DEVDIR/libhexatrain_hmx_acc_residual.so" | awk '{print $1}' | tr -d '\r')
echo "device_host_sha256=$GOTH expected=$EXPECT_HOST_SHA"
echo "device_stub_sha256=$GOTS expected=$EXPECT_STUB_SHA"
if [ "$GOTH" != "$EXPECT_HOST_SHA" ] || [ "$GOTS" != "$EXPECT_STUB_SHA" ]; then
    echo "TS3_BODY_STOP host/stub digest mismatch"
    finish 11
fi
echo "TS3_BODY_DIGEST_OK"

echo "=== 4. identity ==="
adb -s "$EP" shell "cd $DEVDIR && LD_LIBRARY_PATH=$DEVDIR ADSP_LIBRARY_PATH=$DEVDIR ./hexatrain_hmx_acc_residual_test 6 30 -strict-build-id" > "$EVID/identity.txt" 2>&1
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

echo "=== 5. TS-3 rev2 body (q=6, mode=54), one run, no retry ==="
F="$EVID/body-stdout.txt"
TR="$EVID/top-resumed.txt"
: > "$TR"
# Record resumed activity content and UTC timestamp every 2 seconds.
( while true; do
    TS=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    RES=$(adb -s "$EP" shell dumpsys activity activities 2>/dev/null | grep -m1 'mResumedActivity' | tr -d '\r')
    printf '%s|%s\n' "$TS" "$RES" >> "$TR" 2>/dev/null
    sleep 2
  done ) &
MON=$!
adb -s "$EP" shell "cd $DEVDIR && LD_LIBRARY_PATH=$DEVDIR ADSP_LIBRARY_PATH=$DEVDIR ./hexatrain_hmx_acc_residual_test 6 54" > "$F" 2>&1
RC=$?
kill $MON 2>/dev/null; wait $MON 2>/dev/null || true
echo "TS3_BODY_TOP_RESUMED records=$(wc -l < "$TR") file=$TR"
echo "TS3_BODY_RUN rc=$RC file=$F"
grep '^ts3_' "$F" | grep -v '^ts3_slots=' | grep -v '^ts3_meta=' | sed 's/^/TS3_BODY_/' || true
grep "^ts3_slots=" "$F" | sed 's/^ts3_slots=//' | tr -d '\r' > "$EVID/body-slots.csv" || true
grep "^ts3_meta=" "$F" | sed 's/^ts3_meta=//' | tr -d '\r' > "$EVID/body-meta.csv" || true

STOP_STATUS=0
# Resumed content and 2-second continuity validation.
TR_OK=1
awk -F'|' '
  NR == 1 { first = 1; prev = -1 }
  {
    if ($2 !~ /mResumedActivity/) { bad = 1 }
    if (NF < 2) { bad = 1 }
    cmd = "date -u -d " $1 " +%s"
    cmd | getline t
    close(cmd)
    if (t !~ /^[0-9]+$/) { bad = 1 }
    if (prev >= 0 && t - prev > 3) { bad = 1 }
    if (prev >= 0 && t - prev < 0) { bad = 1 }
    prev = t
    n++
  }
  END { if (n < 1 || bad) exit 1 }
' "$TR" || TR_OK=0
if [ "$TR_OK" -ne 1 ]; then
    echo "TS3_BODY_STOP top-resumed content missing or 2s continuity broken"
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

printf '%s  ts3-rev2-body-r1.so\n' "$GOT" > "$EVID/skel.sha256"
finish "$STOP_STATUS"