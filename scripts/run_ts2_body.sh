#!/bin/bash
# B3+R2 ts-2 24-step training-step closed-loop probe (Mode 53, 64x64) — schema 0x0C2A5015, stamp 0x0C2A6012.
#
# Binding pre-registration: docs/hmx-v81-ts2-device-prereg.md.
# One gate acquisition, one session, one identity call, ONE body run, retry 0.
# All adb calls use -s "$EP". The gate is started with NPU_ADB_SERIAL (the
# §3a endpoint-selection convention); no adb call is made outside the gate.
#
# Invocation (after Phase B PASS and with standing approval in force):
#
#   bash scripts/run_ts2_body.sh > docs/evidence/ts2-body-0x0C2A6012/session.txt 2>&1
#
# Revision 1: the script first performs the mechanical argument self-check
# WITHOUT acquiring the gate.  Only on PASS does it call gate.sh (project
# and min-mem below) and re-exec itself inside the gate.  The self-check
# output and checked line are in the same session log.  Do not wrap this
# script in another gate invocation.  No --timeout: block until acquired.
# This script always writes section-6 evidence, also when a stop rule ends the
# session early (D8 r2 lesson).
set -u
set -o pipefail
export MSYS_NO_PATHCONV=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WT="$(cd "$SCRIPT_DIR/.." && pwd -W 2>/dev/null || pwd)"
STAMP="0x0C2A6012"
SKEL="$WT/build/d8skel/ts2-body-r1.so"
HOSTEXE="$WT/build/n1host/hexatrain_hmx_acc_residual_test"
STUB="$WT/build/n1host/libhexatrain_hmx_acc_residual.so"
EXPECT_SHA="a2ee7e63820baf1563befad7bbbf50e81a78339225ac25ece152efbba7f9eba3"
EXPECT_HOST_SHA="53fad99de249ab8c4ce9653cc35c9dd3fd985c767f71223d7c7059c94d18b375"
EXPECT_STUB_SHA="045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1"
EVID="$WT/docs/evidence/ts2-body-$STAMP"
DEVDIR="/data/local/tmp/ts2"
DEV_EVID="$DEVDIR/evidence/ts2-body-$STAMP"
PROJECT="hexatrain-ts2"
TARGET_SERIAL="${NPU_ADB_SERIAL:-}"

require_phase_b() {
    RECORD="docs/evidence/ts2-body-$STAMP/PREVALIDATION.md"
    [ "$(git -C "$WT" branch --show-current)" = "codex/hmx-ts2-20261229" ] &&
        git -C "$WT" show "HEAD:$RECORD" | grep -Fx 'phase_b=PASS' >/dev/null &&
        git -C "$WT" diff --quiet HEAD -- scripts/run_ts2_body.sh "$RECORD" &&
        [ ! -e "$EVID/run_utc.txt" ] && [ ! -e "$EVID/body-stdout.txt" ] || {
        echo "TS2_BODY_STOP missing committed Phase B PASS or prior session"
        exit 91
    }
}

# Revision 1 pre-gate self-check (N1/full-tile argument checks retained).
# Running this script is the only gate entry: outer invocation checks the
# exact Mode 53 argument line before any gate acquisition, then execs gate.sh
# with this script (and the environment marker) inside the acquired gate.
if [ "${TS2_BODY_INSIDE_GATE:-0}" != "1" ]; then
    CHECK_FILE="$SCRIPT_DIR/run_ts2_body.sh"
    RUN_COUNT=$(grep -Ec '^[[:space:]]*adb .*\./hexatrain_hmx_acc_residual_test 6 53"' "$CHECK_FILE" || true)
    RUN_LINE=$(grep -nE '^[[:space:]]*adb .*\./hexatrain_hmx_acc_residual_test 6 53"' "$CHECK_FILE" | head -n 1 || true)
    BAD_LINE=$(grep -nE '^[[:space:]]*adb .*hexatrain_hmx_acc_residual_test 6 (5[012]|49)"' "$CHECK_FILE" | head -n 1 || true)
    ALL_RUNS=$(grep -Ec '^[[:space:]]*adb .*\./hexatrain_hmx_acc_residual_test ' "$CHECK_FILE" || true)
    if [ "$ALL_RUNS" -eq 2 ] && [ "$RUN_COUNT" -eq 1 ] && [ -n "$RUN_LINE" ] && [ -z "$BAD_LINE" ]; then
        echo "ts2_runner_preflight=PASS"
        echo "ts2_runner_preflight_expected=./hexatrain_hmx_acc_residual_test 6 53"
        echo "ts2_runner_preflight_checked_line=$RUN_LINE"
        echo "ts2_runner_preflight_old_mode_arguments=absent"
        if [ "${TS2_BODY_PREFLIGHT_ONLY:-0}" = "1" ]; then
            echo "ts2_runner_preflight_only=1 (gate skipped)"
            exit 0
        fi
        require_phase_b
        for DIGEST in "$EXPECT_SHA" "$EXPECT_HOST_SHA" "$EXPECT_STUB_SHA"; do
            if ! printf '%s' "$DIGEST" | grep -Eq '^[0-9a-f]{64}$'; then
                echo "ts2_runner_hash_preflight=FAIL (missing or malformed offline build hash)"
                echo "TS2_BODY_STOP expected digests must be fixed before gate acquisition"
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
        echo "ts2_runner_hash_preflight=PASS"
        mkdir "$EVID/.gate-claimed" || exit 93
        export TS2_BODY_INSIDE_GATE=1
        exec bash /d/npu-gate/gate.sh with --project "$PROJECT" --min-mem 1 -- \
            bash "$CHECK_FILE" "$@"
    fi
    echo "ts2_runner_preflight=FAIL"
    echo "ts2_runner_preflight_expected=./hexatrain_hmx_acc_residual_test 6 53"
    echo "ts2_runner_preflight_match_count=$RUN_COUNT"
    echo "ts2_runner_preflight_checked_line=$RUN_LINE"
    echo "ts2_runner_preflight_old_mode_line=$BAD_LINE"
    echo "TS2_BODY_STOP argument preflight failed; gate was not acquired"
    exit 90
fi

require_phase_b
[ -d "$EVID/.gate-claimed" ] || exit 93
mkdir "$EVID/.session-claimed" || exit 93
{
  echo "start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "stamp=$STAMP"
} > "$EVID/run_utc.txt"

echo "=== 0b. lock ownership assertion ==="
OWNER=$(bash /d/npu-gate/gate.sh status 2>/dev/null \
        | sed -n 's/^lock: *HELD project=\([^ ]*\).*/\1/p' | head -1)
echo "lock_owner=$OWNER expected=$PROJECT"
if [ "$OWNER" != "$PROJECT" ]; then
    echo "TS2_BODY_STOP lock ownership stolen or unreadable"
    exit 15
fi
echo "TS2_BODY_LOCK_OK"

echo "=== 0. adb server (inside the gate) ==="
adb start-server >/dev/null 2>&1 || true
ADB_OK=0
for i in 1 2 3 4 5; do
    if adb devices >/dev/null 2>&1; then ADB_OK=1; echo "adb_server=OK attempt=$i"; break; fi
    sleep 3
done
if [ "$ADB_OK" -ne 1 ]; then
    echo "TS2_BODY_STOP adb server unavailable"
    exit 14
fi

echo "=== 1. Tier 2 identity ==="
INVENTORY=$(adb devices | tr -d '\r') || exit 10
mapfile -t ONLINE < <(awk '$2=="device" {print $1}' <<< "$INVENTORY" | LC_ALL=C sort)
[ "${#ONLINE[@]}" -gt 0 ] || exit 10
SER=
EP=
for CANDIDATE in "${ONLINE[@]}"; do
    ID=$(adb -s "$CANDIDATE" shell getprop ro.serialno | tr -d '\r') || exit 10
    BOOT=$(adb -s "$CANDIDATE" shell getprop ro.boot.serialno | tr -d '\r') || exit 10
    QEMU=$(adb -s "$CANDIDATE" shell getprop ro.kernel.qemu | tr -d '\r') || exit 10
    if [ -z "$ID" ] || [ "$ID" != "$BOOT" ] || [ -n "$QEMU" ] ||
       { [ -n "$SER" ] && [ "$SER" != "$ID" ]; }; then
        echo "TS2_BODY_STOP ambiguous identity or emulator"
        exit 10
    fi
    SER=$ID
    if [ "$CANDIDATE" = "$TARGET_SERIAL" ] || { [ -z "$TARGET_SERIAL" ] && [ -z "$EP" ]; }; then
        EP=$CANDIDATE
    fi
done
[ -n "$EP" ] || exit 10
echo "TS2_BODY_DEVICE_OK online_endpoints=${#ONLINE[@]}"

echo "=== 1b. host memory pre-flight ==="
MEMAVAIL_KB=$(adb -s "$EP" shell "grep MemAvailable /proc/meminfo" | awk '{print $2}' | tr -d '\r')
echo "mem_available_kb=$MEMAVAIL_KB"
if ! [[ "$MEMAVAIL_KB" =~ ^[0-9]+$ ]] || [ "$MEMAVAIL_KB" -lt 1048576 ]; then
    echo "TS2_BODY_STOP memory pressure, MemAvailable=${MEMAVAIL_KB}kB < 1 GB"
    exit 13
fi
echo "TS2_BODY_MEM_OK"

# Fail closed if the Android app, instrumentation or another RPC probe is live.
PROCS=$(adb -s "$EP" shell ps -A -o NAME | tr -d '\r') || exit 14
if ! grep -qx 'init' <<< "$PROCS" ||
   grep -Eq 'com.yuubinnkyoku.phonelm|hexatrain_hmx|phonelm' <<< "$PROCS"; then
    echo "TS2_BODY_STOP active process or unreadable process list"
    exit 14
fi
echo "=== 2. deploy ==="
adb -s "$EP" shell "mkdir -p $DEVDIR $DEV_EVID" || exit 11
adb -s "$EP" push "$SKEL" "$DEVDIR/libhexatrain_hmx_acc_residual_skel.so" 2>&1 | tail -1 || exit 11
adb -s "$EP" push "$STUB" "$DEVDIR/libhexatrain_hmx_acc_residual.so" 2>&1 | tail -1 || exit 11
adb -s "$EP" push "$HOSTEXE" "$DEVDIR/hexatrain_hmx_acc_residual_test" 2>&1 | tail -1 || exit 11
adb -s "$EP" shell "chmod 755 $DEVDIR/hexatrain_hmx_acc_residual_test"

echo "=== 3. digest ==="
GOT=$(adb -s "$EP" shell "sha256sum $DEVDIR/libhexatrain_hmx_acc_residual_skel.so" | awk '{print $1}' | tr -d '\r')
echo "device_sha256=$GOT"
echo "expected_sha256=$EXPECT_SHA"
if [ "$GOT" != "$EXPECT_SHA" ]; then
    echo "TS2_BODY_STOP digest mismatch"
    exit 11
fi
GOTH=$(adb -s "$EP" shell "sha256sum $DEVDIR/hexatrain_hmx_acc_residual_test" | awk '{print $1}' | tr -d '\r')
GOTS=$(adb -s "$EP" shell "sha256sum $DEVDIR/libhexatrain_hmx_acc_residual.so" | awk '{print $1}' | tr -d '\r')
echo "device_host_sha256=$GOTH expected=$EXPECT_HOST_SHA"
echo "device_stub_sha256=$GOTS expected=$EXPECT_STUB_SHA"
if [ "$GOTH" != "$EXPECT_HOST_SHA" ] || [ "$GOTS" != "$EXPECT_STUB_SHA" ]; then
    echo "TS2_BODY_STOP host/stub digest mismatch"
    exit 11
fi
echo "TS2_BODY_DIGEST_OK"

echo "=== 4. identity ==="
adb -s "$EP" shell "cd $DEVDIR && LD_LIBRARY_PATH=$DEVDIR ADSP_LIBRARY_PATH=$DEVDIR ./hexatrain_hmx_acc_residual_test 6 30 -strict-build-id" > "$EVID/identity.txt" 2>&1
IDRC=$?
cat "$EVID/identity.txt"
if [ $IDRC -ne 0 ]; then
    echo "TS2_BODY_STOP identity rc=$IDRC"
    exit 12
fi
if ! grep -q "^IDENTITY_OK=PASS" "$EVID/identity.txt"; then
    echo "TS2_BODY_STOP identity did not report PASS"
    exit 12
fi
if ! grep -q "build_id_status=MATCH" "$EVID/identity.txt"; then
    echo "TS2_BODY_STOP build_id_status is not MATCH"
    exit 12
fi
echo "TS2_BODY_IDENTITY_OK"

[ "$(adb -s "$EP" shell getprop ro.serialno | tr -d '\r')" = "$SER" ] || exit 10
echo "=== 5. TS-2 body (q=6, mode=53), one run, no retry ==="
F="$EVID/body-stdout.txt"
adb -s "$EP" shell "cd $DEVDIR && LD_LIBRARY_PATH=$DEVDIR ADSP_LIBRARY_PATH=$DEVDIR ./hexatrain_hmx_acc_residual_test 6 53" > "$F" 2>&1
RC=$?
echo "TS2_BODY_RUN rc=$RC file=$F"
grep '^ts2_' "$F" | grep -v '^ts2_slots=' | grep -v '^ts2_meta=' | sed 's/^/TS2_BODY_/' || true
grep "^ts2_slots=" "$F" | sed 's/^ts2_slots=//' | tr -d '\r' > "$EVID/body-slots.csv" || true
grep "^ts2_meta=" "$F" | sed 's/^ts2_meta=//' | tr -d '\r' > "$EVID/body-meta.csv" || true

STOP_STATUS=0
if ! awk -F, 'NF != 294912 {exit 1} END {if (NR != 1) exit 1}' "$EVID/body-slots.csv" ||
   ! awk -F, 'NF != 1024 {exit 1} END {if (NR != 1) exit 1}' "$EVID/body-meta.csv"; then
    echo "TS2_BODY_STOP HOST_CONTRACT_FAILED incomplete capture"
    STOP_STATUS=5
elif [ $RC -ne 0 ]; then
    echo "TS2_BODY_STOP body returned rc=$RC; the budget has no retry"
    STOP_STATUS=1
elif ! grep -q "^ts2_contract=PASS" "$F"; then
    echo "TS2_BODY_STOP contract gate did not pass; no numeric interpretation"
    STOP_STATUS=2
else
    LABEL=$(sed -n 's/^ts2_label=//p' "$F" | head -1 | tr -d '\r')
    case "$LABEL" in
        B3_R2_REALSHAPE_TRAINSTEP_OUT_OF_BAND|B3_R2_REALSHAPE_TRAINSTEP_WITHIN_PREREG_BAND) ;;
        *)
            echo "TS2_BODY_STOP label '$LABEL' is not a registered terminal class"
            STOP_STATUS=3
            ;;
    esac
fi

echo "=== 6. evidence (also reached on a stop-rule exit) ==="
printf '%s  ts2-body-r1.so\n' "$GOT" > "$EVID/skel.sha256"
adb -s "$EP" shell "ls -la $DEV_EVID" > "$EVID/device_dir.txt" 2>&1 || true
bash /d/npu-gate/gate.sh status > "$EVID/gate_status.txt" 2>&1 || true
{
  echo "end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "stop_status=$STOP_STATUS"
} >> "$EVID/run_utc.txt"
echo "evidence_files:"
ls -la "$EVID"

echo "TS2_BODY_SESSION_COMPLETE STOP_STATUS=$STOP_STATUS"
if [ "$STOP_STATUS" -ne 0 ]; then exit 4; fi
exit 0
