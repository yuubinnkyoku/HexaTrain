#!/bin/bash
# B3+R2 realshape stage 1 (Mode 50, revision 1) — stamp 0x0C2A6008.
#
# Binding pre-registration: docs/hmx-v81-realshape-device-prereg-1.md (rev2).
# One gate acquisition, one session, one identity call, ONE body run, retry 0.
# All adb calls use -s "$EP". The gate is started with NPU_ADB_SERIAL (the
# §3a endpoint-selection convention); no adb call is made outside the gate.
#
# Invocation (after Phase B PASS and with standing approval in force):
#
#   bash scripts/run_realshape_body.sh > docs/evidence/realshape-body-0x0C2A6008/session.txt 2>&1
#
# Revision 1: the script first performs the mechanical argument self-check
# WITHOUT acquiring the gate.  Only on PASS does it call gate.sh (project
# and min-mem below) and re-exec itself inside the gate.  The self-check
# output and checked line are in the same session log.  Do not wrap this
# script in another gate invocation.  No --timeout: block until acquired.
# This script always writes section-6 evidence, also when a stop rule ends the
# session early (D8 r2 lesson).
set -u
export MSYS_NO_PATHCONV=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WT="$(cd "$SCRIPT_DIR/.." && pwd -W 2>/dev/null || pwd)"
STAMP="0x0C2A6008"
SKEL="$WT/build/d8skel/realshape-body-r1.so"
HOSTEXE="$WT/build/n1host/hexatrain_hmx_acc_residual_test"
STUB="$WT/build/n1host/libhexatrain_hmx_acc_residual.so"
EXPECT_SHA="05717ea366521ead391de5bfe431ba900beea20d1db3ceac8af005d8ec212a11"
EXPECT_HOST_SHA="5a121b3f50591ec61aa8411f96aca3d210f5d5615758fd758a570f030889513e"
EXPECT_STUB_SHA="045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1"
EVID="$WT/docs/evidence/realshape-body-$STAMP"
DEVDIR="/data/local/tmp/rs1"
DEV_EVID="$DEVDIR/evidence/realshape-body-$STAMP"
PROJECT="hexatrain-realshape-1"
TARGET_SERIAL="${NPU_ADB_SERIAL:-}"

# Revision 1 pre-gate self-check (N1/full-tile argument checks retained).
# Running this script is the only gate entry: outer invocation checks the
# exact Mode 50 argument line before any gate acquisition, then execs gate.sh
# with this script (and the environment marker) inside the acquired gate.
if [ "${RS_BODY_INSIDE_GATE:-0}" != "1" ]; then
    CHECK_FILE="$SCRIPT_DIR/run_realshape_body.sh"
    RUN_COUNT=$(grep -Ec '^[[:space:]]*adb .*\./hexatrain_hmx_acc_residual_test 6 50"' "$CHECK_FILE" || true)
    RUN_LINE=$(grep -nE '^[[:space:]]*adb .*\./hexatrain_hmx_acc_residual_test 6 50"' "$CHECK_FILE" | head -n 1 || true)
    OLD_ARG="6 $(printf '%s%s' 4 7)"
    OLD_ARG2="6 $(printf '%s%s' 4 8)"
    OLD_ARG3="6 $(printf '%s%s' 4 9)"
    BAD_LINE=$(grep -nF -- "$OLD_ARG" "$CHECK_FILE" | head -n 1 || true)
    BAD_LINE2=$(grep -nF -- "$OLD_ARG2" "$CHECK_FILE" | head -n 1 || true)
    BAD_LINE3=$(grep -nF -- "$OLD_ARG3" "$CHECK_FILE" | head -n 1 || true)
    if [ "$RUN_COUNT" -eq 1 ] && [ -n "$RUN_LINE" ] && [ -z "$BAD_LINE" ] && [ -z "$BAD_LINE2" ] && [ -z "$BAD_LINE3" ]; then
        echo "rs_runner_preflight=PASS"
        echo "rs_runner_preflight_expected=./hexatrain_hmx_acc_residual_test 6 50"
        echo "rs_runner_preflight_checked_line=$RUN_LINE"
        echo "rs_runner_preflight_old_mode_arguments=absent"
        if [ "${RS_BODY_PREFLIGHT_ONLY:-0}" = "1" ]; then
            echo "rs_runner_preflight_only=1 (gate skipped)"
            exit 0
        fi
        export RS_BODY_INSIDE_GATE=1
        exec bash /d/npu-gate/gate.sh with --project "$PROJECT" --min-mem 1 -- \
            bash "$CHECK_FILE" "$@"
    fi
    echo "rs_runner_preflight=FAIL"
    echo "rs_runner_preflight_expected=./hexatrain_hmx_acc_residual_test 6 50"
    echo "rs_runner_preflight_match_count=$RUN_COUNT"
    echo "rs_runner_preflight_checked_line=$RUN_LINE"
    echo "rs_runner_preflight_old_mode_line=$BAD_LINE"
    echo "rs_runner_preflight_old_mode_line2=$BAD_LINE2"
    echo "rs_runner_preflight_old_mode_line3=$BAD_LINE3"
    echo "RS_BODY_STOP argument preflight failed; gate was not acquired"
    exit 90
fi

mkdir -p "$EVID"
{
  echo "start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "stamp=$STAMP"
} > "$EVID/run_utc.txt"

echo "=== 0b. lock ownership assertion ==="
OWNER=$(bash /d/npu-gate/gate.sh status 2>/dev/null \
        | sed -n 's/^lock: *HELD project=\([^ ]*\).*/\1/p' | head -1)
echo "lock_owner=$OWNER expected=$PROJECT"
if [ "$OWNER" != "$PROJECT" ]; then
    echo "RS_BODY_STOP lock ownership stolen or unreadable"
    exit 15
fi
echo "RS_BODY_LOCK_OK"

echo "=== 0. adb server (inside the gate) ==="
adb start-server >/dev/null 2>&1 || true
ADB_OK=0
for i in 1 2 3 4 5; do
    if adb devices >/dev/null 2>&1; then ADB_OK=1; echo "adb_server=OK attempt=$i"; break; fi
    sleep 3
done
if [ "$ADB_OK" -ne 1 ]; then
    echo "RS_BODY_STOP adb server unavailable"
    exit 14
fi

echo "=== 1. Tier 2 identity ==="
DEVCOUNT=$(adb devices | sed -n '2,$p' | grep -c "device$")
echo "online_endpoints=$DEVCOUNT"
if [ -n "$TARGET_SERIAL" ]; then
    EP="$TARGET_SERIAL"
    if ! adb devices | sed -n '2,$p' | awk '{print $1}' | grep -Fxq "$EP"; then
        echo "RS_BODY_STOP selected endpoint $EP is not an online device"
        exit 10
    fi
    echo "selected_endpoint=$EP via NPU_ADB_SERIAL (online endpoints total=$DEVCOUNT)"
else
    if [ "$DEVCOUNT" -ne 1 ]; then
        echo "RS_BODY_STOP expected exactly one online endpoint, got $DEVCOUNT"
        exit 10
    fi
    EP=$(adb devices | sed -n '2,$p' | grep "device$" | awk '{print $1}')
fi
SER=$(adb -s "$EP" shell getprop ro.serialno | tr -d '\r')
BOOT=$(adb -s "$EP" shell getprop ro.boot.serialno | tr -d '\r')
QEMU=$(adb -s "$EP" shell getprop ro.kernel.qemu | tr -d '\r')
echo "endpoint=$EP serialno=$SER boot_serialno=$BOOT qemu=$QEMU"
if [ -z "$SER" ] || [ "$SER" != "$BOOT" ]; then
    echo "RS_BODY_STOP stable identifier mismatch or empty"
    exit 10
fi
if [ -n "$QEMU" ]; then
    echo "RS_BODY_STOP emulator detected"
    exit 10
fi
echo "RS_BODY_DEVICE_OK serialno=$SER"

echo "=== 1b. host memory pre-flight ==="
MEMAVAIL_KB=$(adb -s "$EP" shell "grep MemAvailable /proc/meminfo" | awk '{print $2}' | tr -d '\r')
echo "mem_available_kb=$MEMAVAIL_KB"
if [ -z "$MEMAVAIL_KB" ] || [ "$MEMAVAIL_KB" -lt 1048576 ]; then
    echo "RS_BODY_STOP memory pressure, MemAvailable=${MEMAVAIL_KB}kB < 1 GB"
    exit 13
fi
echo "RS_BODY_MEM_OK"

echo "=== 2. deploy ==="
adb -s "$EP" shell "mkdir -p $DEVDIR $DEV_EVID"
adb -s "$EP" push "$SKEL" "$DEVDIR/libhexatrain_hmx_acc_residual_skel.so" 2>&1 | tail -1
adb -s "$EP" push "$STUB" "$DEVDIR/libhexatrain_hmx_acc_residual.so" 2>&1 | tail -1
adb -s "$EP" push "$HOSTEXE" "$DEVDIR/hexatrain_hmx_acc_residual_test" 2>&1 | tail -1
adb -s "$EP" shell "chmod 755 $DEVDIR/hexatrain_hmx_acc_residual_test"

echo "=== 3. digest ==="
GOT=$(adb -s "$EP" shell "sha256sum $DEVDIR/libhexatrain_hmx_acc_residual_skel.so" | awk '{print $1}' | tr -d '\r')
echo "device_sha256=$GOT"
echo "expected_sha256=$EXPECT_SHA"
if [ "$GOT" != "$EXPECT_SHA" ]; then
    echo "RS_BODY_STOP digest mismatch"
    exit 11
fi
GOTH=$(adb -s "$EP" shell "sha256sum $DEVDIR/hexatrain_hmx_acc_residual_test" | awk '{print $1}' | tr -d '\r')
GOTS=$(adb -s "$EP" shell "sha256sum $DEVDIR/libhexatrain_hmx_acc_residual.so" | awk '{print $1}' | tr -d '\r')
echo "device_host_sha256=$GOTH expected=$EXPECT_HOST_SHA"
echo "device_stub_sha256=$GOTS expected=$EXPECT_STUB_SHA"
if [ "$GOTH" != "$EXPECT_HOST_SHA" ] || [ "$GOTS" != "$EXPECT_STUB_SHA" ]; then
    echo "RS_BODY_STOP host/stub digest mismatch"
    exit 11
fi
echo "RS_BODY_DIGEST_OK"

echo "=== 4. identity ==="
adb -s "$EP" shell "cd $DEVDIR && LD_LIBRARY_PATH=$DEVDIR ADSP_LIBRARY_PATH=$DEVDIR ./hexatrain_hmx_acc_residual_test 6 30 -strict-build-id" > "$EVID/identity.txt" 2>&1
IDRC=$?
cat "$EVID/identity.txt"
if [ $IDRC -ne 0 ]; then
    echo "RS_BODY_STOP identity rc=$IDRC"
    exit 12
fi
if ! grep -q "^IDENTITY_OK=PASS" "$EVID/identity.txt"; then
    echo "RS_BODY_STOP identity did not report PASS"
    exit 12
fi
if ! grep -q "build_id_status=MATCH" "$EVID/identity.txt"; then
    echo "RS_BODY_STOP build_id_status is not MATCH"
    exit 12
fi
echo "RS_BODY_IDENTITY_OK"

echo "=== 5. RS body (q=6, mode=50), one run, no retry ==="
F="$EVID/body-stdout.txt"
adb -s "$EP" shell "cd $DEVDIR && LD_LIBRARY_PATH=$DEVDIR ADSP_LIBRARY_PATH=$DEVDIR ./hexatrain_hmx_acc_residual_test 6 50" > "$F" 2>&1
RC=$?
echo "RS_BODY_RUN rc=$RC file=$F"
grep '^rs_' "$F" | grep -v '^rs_slots=' | grep -v '^rs_meta=' | sed 's/^/RS_BODY_/' || true
grep "^rs_slots=" "$F" | sed 's/^rs_slots=//' | tr -d '\r' > "$EVID/body-slots.csv" || true
grep "^rs_meta=" "$F" | sed 's/^rs_meta=//' | tr -d '\r' > "$EVID/body-meta.csv" || true

STOP_STATUS=0
if [ $RC -ne 0 ]; then
    echo "RS_BODY_STOP body returned rc=$RC; the budget has no retry"
    STOP_STATUS=1
elif ! grep -q "^rs_contract=PASS" "$F"; then
    echo "RS_BODY_STOP contract gate did not pass; no numeric interpretation"
    STOP_STATUS=2
else
    LABEL=$(sed -n 's/^rs_label=//p' "$F" | head -1 | tr -d '\r')
    case "$LABEL" in
        B3_R2_REALSHAPE_SUPPORTED|B3_R2_REALSHAPE_HOST_CONTRACT_FAILED|B3_R2_REALSHAPE_OPERAND_SUPPLY_BLOCKED|B3_R2_REALSHAPE_SYNC_UNPROVEN|B3_R2_REALSHAPE_LAYOUT_OR_RESOURCE_BLOCKED|B3_R2_REALSHAPE_NUMERICAL_BLOCKED|B3_R2_REALSHAPE_HVX_SUB_FTZ_OBSERVED|B3_R2_REALSHAPE_BOUNDARY_DEVIATION_OUT_OF_SET) ;;
        *)
            echo "RS_BODY_STOP label '$LABEL' is not a registered terminal class"
            STOP_STATUS=3
            ;;
    esac
fi

echo "=== 6. evidence (also reached on a stop-rule exit) ==="
cp "$SKEL" "$EVID/skel.bin"
sha256sum "$EVID/skel.bin" | awk '{print $1"  skel.bin  "}' > "$EVID/skel.sha256"
printf '%s bytes\n' "$(stat -c%s "$EVID/skel.bin")" >> "$EVID/skel.sha256"
adb -s "$EP" shell "ls -la $DEV_EVID" > "$EVID/device_dir.txt" 2>&1 || true
bash /d/npu-gate/gate.sh status > "$EVID/gate_status.txt" 2>&1 || true
{
  echo "end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "stop_status=$STOP_STATUS"
} >> "$EVID/run_utc.txt"
echo "evidence_files:"
ls -la "$EVID"

echo "RS_BODY_SESSION_COMPLETE STOP_STATUS=$STOP_STATUS"
if [ "$STOP_STATUS" -ne 0 ]; then exit 4; fi
exit 0
