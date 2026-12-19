#!/bin/bash
# N1 HMX single-MMA accumulator probe (Mode 48, revision 1) — stamp 0x0C2A6003.
#
# Binding pre-registration: docs/hmx-v81-n1-acc-probe-device-prereg.md (rev1).
# One gate acquisition, one session, one identity call, ONE body run, retry 0.
# All adb calls use -s "$EP". The gate is started with NPU_ADB_SERIAL (the
# §3a endpoint-selection convention); no adb call is made outside the gate.
#
# Invocation (after Phase B PASS and with standing approval in force):
#
#   bash /d/npu-gate/gate.sh with --project hexatrain-n1-acc-probe --min-mem 1 -- \
#     bash scripts/run_n1_body.sh > docs/evidence/n1-body-0x0C2A6003/session.txt 2>&1
#
# No --timeout: the wait policy is to block until acquired.
# This script always writes section-6 evidence, also when a stop rule ends the
# session early (D8 r2 lesson).
set -u
export MSYS_NO_PATHCONV=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WT="$(cd "$SCRIPT_DIR/.." && pwd -W 2>/dev/null || pwd)"
STAMP="0x0C2A6003"
SKEL="$WT/build/d8skel/n1-body.so"
HOSTEXE="$WT/build/n1host/hexatrain_hmx_acc_residual_test"
STUB="$WT/build/n1host/libhexatrain_hmx_acc_residual.so"
EXPECT_SHA="3ad460d7ec82b29ba20a61a26450c6efafc85ffcfbe2d476562ebc12e553e1c8"
EXPECT_HOST_SHA="24be3bdba5f1ef4774669cce1eb476d12ac10ca81edcb675fc23c1da55b035e6"
EXPECT_STUB_SHA="045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1"
EVID="$WT/docs/evidence/n1-body-$STAMP"
DEVDIR="/data/local/tmp/n1"
DEV_EVID="$DEVDIR/evidence/n1-body-$STAMP"
PROJECT="hexatrain-n1-acc-probe"
TARGET_SERIAL="${NPU_ADB_SERIAL:-}"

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
    echo "N1_BODY_STOP lock ownership stolen or unreadable"
    exit 15
fi
echo "N1_BODY_LOCK_OK"

echo "=== 0. adb server (inside the gate) ==="
adb start-server >/dev/null 2>&1 || true
ADB_OK=0
for i in 1 2 3 4 5; do
    if adb devices >/dev/null 2>&1; then ADB_OK=1; echo "adb_server=OK attempt=$i"; break; fi
    sleep 3
done
if [ "$ADB_OK" -ne 1 ]; then
    echo "N1_BODY_STOP adb server unavailable"
    exit 14
fi

echo "=== 1. Tier 2 identity ==="
DEVCOUNT=$(adb devices | sed -n '2,$p' | grep -c "device$")
echo "online_endpoints=$DEVCOUNT"
if [ -n "$TARGET_SERIAL" ]; then
    EP="$TARGET_SERIAL"
    if ! adb devices | sed -n '2,$p' | awk '{print $1}' | grep -Fxq "$EP"; then
        echo "N1_BODY_STOP selected endpoint $EP is not an online device"
        exit 10
    fi
    echo "selected_endpoint=$EP via NPU_ADB_SERIAL (online endpoints total=$DEVCOUNT)"
else
    if [ "$DEVCOUNT" -ne 1 ]; then
        echo "N1_BODY_STOP expected exactly one online endpoint, got $DEVCOUNT"
        exit 10
    fi
    EP=$(adb devices | sed -n '2,$p' | grep "device$" | awk '{print $1}')
fi
SER=$(adb -s "$EP" shell getprop ro.serialno | tr -d '\r')
BOOT=$(adb -s "$EP" shell getprop ro.boot.serialno | tr -d '\r')
QEMU=$(adb -s "$EP" shell getprop ro.kernel.qemu | tr -d '\r')
echo "endpoint=$EP serialno=$SER boot_serialno=$BOOT qemu=$QEMU"
if [ -z "$SER" ] || [ "$SER" != "$BOOT" ]; then
    echo "N1_BODY_STOP stable identifier mismatch or empty"
    exit 10
fi
if [ -n "$QEMU" ]; then
    echo "N1_BODY_STOP emulator detected"
    exit 10
fi
echo "N1_BODY_DEVICE_OK serialno=$SER"

echo "=== 1b. host memory pre-flight ==="
MEMAVAIL_KB=$(adb -s "$EP" shell "grep MemAvailable /proc/meminfo" | awk '{print $2}' | tr -d '\r')
echo "mem_available_kb=$MEMAVAIL_KB"
if [ -z "$MEMAVAIL_KB" ] || [ "$MEMAVAIL_KB" -lt 1048576 ]; then
    echo "N1_BODY_STOP memory pressure, MemAvailable=${MEMAVAIL_KB}kB < 1 GB"
    exit 13
fi
echo "N1_BODY_MEM_OK"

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
    echo "N1_BODY_STOP digest mismatch"
    exit 11
fi
GOTH=$(adb -s "$EP" shell "sha256sum $DEVDIR/hexatrain_hmx_acc_residual_test" | awk '{print $1}' | tr -d '\r')
GOTS=$(adb -s "$EP" shell "sha256sum $DEVDIR/libhexatrain_hmx_acc_residual.so" | awk '{print $1}' | tr -d '\r')
echo "device_host_sha256=$GOTH expected=$EXPECT_HOST_SHA"
echo "device_stub_sha256=$GOTS expected=$EXPECT_STUB_SHA"
if [ "$GOTH" != "$EXPECT_HOST_SHA" ] || [ "$GOTS" != "$EXPECT_STUB_SHA" ]; then
    echo "N1_BODY_STOP host/stub digest mismatch"
    exit 11
fi
echo "N1_BODY_DIGEST_OK"

echo "=== 4. identity ==="
adb -s "$EP" shell "cd $DEVDIR && LD_LIBRARY_PATH=$DEVDIR ADSP_LIBRARY_PATH=$DEVDIR ./hexatrain_hmx_acc_residual_test 6 30 -strict-build-id" > "$EVID/identity.txt" 2>&1
IDRC=$?
cat "$EVID/identity.txt"
if [ $IDRC -ne 0 ]; then
    echo "N1_BODY_STOP identity rc=$IDRC"
    exit 12
fi
if ! grep -q "^IDENTITY_OK=PASS" "$EVID/identity.txt"; then
    echo "N1_BODY_STOP identity did not report PASS"
    exit 12
fi
if ! grep -q "build_id_status=MATCH" "$EVID/identity.txt"; then
    echo "N1_BODY_STOP build_id_status is not MATCH"
    exit 12
fi
echo "N1_BODY_IDENTITY_OK"

echo "=== 5. N1 body (q=6, mode=48), one run, no retry ==="
F="$EVID/body-stdout.txt"
adb -s "$EP" shell "cd $DEVDIR && LD_LIBRARY_PATH=$DEVDIR ADSP_LIBRARY_PATH=$DEVDIR ./hexatrain_hmx_acc_residual_test 6 48" > "$F" 2>&1
RC=$?
echo "N1_BODY_RUN rc=$RC file=$F"
grep -E "^(n1_rpc_status|n1_capture|n1_contract|n1_selector|n1_schema|n1_counts|n1_rs|n1_bias_sets|n1_store_addresses|n1_guards|n1_guard_echo|n1_guard_echo_match|n1_failure|n1_address_gate|n1_cleanup|n1_build_id|n1_results_ok|n1_fnv_act|n1_fnv_wgt|n1_wtail|n1_label)=" "$F" | sed 's/^/N1_BODY_/' || true
grep "^n1_slots=" "$F" | sed 's/^n1_slots=//' | tr -d '\r' > "$EVID/body-slots.csv" || true
grep "^n1_meta=" "$F" | sed 's/^n1_meta=//' | tr -d '\r' > "$EVID/body-meta.csv" || true

STOP_STATUS=0
if [ $RC -ne 0 ]; then
    echo "N1_BODY_STOP body returned rc=$RC; the budget has no retry"
    STOP_STATUS=1
elif ! grep -q "^n1_contract=PASS" "$F"; then
    echo "N1_BODY_STOP contract gate did not pass; no numeric interpretation"
    STOP_STATUS=2
else
    LABEL=$(sed -n 's/^n1_label=//p' "$F" | head -1 | tr -d '\r')
    case "$LABEL" in
        N1_ACC_EXACT_CONFIRMED|N1_ACC_MODEL_IDENTIFIED|N1_ACC_BOUNDARY_DEVIATION_UNMODELED|N1_ACC_UNMODELED) ;;
        *)
            echo "N1_BODY_STOP label '$LABEL' is not a registered terminal class"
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

echo "N1_BODY_SESSION_COMPLETE STOP_STATUS=$STOP_STATUS"
if [ "$STOP_STATUS" -ne 0 ]; then exit 4; fi
exit 0
