#!/bin/bash
# D8 body run (mode 46, registered experiment, critical interval present).
#
# Binding pre-registration: docs/hmx-v81-d8-body-prereg.md.
# One gate acquisition, one session, one identity call, then A(q=6) -> B(q=7)
# -> C(q=8) -> D(q=9), each exactly once. No retry.
#
# This is NOT a diagnostic build: HMX_D8_DIAG is not defined, so the handler
# contains mxclracc, the three MMAs, the fills, Convert and Store. The
# disassembly audit on this exact object reports mxclracc=1 mma=3 convert=1
# store=1 (four condition audits, all PASS).
#
# Runs ONLY after the pre-registration's independent pre-validation (phase B)
# has passed and the owner has explicitly approved the one-session budget
# (phase C). Nothing in this file authorises a run by itself.
#
# Invocation (after approval), from the repository root:
#
#   bash /d/npu-gate/gate.sh with --project hexatrain-d8-body --min-mem 1 -- \
#     bash scripts/run_d8_body.sh > docs/evidence/d8-body-0x0D1A6007/session.txt 2>&1
#
# No --timeout (wait policy). Everything that touches adb is inside the gate.
set -u
export MSYS_NO_PATHCONV=1

WT="D:/ghq/github.com/yuubinnkyoku/HexaTrain-mode46-20261118"
SKEL="$WT/build/d8skel/d8-body.so"
HOSTEXE="$WT/build/d8host-body/hexatrain_hmx_acc_residual_test"
STUB="$WT/build/d8host/libhexatrain_hmx_acc_residual.so"
EXPECT_SHA="1820472bc62833e45515b6ffe0ed75fca1197c560f62b0a386657dcadb696fd2"
EXPECT_HOST_SHA="95fc9a967a95481f16e4ddc283c96bd448d863004c32f7203e58172ea6705869"
EXPECT_STUB_SHA="045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1"
STAMP="0x0D1A6007"
EVID="$WT/docs/evidence/d8-body-$STAMP"
DEVDIR="/data/local/tmp/d8"
DEV_EVID="$DEVDIR/evidence/d8-body-$STAMP"
PROJECT="hexatrain-d8-body"
ADB="adb"

mkdir -p "$EVID"
{
  echo "start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "stamp=$STAMP"
} > "$EVID/run_utc.txt"

echo "=== 0b. lock ownership assertion ==="
# gate.sh can steal a lock whose heartbeat file has not been written yet:
# hb_age() returns 999999 when the stat fails, and acquire() writes the
# heartbeat only after the mkdir. Repaired 2026-12-08 (incident README §7),
# but the ownership assert stays as the cheap check that the lock is ours.
# See docs/evidence/npu-gate-incident-20261202/README.md.
OWNER=$(bash /d/npu-gate/gate.sh status 2>/dev/null \
        | sed -n 's/^lock: *HELD project=\([^ ]*\).*/\1/p' | head -1)
echo "lock_owner=$OWNER expected=$PROJECT"
if [ "$OWNER" != "$PROJECT" ]; then
    echo "D8_BODY_STOP lock ownership stolen or unreadable"
    exit 15
fi
echo "D8_BODY_LOCK_OK"

echo "=== 0. adb server (inside the gate) ==="
adb start-server >/dev/null 2>&1 || true
ADB_OK=0
for i in 1 2 3 4 5; do
    if adb devices >/dev/null 2>&1; then ADB_OK=1; echo "adb_server=OK attempt=$i"; break; fi
    sleep 3
done
if [ "$ADB_OK" -ne 1 ]; then
    echo "D8_BODY_STOP adb server unavailable"
    exit 14
fi

echo "=== 1. Tier 2 identity ==="
DEVCOUNT=$(adb devices | sed -n '2,$p' | grep -c "device$")
echo "online_endpoints=$DEVCOUNT"
if [ "$DEVCOUNT" -ne 1 ]; then
    echo "D8_BODY_STOP expected exactly one online endpoint, got $DEVCOUNT"
    exit 10
fi
EP=$(adb devices | sed -n '2,$p' | grep "device$" | awk '{print $1}')
SER=$(adb -s "$EP" shell getprop ro.serialno | tr -d '\r')
BOOT=$(adb -s "$EP" shell getprop ro.boot.serialno | tr -d '\r')
QEMU=$(adb -s "$EP" shell getprop ro.kernel.qemu | tr -d '\r')
echo "endpoint=$EP serialno=$SER boot_serialno=$BOOT qemu=$QEMU"
if [ -z "$SER" ] || [ "$SER" != "$BOOT" ]; then
    echo "D8_BODY_STOP stable identifier mismatch or empty"
    exit 10
fi
if [ -n "$QEMU" ]; then
    echo "D8_BODY_STOP emulator detected"
    exit 10
fi
echo "D8_BODY_DEVICE_OK serialno=$SER"

echo "=== 1b. host memory pre-flight ==="
MEMAVAIL_KB=$(adb -s "$EP" shell "grep MemAvailable /proc/meminfo" | awk '{print $2}' | tr -d '\r')
echo "mem_available_kb=$MEMAVAIL_KB"
if [ -z "$MEMAVAIL_KB" ] || [ "$MEMAVAIL_KB" -lt 1048576 ]; then
    echo "D8_BODY_STOP memory pressure, MemAvailable=${MEMAVAIL_KB}kB < 1 GB"
    exit 13
fi
echo "D8_BODY_MEM_OK"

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
    echo "D8_BODY_STOP digest mismatch"
    exit 11
fi
GOTH=$(adb -s "$EP" shell "sha256sum $DEVDIR/hexatrain_hmx_acc_residual_test" | awk '{print $1}' | tr -d '\r')
GOTS=$(adb -s "$EP" shell "sha256sum $DEVDIR/libhexatrain_hmx_acc_residual.so" | awk '{print $1}' | tr -d '\r')
echo "device_host_sha256=$GOTH expected=$EXPECT_HOST_SHA"
echo "device_stub_sha256=$GOTS expected=$EXPECT_STUB_SHA"
if [ "$GOTH" != "$EXPECT_HOST_SHA" ] || [ "$GOTS" != "$EXPECT_STUB_SHA" ]; then
    echo "D8_BODY_STOP host/stub digest mismatch"
    exit 11
fi
echo "D8_BODY_DIGEST_OK"

echo "=== 4. identity ==="
adb -s "$EP" shell "cd $DEVDIR && LD_LIBRARY_PATH=$DEVDIR ADSP_LIBRARY_PATH=$DEVDIR ./hexatrain_hmx_acc_residual_test 6 30 -strict-build-id" > "$EVID/identity.txt" 2>&1
IDRC=$?
cat "$EVID/identity.txt"
if [ $IDRC -ne 0 ]; then
    echo "D8_BODY_STOP identity rc=$IDRC"
    exit 12
fi
if ! grep -q "^IDENTITY_OK=PASS" "$EVID/identity.txt"; then
    echo "D8_BODY_STOP identity did not report PASS"
    exit 12
fi
if ! grep -q "build_id_status=MATCH" "$EVID/identity.txt"; then
    echo "D8_BODY_STOP build_id_status is not MATCH"
    exit 12
fi
echo "D8_BODY_IDENTITY_OK"

echo "=== 5. the condition sequence A -> B -> C -> D (each once, no retry) ==="
run_condition() {
    COND=$1
    Q=$2
    F="$EVID/$COND-stdout.txt"
    adb -s "$EP" shell "cd $DEVDIR && LD_LIBRARY_PATH=$DEVDIR ADSP_LIBRARY_PATH=$DEVDIR ./hexatrain_hmx_acc_residual_test $Q 46" > "$F" 2>&1
    RC=$?
    echo "D8_BODY_RUN condition=$COND q=$Q rc=$RC file=$F"
    grep -E "^(d8_rpc_status|d8_capture|d8_host_class|d8_contract|d8_selector|d8_counts|d8_fill|d8_address|d8_fnv|d8_guard|d8_failure|d8_schema|d8_readback|d8_cleanup|d8_build_id|d8_results_ok|d8_observed_sha256|d8_matched|d8_label)=" "$F" | sed "s/^/D8_${COND}_/" || true
    grep "^d8_slots=" "$F" | sed 's/^d8_slots=//' > "$EVID/$COND-slots.csv" || true
    grep "^d8_meta=" "$F" | sed 's/^d8_meta=//' > "$EVID/$COND-meta.csv" || true
    if [ $RC -ne 0 ]; then
        echo "D8_BODY_STOP condition $COND returned rc=$RC; the budget has no retry"
        return 1
    fi
    if ! grep -q "^d8_contract=PASS" "$F"; then
        echo "D8_BODY_STOP condition $COND contract gate did not pass; no numeric reading"
        return 1
    fi
    LABEL=$(sed -n 's/^d8_label=//p' "$F" | head -1)
    case "$COND:$LABEL" in
        A:D8_CONTROL_SAFE) ;;
        B:D8_NO_VIOLATION_OBSERVED|B:D8_VIOLATION_WLO_SUSPECT|B:D8_VIOLATION_AHI_SUSPECT|B:D8_VIOLATION_BOTH_SUSPECT) ;;
        C:D8_NO_VIOLATION_OBSERVED|C:D8_VIOLATION_WLO_SUSPECT) ;;
        D:D8_NO_VIOLATION_OBSERVED|D:D8_VIOLATION_AHI_SUSPECT) ;;
        *)
            echo "D8_BODY_STOP condition $COND label '$LABEL' is not an allowed terminal class"
            return 2
            ;;
    esac
    return 0
}

run_condition A 6 1 || exit 4
run_condition B 7 2 || exit 4
run_condition C 8 3 || exit 4
run_condition D 9 4 || exit 4

echo "=== 6. evidence ==="
cp "$SKEL" "$EVID/skel.bin"
sha256sum "$EVID/skel.bin" | awk '{print $1"  skel.bin  "}' > "$EVID/skel.sha256"
printf '%s bytes\n' "$(stat -c%s "$EVID/skel.bin")" >> "$EVID/skel.sha256"
adb -s "$EP" shell "ls -la $DEV_EVID" > "$EVID/device_dir.txt" 2>&1 || true
bash /d/npu-gate/gate.sh status > "$EVID/gate_status.txt" 2>&1 || true
{
  echo "end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} >> "$EVID/run_utc.txt"
echo "evidence_files:"
ls -la "$EVID"

echo "D8_BODY_SESSION_COMPLETE"
exit 0
