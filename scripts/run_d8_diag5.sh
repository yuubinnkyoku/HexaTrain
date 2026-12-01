#!/bin/bash
# Diagnostic 5 (confirmation run for the pack-alignment cause).
#
# One run, no retry. Everything happens inside a single NPU gate acquisition so
# no adb command runs outside the lock.
#
# Order:
#   1. Tier 2 identity: one physical device, stable identifier, not an emulator
#   2. deploy the stamped skel, the stub and the host executable
#   3. digest check on the device, against the audited object of record
#   4. identity run (consumes no budget)
#   5. the single diagnostic run
#   6. pull the evidence into the repository
#
# This is NOT a D8 observation. The diagnostic build has no mxclracc in it at
# all: HMX_D8_DIAG removes the critical interval from the translation unit and
# the disassembly audit verifies the absence in the object.
#
# The prediction this run tests is docs/hmx-v81-d8-diag5-confirm-prereg.md §4.
set -u
export MSYS_NO_PATHCONV=1

WT="D:/ghq/github.com/yuubinnkyoku/HexaTrain-mode46-20261118"
SKEL="$WT/build/d8skel/diag5-confirm.so"
HOSTEXE="$WT/build/d8host4/hexatrain_hmx_acc_residual_test"
STUB="$WT/build/d8host/libhexatrain_hmx_acc_residual.so"
EXPECT_SHA="bfbd925f52445a3cfbed95787f4d6bff849765f46e28a36a32c3285d9023a713"
STAMP="0x0D1A6006"
EVID="$WT/docs/evidence/diag5-$STAMP"
DEVDIR="/data/local/tmp/d8"
DEV_EVID="$DEVDIR/evidence/diag5-$STAMP"

echo "=== 0b. lock ownership assertion ==="
# gate.sh can steal a lock whose heartbeat file has not been written yet: hb_age()
# returns 999999 when the stat fails, and acquire() writes the heartbeat only
# after the mkdir. If that happened to this acquisition, the lock directory is
# already someone else's and the run would proceed with no exclusion at all.
# Assert ownership before anything is deployed. See
# docs/evidence/npu-gate-incident-20261202/README.md.
OWNER=$(bash /d/npu-gate/gate.sh status 2>/dev/null \
        | sed -n 's/^lock: *HELD project=\([^ ]*\).*/\1/p' | head -1)
echo "lock_owner=$OWNER expected=hexatrain-d8-diag5"
if [ "$OWNER" != "hexatrain-d8-diag5" ]; then
    echo "D8_DIAG5_STOP lock ownership stolen or unreadable"
    exit 15
fi
echo "D8_DIAG5_LOCK_OK"

echo "=== 0. adb server (inside the gate) ==="
# The first attempt died here: adb's server was not running and could not be
# started ("could not read ok from ADB Server"), so the identity read returned an
# empty ro.boot.serialno and the run aborted before deploying anything. Nothing
# about that is device state, but an adb command is still an adb command, so the
# bootstrap belongs inside the gate like everything else.
adb start-server >/dev/null 2>&1 || true
ADB_OK=0
for i in 1 2 3 4 5; do
    if adb devices >/dev/null 2>&1; then ADB_OK=1; echo "adb_server=OK attempt=$i"; break; fi
    sleep 3
done
if [ "$ADB_OK" -ne 1 ]; then
    echo "D8_DIAG5_STOP adb server unavailable"
    exit 14
fi

echo "=== 1. Tier 2 identity ==="
DEVCOUNT=$(adb devices | sed -n '2,$p' | grep -c "device$")
echo "online_endpoints=$DEVCOUNT"
if [ "$DEVCOUNT" -ne 1 ]; then
    echo "D8_DIAG5_STOP expected exactly one online endpoint, got $DEVCOUNT"
    exit 10
fi
EP=$(adb devices | sed -n '2,$p' | grep "device$" | awk '{print $1}')
SER=$(adb -s "$EP" shell getprop ro.serialno | tr -d '\r')
BOOT=$(adb -s "$EP" shell getprop ro.boot.serialno | tr -d '\r')
QEMU=$(adb -s "$EP" shell getprop ro.kernel.qemu | tr -d '\r')
echo "endpoint=$EP serialno=$SER boot_serialno=$BOOT qemu=$QEMU"
if [ -z "$SER" ] || [ "$SER" != "$BOOT" ]; then
    echo "D8_DIAG5_STOP stable identifier mismatch or empty"
    exit 10
fi
if [ -n "$QEMU" ]; then
    echo "D8_DIAG5_STOP emulator detected"
    exit 10
fi
echo "D8_DIAG5_DEVICE_OK serialno=$SER"

echo "=== 1b. host memory pre-flight ==="
# The gate's --min-mem floor was already satisfied when the lock was acquired,
# but another project may still be draining. A run started into 200 MB has a
# live chance of HAP_compute_res_acquire failing (diag3 saw exactly that), and a
# failed acquisition would burn the one session. Refuse before anything is
# deployed: this is a refusal to start, not a run, so it does not violate "one
# run, zero retries".
MEMAVAIL_KB=$(adb -s "$EP" shell "grep MemAvailable /proc/meminfo" | awk '{print $2}' | tr -d '\r')
echo "mem_available_kb=$MEMAVAIL_KB"
if [ -z "$MEMAVAIL_KB" ] || [ "$MEMAVAIL_KB" -lt 1048576 ]; then
    echo "D8_DIAG5_STOP memory pressure, MemAvailable=${MEMAVAIL_KB}kB < 1 GB"
    exit 13
fi
echo "D8_DIAG5_MEM_OK"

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
    echo "D8_DIAG5_STOP digest mismatch"
    exit 11
fi
echo "D8_DIAG5_DIGEST_OK"

echo "=== 4. identity ==="
adb -s "$EP" shell "cd $DEVDIR && LD_LIBRARY_PATH=$DEVDIR ADSP_LIBRARY_PATH=$DEVDIR ./hexatrain_hmx_acc_residual_test 6 30 -strict-build-id" > /tmp/diag5_id.txt 2>&1
IDRC=$?
cat /tmp/diag5_id.txt
if [ $IDRC -ne 0 ]; then
    echo "D8_DIAG5_STOP identity rc=$IDRC"
    exit 12
fi
if ! grep -q "^IDENTITY_OK=PASS" /tmp/diag5_id.txt; then
    echo "D8_DIAG5_STOP identity did not report PASS"
    exit 12
fi
if ! grep -q "build_id_status=MATCH" /tmp/diag5_id.txt; then
    echo "D8_DIAG5_STOP build_id_status is not MATCH"
    exit 12
fi
echo "D8_DIAG5_IDENTITY_OK"

echo "=== 5. the single diagnostic run ==="
mkdir -p "$EVID"
adb -s "$EP" shell "cd $DEVDIR && LD_LIBRARY_PATH=$DEVDIR ADSP_LIBRARY_PATH=$DEVDIR ./hexatrain_hmx_acc_residual_test 6 46" > "$EVID/stdout.txt" 2>&1
RUNRC=$?
echo "diag5_rc=$RUNRC"
grep -E "^(d8_rpc_status|d8_capture|d8_host_class|d8_contract|d8_counts|d8_fnv|d8_guard|d8_failure|d8_build_id|d8_observed_sha256|d8_label)=" "$EVID/stdout.txt" || true
echo "--- raw metadata ---"
grep "^d8_meta=" "$EVID/stdout.txt" || true

echo "=== 6. evidence ==="
grep "^d8_slots=" "$EVID/stdout.txt" | sed 's/^d8_slots=//' > "$EVID/slots.csv" || true
grep "^d8_meta=" "$EVID/stdout.txt" | sed 's/^d8_meta=//' > "$EVID/meta.csv" || true
cp "$SKEL" "$EVID/skel.bin"
sha256sum "$EVID/skel.bin" | awk '{print $1"  skel.bin  "}' > "$EVID/skel.sha256"
printf '%s bytes\n' "$(stat -c%s "$EVID/skel.bin")" >> "$EVID/skel.sha256"
date -u +%Y-%m-%dT%H:%M:%SZ > "$EVID/run_utc.txt"
adb -s "$EP" shell "ls -la $DEV_EVID" > "$EVID/device_dir.txt" 2>&1 || true
echo "evidence_files:"
ls -la "$EVID"

echo "D8_DIAG5_DONE rc=$RUNRC"
exit 0
