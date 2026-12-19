#!/bin/bash
# D8 body run, second attempt (mode 46, registered experiment, critical
# interval present) — stamp 0x0D1A6008.
#
# Binding pre-registration: docs/hmx-v81-d8-body-prereg-r2.md.
# One gate acquisition, one session, one identity call, then A(q=6) -> B(q=7)
# -> C(q=8) -> D(q=9), each exactly once. No retry.
#
# What changed from c117515 (re-analysis R-1 / R-2):
#   - the handler returns the 1,024 slots in DECODED cell order s*32+o
#     (results[s*32+o] = out[store(s,o)], store = (s>>1)*64 + o*2 + (s&1));
#     c117515 returned out[i] raw, while the host hashed the returned order
#     and the references were sha256 of the decoded order -> no PASS possible;
#   - the four reference digests are the exact-double accumulation model
#     (safe 06e042bc…, the other three unchanged);
#   - a host digest self-test is a CPU gate now (run_hmx_d8_sim.ps1).
#
# This is NOT a diagnostic build: HMX_D8_DIAG is not defined, so the handler
# contains mxclracc, the three MMAs, the fills, Convert and Store. The
# disassembly audit on this exact object reports mxclracc=1 mma=3 convert=1
# store=1 (four condition audits, all PASS).
#
# The standing owner approval of 2026-12-19 covers one such session when the
# §8 pre-validation is PASS and the budget is within the ceiling (1 gate
# acquisition, 1 session, 1 identity call, <=4 condition runs, 0 retries, the
# same device). Nothing in this file authorises a run by itself.
#
# Invocation (after §8 PASS), from the repository root:
#
#   bash /d/npu-gate/gate.sh with --project hexatrain-d8-body --min-mem 1 -- \
#     bash scripts/run_d8_body_r2.sh > docs/evidence/d8-body-0x0D1A6008/session.txt 2>&1
#
# No --timeout (wait policy). Everything that touches adb is inside the gate.
# This version always writes the section-6 evidence, also when the stop rule
# ends the session early (the c117515 script exited before it).
set -u
export MSYS_NO_PATHCONV=1

WT="D:/ghq/github.com/yuubinnkyoku/HexaTrain-mode46-20261118"
SKEL="$WT/build/d8skel/d8-body-r2.so"
HOSTEXE="$WT/build/d8host-body-r2/hexatrain_hmx_acc_residual_test"
STUB="$WT/build/d8host/libhexatrain_hmx_acc_residual.so"
EXPECT_SHA="3aa73dc0c7357fda82e0794e07ce7f0a7f2135d1cfd428507326526826cb3b08"
EXPECT_HOST_SHA="c63702799b7891e37e3a6af70ecf74f9102600d434c4aedfedc4d554e3650987"
EXPECT_STUB_SHA="045394106fa6fbcbfd6be5d8da7f9c974557c0e33e1f0f3cd8967ca6c25706b1"
STAMP="0x0D1A6008"
EVID="$WT/docs/evidence/d8-body-$STAMP"
DEVDIR="/data/local/tmp/d8"
DEV_EVID="$DEVDIR/evidence/d8-body-$STAMP"
PROJECT="hexatrain-d8-body"
ADB="adb"
# 2026-12-19 pre-run amendment §3a (owner: "-s で指定すればいいのでは").
# If more than one online endpoint is attached, NPU_ADB_SERIAL selects the one
# NX741J endpoint unambiguously (the gate reads the same variable for its own
# adb calls). Unset = the old exactly-one-endpoint rule, fail closed.
TARGET_SERIAL="${NPU_ADB_SERIAL:-}"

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
if [ -n "$TARGET_SERIAL" ]; then
    # §3a amendment: explicit serial selection (multi-endpoint environment).
    # The selected endpoint must be one of the online "device" endpoints.
    EP="$TARGET_SERIAL"
    if ! adb devices | sed -n '2,$p' | awk '{print $1}' | grep -Fxq "$EP"; then
        echo "D8_BODY_STOP selected endpoint $EP is not an online device"
        exit 10
    fi
    echo "selected_endpoint=$EP via NPU_ADB_SERIAL (online endpoints total=$DEVCOUNT)"
else
    if [ "$DEVCOUNT" -ne 1 ]; then
        echo "D8_BODY_STOP expected exactly one online endpoint, got $DEVCOUNT"
        exit 10
    fi
    EP=$(adb devices | sed -n '2,$p' | grep "device$" | awk '{print $1}')
fi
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

STOP_STATUS=0
run_condition A 6 1 || STOP_STATUS=$?
if [ "$STOP_STATUS" -eq 0 ]; then run_condition B 7 2 || STOP_STATUS=$?; fi
if [ "$STOP_STATUS" -eq 0 ]; then run_condition C 8 3 || STOP_STATUS=$?; fi
if [ "$STOP_STATUS" -eq 0 ]; then run_condition D 9 4 || STOP_STATUS=$?; fi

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

echo "D8_BODY_SESSION_COMPLETE STOP_STATUS=$STOP_STATUS"
if [ "$STOP_STATUS" -ne 0 ]; then exit 4; fi
exit 0
