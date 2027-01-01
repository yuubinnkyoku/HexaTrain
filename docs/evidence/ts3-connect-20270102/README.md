# ts-3 connectivity-only check, 2027-01-02

Owner-approved, NEW connectivity-only check under the real gate lock. **Not a rev4.1
retry** (rev4.1 Phase D already consumed its budget with STOP_STATUS=76 at the gate).
Read-only diagnostic only: no deploy, no RPC, no body, no training, no UI change, no
adb server manipulation, no retry.

## Invocation

Single real Git Bash invocation (no standalone status/mem, no adb outside the gate):

```
MSYS_NO_PATHCONV=1 bash /d/npu-gate/gate.sh with \
  --project hexatrain-connect-20270102 --timeout 15 -- \
  bash <offline prepared read-only diagnostic script>
```

`MSYS_NO_PATHCONV=1` exported before the gate call. Gate held the lock and ran the
diagnostic as a child.

## Lock times (read from the audit.log file only; `gate status` never called)

```
[2027-01-02 01:24:36] ACQUIRE project=hexatrain-connect-20270102 pid=1341 ownerid=1341.1798820675
[2027-01-02 01:24:42] RELEASE project=hexatrain-connect-20270102 pid=1341
```

Lock held 6 seconds; released by the gate itself.

## Outcome: CONNECTIVITY_OK

| check | result |
| --- | --- |
| lock ownership via local lock file | `lock_dir=present`, `lock_project_matches=1`, `lock_pid_nonempty=1`, `TS3_CONNECT_LOCK_OK` |
| `adb devices` inventory (counts by state) | `adb_devices_rc=0`, `inventory_device=1`, `inventory_offline=0`, `inventory_unauthorized=0`, `inventory_other=1` (header line) |
| exactly one online owner | `online_endpoints=1` |
| serial properties SHA-256 (rev4.1 pin) + emulator | `getprop_rc id=0 boot=0 qemu=0`, `serial_id_nonempty=1`, `serial_boot_nonempty=1`, `qemu_empty=1`, `TS3_CONNECT_OWNER_PIN_OK` |
| active training/process exclusion (fail closed) | `ps_rc=0`, `TS3_CONNECT_ACTIVE_RUN_CLEAR` |
| MemAvailable: command rc and parse status separate | `mem_cmd_rc=0`, `mem_parse_status=OK`, `mem_available_kb=5187224`, `mem_ge_1gb=1` |

Verdict line: `TS3_CONNECT_VERDICT=CONNECTIVITY_OK`.

No raw identifiers (serial, endpoint, package names) are included; only counts,
status categories and SHA-256 pin match booleans.

## Evidence

- [diagnostic.txt](diagnostic.txt) — the sanitized diagnostic output captured from the
  gate run (no raw identifiers).
- Lock ACQUIRE/RELEASE were verified by reading the audit.log file only.

## Scope / state

- No rev4.1 registration, runner, mock or evidence was changed.
- No further device operations are performed. No further action taken.
