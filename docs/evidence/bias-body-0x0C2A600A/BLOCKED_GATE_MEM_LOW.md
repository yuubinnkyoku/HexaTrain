# Bias-1 run attempt — BLOCKED at gate (GATE_MEM_LOW, exit76)

Date: 2026-12-22, after Phase B PASS record `18ed901`. **The single
registered run did not start. No retry was made.**

`bash scripts/run_bias_body.sh` passed its local preflight (`6 50` exact
once, old modes absent) and then waited in the §0 gate with no timeout.
The gate acquired `hexatrain-bias-1` at 16:08:25 JST (pid1656) and
returned:

```text
[gate] GATE_MEM_LOW: 端末到達不能のまま60秒経過のため断念 (min-mem=1GB)
```

The wrapper exited **76**. Gate audit excerpt:

```text
[2026-12-22 16:08:25] ACQUIRE project=hexatrain-bias-1 pid=1656 ownerid=1656.1797921773
[2026-12-22 16:09:19] MEM_UNREACHABLE project=hexatrain-bias-1 need_kb=1048576
[2026-12-22 16:09:20] RELEASE project=hexatrain-bias-1 pid=1656
```

The post-status snapshot shows the gate is now held by another project
and `mem: 端末到達不能（adbを確認）`. The acquired gate was released in
accordance with the gate's own rule; the command was not dispatched.

## Consequences

- **No identity call, no Mode50 body execution, no capture.** The only
  new runtime artifact is `session.txt` (preflight lines + the gate
  message); no `identity.txt`, `body-stdout.txt`, `body-slots.csv` or
  terminal measurement label exists.
- **Pre-run label remains `B3_R2_BIAS_UNPROVEN`.** None of
  `B3_R2_BIAS_WITHIN_PREREG_BAND` / `OUT_OF_BAND` / `CELL_OUT_OF_SET` /
  `CONTRACT_FAILED` was reached.
- **Budget at first stop:** the one gate acquisition was consumed
  (exit76); identity calls0, bodies0, retry0. The gate policy made this
  a BLOCKED stop with no immediate retry.
- `session.txt` sha256 and the after-status/audit files are the record of
  the block. Do not re-interpret this as a measurement.

## Vibe ruling — same-registration re-run allowed

Vibe reviewed this BLOCKED record and ruled the failure a dispatch-time
environment interruption (no measurement session/identity/body was
consumed). The established environment-INVALID rule means the
measurement budget is untouched; **same registration, no prereg change
or new registration, is allowed to re-run**. The blocked log was
archived unchanged as `session-attempt1-exit76.txt`
(sha256 `a746154ada233e92bb0d18a984aa32486706bb75e4ada82764fbab0762f0a4e6`).
The next attempt uses `NPU_ADB_SERIAL` pinned to the intended endpoint.
