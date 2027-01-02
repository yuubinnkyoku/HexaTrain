#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""PC-only test: build and run the host emulation of the loss1d-2 handler case
loop (probe_loss1d2_handler_emul.c) with the production indexing/slice helpers
and production metadata writer, then verify its report through the production
parser (scripts/loss1d2_parse_report.py).

Fails on any compiler non-zero exit and on any emulation/parser failure; the
binary is rebuilt every run (no stale exe).  No device, no DSP build.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import loss1d2_parse_report as P  # noqa: E402

fails = 0


def check(name, cond):
    global fails
    print("%s %s" % ("PASS" if cond else "FAIL", name))
    if not cond:
        fails += 1


def main():
    src = os.path.join(ROOT, "host_tests", "hmx_acc_residual_rpc", "probe_loss1d2_handler_emul.c")
    exe = os.path.join(ROOT, "build", "loss1a", "probe_loss1d2_handler_emul.exe")
    report = os.path.join(ROOT, "build", "loss1a", "loss1d2_handler_emul_report.txt")
    os.makedirs(os.path.dirname(exe), exist_ok=True)
    cc = subprocess.run(
        ["gcc", "-O2", "-I", os.path.join(ROOT, "host_tests", "hmx_acc_residual_rpc"),
         "-I", os.path.join(ROOT, "build", "loss1d2gen"),
         "-I", os.path.join(ROOT, "build", "d8gen"),
         "-o", exe, src, "-lm"],
        capture_output=True, text=True)
    errs = [l for l in (cc.stderr or "").splitlines() if ": error:" in l]
    check("emul_compiles", cc.returncode == 0 and not errs)
    if cc.returncode != 0:
        for l in errs[:8]:
            print("  compile_error:", l[:200])
        print("loss1d2_handler_emul_tests=FAIL fails=%d" % (fails + 1))
        return 1
    run = subprocess.run([exe], capture_output=True, text=True)
    check("emul_runs_ok", run.returncode == 0 and "loss1d2_handler_emul=PASS" in (run.stderr or ""))
    if run.returncode != 0:
        for l in (run.stderr or "").splitlines()[:8]:
            print("  emul_stderr:", l[:200])
    text = open(report, encoding="utf-8", errors="replace").read() if os.path.isfile(report) else ""
    res, err = P.parse_text(text)
    check("report_parses", err is None)
    if err:
        print("  parse_error:", err)
    check("report_within_band", res is not None and res[0] == "PASS" and res[1] == "LOSS1D_NS5_WITHIN_PREREG_BAND")
    check("report_lengths", res is not None and res[3] == 196608 and res[4] == 1024 and res[5] == 12)
    print("loss1d2_handler_emul_tests=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
