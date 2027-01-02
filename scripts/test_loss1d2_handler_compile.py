#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""PC-only compile/syntax test for the ACTUAL production loss1d-2 handler.

1. Runs `gcc -fsyntax-only` on probe_loss1d2_handler_compile.c, which includes
   the real host_tests/hmx_acc_residual_rpc/hmx_mode56_loss1d2.h with the
   narrowly scoped shim hmx_loss1d2_pc_shim.h (HVX_Vector/Q6 + qurt stubs and
   the probe_dsp.c file-scope helper shims only; no runner mocks, no DSP
   emulation).  Fails on any compiler non-zero exit (never reuses a stale exe;
   -fsyntax-only produces no exe).
2. Verifies the committed source via `git show HEAD:...` contains the shared
   metadata writer wiring: include hmx_loss1d2_meta.h, obs/rest declarations,
   observed_iters declaration and increment, hmx_loss1d2_write_case_meta call,
   hmx_loss1d2_finalize_meta call, restore_bad loop over all 12 cases, and no
   stale `META_COMPLETED_ITERS = completed` write.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
HANDLER_REL = "host_tests/hmx_acc_residual_rpc/hmx_mode56_loss1d2.h"
HARNESS = os.path.join(ROOT, "host_tests", "hmx_acc_residual_rpc", "probe_loss1d2_handler_compile.c")
fails = 0


def check(name, cond):
    global fails
    print("%s %s" % ("PASS" if cond else "FAIL", name))
    if not cond:
        fails += 1


def main():
    inc = [
        "-I", os.path.join(ROOT, "host_tests", "hmx_acc_residual_rpc"),
        "-I", os.path.join(ROOT, "build", "loss1d2gen"),
        "-I", os.path.join(ROOT, "build", "d8gen"),
    ]
    proc = subprocess.run(["gcc", "-fsyntax-only", "-Wall", "-Wextra"] + inc + [HARNESS],
                          capture_output=True, text=True)
    err = proc.stderr or ""
    errs = [l for l in err.splitlines() if ": error:" in l]
    check("handler_compiles_zero", proc.returncode == 0 and not errs)
    if proc.returncode != 0:
        for l in errs[:10]:
            print("  compile_error:", l[:200])
    # Verify the committed source (git show HEAD) has the shared writer wiring.
    show = subprocess.run(["git", "-C", ROOT, "show", "HEAD:" + HANDLER_REL],
                          capture_output=True, text=True)
    src = show.stdout if show.returncode == 0 else ""
    check("git_show_ok", show.returncode == 0 and len(src) > 1000)
    loop_src = open(os.path.join(ROOT, "host_tests", "hmx_acc_residual_rpc", "hmx_loss1d2_loop.h"), encoding="utf-8").read()
    check("include_meta_h", '#include "hmx_loss1d2_meta.h"' in src)
    check("decl_obs_rest", "hmx_loss1d2_case_obs obs[HMX_LOSS1D2_CASES];" in src and
          "hmx_loss1d2_restore_obs rest[HMX_LOSS1D2_CASES];" in src)
    check("observed_iters_decl", "int it, observed_iters = 0;" in loop_src)
    check("observed_iters_increment", "++observed_iters;" in loop_src)
    check("uses_shared_loop", "hmx_loss1d2_setup_terms(&st, m, n, g, g2, bm, ns);" in src and
          "hmx_loss1d2_run_ns(base, l1d2_chain_shared, &st, m, n," in src and
          "hmx_loss1d2_store_case(&st, k, m, n);" in src and
          "hmx_loss1d2_record_case(&st, k, c, &before, start, observed_iters)" in src)
    check("includes_loop_header", '#include "hmx_loss1d2_loop.h"' in src)
    check("chain_shared_adapter", "static void l1d2_chain_shared(" in src)
    check("write_case_meta_via_loop", "hmx_loss1d2_write_case_meta(st->metadata, k, &st->obs[k])" in loop_src)
    check("finalize_call", "hmx_loss1d2_finalize_meta(metadata, obs, HMX_LOSS1D2_CASES, init_sync, rest, HMX_LOSS1D2_CASES)" in src)
    check("restore_loop_all12", "for (i = 0; i < HMX_LOSS1D2_CASES; ++i) if (cc[i].restore_bad) any_restore_bad = 1;" in src)
    check("no_stale_completed_write", "metadata[HMX_LOSS1D2_META_COMPLETED_ITERS] = completed;" not in src)
    check("obs_iters_set", "st->obs[k].iters = observed_iters;" in loop_src)
    # The working tree must match the committed source (no uncommitted drift).
    work = open(os.path.join(ROOT, HANDLER_REL), encoding="utf-8").read()
    check("working_tree_matches_committed", work == src)
    print("loss1d2_handler_compile_tests=%s fails=%d" % ("PASS" if fails == 0 else "FAIL", fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
