#!/usr/bin/env python3
"""Static disassembly audit for Mode 50 realshape helpers and wrapper."""

import argparse
import re
import sys
from pathlib import Path

FAILS = []
CHECKS = 0


def ck(cond, tag):
    global CHECKS
    CHECKS += 1
    if not cond:
        FAILS.append(tag)
        print("FAIL " + tag)


def count(t, s):
    return t.count(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()
    d = Path(args.dir)
    names = {
        "main": "run_mode50_realshape",
        "plain": "hmx_rs_plain_tile",
        "b3": "hmx_rs_b3_tile",
        "conv": "hmx_rs_convert_and_read",
        "old": "run_mode49_fulltile",
    }
    t = {}
    for k, n in names.items():
        p = d / (n + ".txt")
        if not p.exists():
            ck(False, "missing_" + n)
            continue
        t[k] = p.read_text(encoding="utf-8", errors="replace")
    if len(t) != 5:
        print("rs_disasm_audit=FAIL")
        return 1

    ck("run_mode50_realshape" in t["main"], "main_symbol")
    ck(count(t["main"], "run_mode49_fulltile") >= 1, "calls_mode49_positive_control")
    ck(count(t["main"], "hmx_rs_plain_tile") == 3, "three_plain_call_sites")
    ck(count(t["main"], "hmx_rs_b3_tile") == 3, "three_b3_call_sites")
    ck(count(t["main"], "bias = mxmem2") == 2, "two_new_bias_loads")
    ck(count(t["main"], "syncht") == 2,
       "main_guard_protocol_straightline_syncht_2")
    ck(count(t["main"], "memuh") == 6,
       "main_echo_memuh_4_plus_existing_2")
    loop20 = re.findall(r"loop0\([^\n]*#0x20\)[\s\S]*?:endloop0",
                        t["main"])
    ck(len(loop20) == 4, "four_loop20_blocks_two_bias_two_refill")
    ck(count(t["main"], "0x5a5a5a5a") == 2,
       "two_scalar_refill_loops_32x_memw_5a5a5a5a")
    # The second new bias load must be preceded by a setbit(...,#0x0).  This
    # is the N1 rev3 set-index-one gate, separate from the old S0 call.
    bl = [i for i, line in enumerate(t["main"].splitlines())
          if "bias = mxmem2" in line]
    if len(bl) == 2:
        lines = t["main"].splitlines()
        m = re.search(r"(r\d+)\s*=\s*setbit\([^,]+,#0x0\)",
                      lines[bl[0] - 1])
        ck(m is not None and ("bias = mxmem2(%s)" % m.group(1)) in lines[bl[1]],
           "bias1_setbit_index0")
    else:
        ck(False, "bias1_setbit_index0")

    ck(count(t["plain"], "mxclracc.hf") == 1 and
       count(t["plain"], "activation.hf = mxmem") == 1 and
       count(t["plain"], "weight.hf = mxmem") == 1,
       "plain_helper_one_mma_template")
    ck(count(t["b3"], "mxclracc.hf") == 1 and
       count(t["b3"], "activation.hf = mxmem") == 3 and
       count(t["b3"], "weight.hf = mxmem") == 3,
       "b3_helper_three_mma_template")
    ck(count(t["conv"], "cvt.hf = acc") == 2 and
       count(t["conv"], "= cvt") == 2 and
       count(t["conv"], "vsub(") == 1,
       "convert_helper_two_convert_store_one_vsub_loop")
    ck(count(t["plain"], "syncht") == 2 and count(t["b3"], "syncht") == 6 and
       count(t["conv"], "syncht") == 2,
       "sync_template_2_6_2")
    # Unchanged Mode49 S0 path.
    ck(count(t["old"], "mxclracc.hf") == 2 and
       count(t["old"], "activation.hf = mxmem") == 4 and
       count(t["old"], "cvt.hf = acc") == 4 and
       count(t["old"], "= cvt") == 4 and
       count(t["old"], "vsub(") == 2 and
       count(t["old"], "syncht") == 14 and
       count(t["old"], "bias = mxmem2") == 2,
       "mode49_positive_control_templates")
    # Full object template totals (not execution totals, which are checked by
    # the loop-aware source counter audit).
    mx = sum(count(t[k], "mxclracc.hf") for k in t)
    mma = sum(count(t[k], "activation.hf = mxmem") for k in t)
    cv = sum(count(t[k], "cvt.hf = acc") for k in t)
    st = sum(count(t[k], "= cvt") for k in t)
    vs = sum(count(t[k], "vsub(") for k in t)
    sy = sum(count(t[k], "syncht") for k in t)
    ck((mx, mma, cv, st, vs, sy) == (4, 8, 6, 6, 3, 26),
       "combined_static_templates_4_8_6_6_3_26")
    # Bias-set bit index in main and old path.
    ck(t["main"].count("setbit(") >= 1, "setbit_present")
    # Source docs constants used for operand log are present in host contract;
    # disasm immediate width can split them, so verify their words in source is
    # the separate source counter audit's role.
    print("rs_disasm_audit_static mxclracc=%d mma=%d cvt=%d store=%d "
          "vsub=%d syncht=%d" % (mx, mma, cv, st, vs, sy))
    print("rs_disasm_audit_checks=%d fail=%d" % (CHECKS, len(FAILS)))
    print("rs_disasm_audit=%s" % ("FAIL" if FAILS else "PASS"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
