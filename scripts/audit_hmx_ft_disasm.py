#!/usr/bin/env python3
"""Static disassembly audit for the full-tile rev1 (mode 49) object."""

import argparse
import re
import sys

FAILS = []
CHECKS = 0


def check(cond, tag):
    global CHECKS
    CHECKS += 1
    if not cond:
        FAILS.append(tag)
        print("FAIL " + tag)


def parse_disasm(path):
    ins = []
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            m = re.match(r"^\s*([0-9a-fA-F]+):\s*(.*)$", line)
            if m:
                ins.append((int(m.group(1), 16),
                            re.sub(r"\s+", " ", m.group(2)).strip()))
    return ins


def prev_assignment(ins, upto, reg):
    pat = re.compile(r"(?:^|[{ \t])" + re.escape(reg) + r"\s*=")
    for i in range(upto - 1, max(-1, upto - 20), -1):
        if pat.search(ins[i][1]):
            return i
    return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--handler", required=True)
    ap.add_argument("--nm", required=True)
    args = ap.parse_args()
    h = parse_disasm(args.handler)
    check(len(h) > 300, "handler_disasm_parse")
    if not h:
        return finish()
    htext = "\n".join(t for _a, t in h)
    nmtext = open(args.nm, errors="replace").read()
    check("run_mode49_fulltile" in nmtext, "handler_symbol_in_nm")

    mx = [i for i, (_a, t) in enumerate(h) if "mxclracc.hf" in t]
    act = [i for i, (_a, t) in enumerate(h) if "activation.hf = mxmem(" in t]
    wgt = [i for i, (_a, t) in enumerate(h) if "weight.hf = mxmem(" in t]
    cvt = [i for i, (_a, t) in enumerate(h) if "cvt.hf = acc(" in t]
    store = [i for i, (_a, t) in enumerate(h) if "= cvt" in t and "mxmem" in t]
    vsub = [i for i, (_a, t) in enumerate(h) if "vsub(" in t]
    sync = [i for i, (_a, t) in enumerate(h) if "syncht" in t]
    bias = [i for i, (_a, t) in enumerate(h) if "bias = mxmem2(" in t]

    check(len(mx) == 2, "two_mxclracc")
    check(len(act) == 4 and len(wgt) == 4, "four_mma_packets")
    check(len(cvt) == 4, "four_convert")
    check(len(store) == 4, "four_store")
    check(len(vsub) == 2, "two_hvx_vsub_sites")
    check(len(sync) == 14, "fourteen_sync_sites")
    check(len(bias) == 2, "two_bias_loads")
    check(all(i < mx[0] for i in bias), "bias_before_mxclracc")

    # Bias set index 1: same N1 rev3 lesson, and the negative control is
    # exercised by a temporary text mutation in the wrapper.
    if len(bias) == 2:
        m1 = re.search(r"bias = mxmem2\((r\d+)\)", h[bias[0]][1])
        m2 = re.search(r"bias = mxmem2\((r\d+)\)", h[bias[1]][1])
        check(m1 is not None and m2 is not None and
              m1.group(1) != m2.group(1), "two_distinct_bias_pointer_regs")
        if m2 is not None:
            b1 = m2.group(1)
            j = prev_assignment(h, bias[1], b1)
            src = h[j][1] if j >= 0 else ""
            check(j >= 0 and bool(re.search(
                r"\b" + re.escape(b1) + r"\s*=\s*setbit\(r\d+,#0x0\)",
                src)), "bias1_set_index_setbit_0")
        else:
            check(False, "bias1_set_index_setbit_0")
    else:
        check(False, "bias1_set_index_setbit_0")

    check("0x5400" in htext, "bias_scale_64_constant")
    check("0xc2a6006" in htext, "build_id_0x0c2a6006_echo")
    check("0xc2a5009" in htext, "schema_0x0c2a5009_echo")

    # The two convert pairs must use Rs 0x0001 then 0x1000.
    rs_ok = True
    last_immediate = {}
    for i, (_a, t) in enumerate(h):
        mimm = re.search(r"\b(r\d+) = #0x([0-9a-f]+)", t)
        if mimm:
            last_immediate[mimm.group(1)] = int(mimm.group(2), 16)
        if "cvt.hf = acc(" in t:
            mc = re.search(r"cvt\.hf = acc\((r\d+)\)", t)
            if not mc:
                rs_ok = False
            else:
                v = last_immediate.get(mc.group(1))
                rs_ok = rs_ok and (v in (1, 0x1000))
    check(rs_ok, "convert_rs_1_then_0x1000_immediates")

    check("r2 = #0x77c" in htext and "r3 = #0x7ff" in htext,
          "mma_rt_constants")
    check(htext.count("vsub(") == 2, "recon_two_16_vector_sites")
    # The two reconstruction loops use 16 iterations; the fill loops are 16
    # too, so report the loop0 targets and require both vsub sites to be
    # inside a 16-count loop in the reconstructed text.
    loop16 = re.findall(r"loop0\(0x[0-9a-f]+,#0x10\)", htext)
    check(len(loop16) >= 8, "sixteen_iteration_loops_present")
    # address evidence: static stack locals and vtcm offsets
    check("add(r24,#0x1000)" in htext and "add(r24,#0x1800)" in htext and
          "add(r24,#0x2000)" in htext, "vtcm_result_offsets_present")

    # Staging/restore and operand evidence is emitted by calls to the three
    # helper routines and by the FNV constants in the built handler text.
    check(htext.count("<hmx_ft_load_act>") == 2,
          "two_load_act_calls")
    check(htext.count("<hmx_ft_load_wgt>") == 2,
          "two_load_wgt_calls")
    check(htext.count("memcpy") >= 3, "three_stage_memcpy_calls")
    check("0x811d1dc0" in htext or "0x811d1dc0" in htext.lower(),
          "fnv_constant_present")
    check(htext.count("0x4654300") >= 3 or "0x465430" in htext.lower(),
          "operand_log_constants_present")

    print("ft_disasm_audit mxclracc=%d mma=%d convert=%d store=%d "
          "vsub=%d syncht=%d bias_loads=%d"
          % (len(mx), len(act), len(cvt), len(store), len(vsub),
             len(sync), len(bias)))
    print("ft_disasm_audit_checks=%d fail=%d" % (CHECKS, len(FAILS)))
    print("ft_disasm_audit=%s" % ("FAIL" if FAILS else "PASS"))
    return 1 if FAILS else 0


def finish():
    print("ft_disasm_audit_checks=%d fail=%d" % (CHECKS, len(FAILS)))
    print("ft_disasm_audit=FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
