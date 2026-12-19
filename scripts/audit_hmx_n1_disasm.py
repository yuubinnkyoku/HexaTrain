#!/usr/bin/env python3
"""Static disassembly audit for the N1 (Mode 48) stamped object."""

import argparse
import os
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
    if not os.path.exists(path):
        check(False, "disasm_missing:%s" % path)
        return ins
    for line in open(path, "r", errors="replace"):
        m = re.match(r"^\s*([0-9a-fA-F]+):\s*(.*)$", line)
        if m:
            ins.append((int(m.group(1), 16), re.sub(r"\s+", " ", m.group(2)).strip()))
    return ins


def all_loops(ins):
    addr_to_i = {a: i for i, (a, _t) in enumerate(ins)}
    out = []
    for i, (addr, text) in enumerate(ins):
        m = re.search(r"loop0\(0x([0-9a-fA-F]+),#0x([0-9a-fA-F]+)\)", text)
        if not m:
            continue
        end = None
        for j in range(i + 1, len(ins)):
            if ":endloop0" in ins[j][1]:
                end = j
                break
        if end is None:
            check(False, "unterminated_loop_0x%x" % addr)
            continue
        body = addr_to_i.get(int(m.group(1), 16), i + 1)
        out.append(dict(start=i, target=int(m.group(1), 16),
                        count=int(m.group(2), 16), body=body, end=end,
                        text="\n".join(t for _a, t in ins[body:end + 1])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--handler", required=True)
    ap.add_argument("--nm", required=True)
    args = ap.parse_args()

    h = parse_disasm(args.handler)
    check(len(h) > 200, "handler_disasm_parse")
    if not h:
        return finish()
    htext = "\n".join(t for _a, t in h)
    nmtext = open(args.nm, errors="replace").read()
    check("run_mode48_n1_batch" in nmtext, "handler_symbol_in_nm")
    check("0xc2a6005" in htext, "build_id_0x0c2a6005_echo")
    check("0xc2a5008" in htext, "schema_0x0c2a5008_echo")

    mx = [i for i, (_a, t) in enumerate(h) if "mxclracc.hf" in t]
    act = [i for i, (_a, t) in enumerate(h) if "activation.hf = mxmem(" in t]
    wgt = [i for i, (_a, t) in enumerate(h) if "weight.hf = mxmem(" in t]
    cvt = [i for i, (_a, t) in enumerate(h) if "cvt.hf = acc(" in t]
    store = [i for i, (_a, t) in enumerate(h)
             if re.search(r"mxmem\([^)]*\)\s*=\s*cvt", t)]
    check(len(mx) == 1, "one_static_mxclracc")
    check(len(act) == 1 and len(wgt) == 1, "one_static_mma_packet")
    check(len(cvt) == 2, "two_static_convert")
    check(len(store) == 2, "two_static_store")
    check(abs(act[0] - wgt[0]) <= 1 if act and wgt else False,
          "mma_packet_complete")

    # main condition loop: r15 starts 0, increments, stops at 7.
    check(htext.count("r15 = #0x0") >= 1, "loop_counter_zero")
    check(htext.count("r15 = add(r15,#0x1)") == 1, "loop_counter_increment")
    cmpq = [i for i, (_a, t) in enumerate(h) if "cmp.eq(r15,#0x7)" in t]
    check(len(cmpq) == 1, "loop_stops_at_7")
    backs = [i for i, (_a, t) in enumerate(h)
             if re.search(r"jump:t 0x([0-9a-f]+)", t) and
             re.search(r"jump:t 0x([0-9a-f]+)", t).group(1) == "3190"]
    check(len(backs) == 1, "loop_backedge_once")
    loop_head = next((i for i, (a, _t) in enumerate(h) if a == 0x3190), -1)
    check(loop_head >= 0 and cmpq and backs and
          loop_head < cmpq[0] < backs[0],
          "loop_head_cmp_backedge_order")
    check(htext.count("jump:t 0x3190") == 1, "loop_head_unique")

    # The seven-condition loop contains exactly the per-condition instruction
    # template.  Static counts x 7 are the registered dynamic counts.
    if loop_head >= 0 and backs:
        check(all(loop_head < i < backs[0] for i in mx + act + wgt + cvt + store),
              "per_condition_ops_inside_loop")
        check(htext.count("r14 = add(r14,#0x800)") == 1 and
              htext.count("r23 = add(r23,#0x800)") == 1,
              "seven_condition_source_stride_0x800")
        check(max(mx) < act[0] < cvt[0] < store[0] < cvt[1] < store[1],
              "mxclracc_mma_cvt1_store1_cvt2_store2_order")
    check("r2 = #0x77c" in htext and "r3 = #0x7ff" in htext,
          "mma_rt_constants")
    check(htext.count("mxmem(r21,r12) = cvt") == 2, "same_store_rt_pair_twice")
    check("r21 = add(r16,#0x1800)" in htext, "store_destination_vtcm_0x1800")
    check("r12 = #0x700" in htext, "store_rt_0x700")
    check("r2 = #0x1" in htext and "r2 = #0x1000" in htext,
          "convert_rs_1_then_0x1000")

    # guard-fill echo + scalar refill (same C2 rev4 prologue, before loop)
    syncs = [i for i, (_a, t) in enumerate(h) if "syncht" in t]
    pre_sync = [i for i in syncs if loop_head < 0 or i < loop_head]
    check(len(pre_sync) >= 2, "precondition_sync_exists")
    if len(pre_sync) >= 2:
        s_echo = pre_sync[-2]
        s_ref = pre_sync[-1]
        seg = list(range(s_echo + 1, s_ref))
        echo_loads = [i for i in seg if "memuh(" in h[i][1]]
        meta_writes = [i for i in seg if re.search(
            r"memw\(r17\+#0x(74|7c)\)", h[i][1])]
        check(len(echo_loads) == 4, "guard_echo_four_scalar_loads")
        check(len(meta_writes) == 2, "guard_echo_two_metadata_writes")
        loops = all_loops(h)
        refill = [r for r in loops if s_echo < r["start"] < s_ref and
                  r["count"] == 32 and "memw(" in r["text"]]
        check(len(refill) == 4, "four_scalar_refill_loops_32")
        if len(refill) == 4:
            check(all(len(re.findall(r"\bmemw\(", r["text"])) == 1
                      for r in refill),
                  "one_memw_store_per_scalar_loop")
            first_store = min(r["body"] for r in refill)
            check(meta_writes and first_store > max(meta_writes),
                  "guard_echo_before_scalar_refill")
            check(max(r["end"] for r in refill) < s_ref,
                  "scalar_refill_before_syncht")
        print("n1_disasm_audit_rev3 echo_reads=%d echo_meta_writes=%d "
              "scalar_refill_loops=%d" %
              (len(echo_loads), len(meta_writes), len(refill)))

    # Guard fill pattern before echo: vmem guard stores and vsplat 0x5a5a.
    check("0x5a5a" in htext, "guard_sentinel_0x5a5a")
    check("vmem(" in htext, "vmem_operand_transfer_present")

    # Bias: exactly two bias register loads before the loop.
    bias_idx = [i for i, (_a, t) in enumerate(h) if "bias = mxmem2(" in t]
    check(len(bias_idx) == 2, "two_bias_loads")
    if loop_head >= 0:
        check(all(i < loop_head for i in bias_idx), "bias_loads_before_loop")

    # Revision 3: the second bias load must use a pointer with low-bit bias
    # set index = 1.  C2 rev4 expresses this as setbit(...,#0x0); rev2 omitted
    # it and this check must catch that.  Check the register used by the
    # second bias load is the result of a setbit(rX,#0x0), not a plain add.
    if len(bias_idx) == 2:
        m1 = re.search(r"bias = mxmem2\((r\d+)\)", h[bias_idx[0]][1])
        m2 = re.search(r"bias = mxmem2\((r\d+)\)", h[bias_idx[1]][1])
        check(m1 is not None and m2 is not None and
              m1.group(1) != m2.group(1),
              "two_distinct_bias_pointer_regs")
        if m2 is not None:
            b1 = m2.group(1)
            defs = [i for i in range(bias_idx[1]) if re.search(
                r"(?:^|[{ \t])" + re.escape(b1) + r"\s*=", h[i][1])]
            src = h[defs[-1]][1] if defs else ""
            check(bool(defs) and re.search(
                r"\b" + re.escape(b1) + r"\s*=\s*setbit\(r\d+,#0x0\)",
                src) is not None,
                "bias1_set_index_setbit_0")
        else:
            check(False, "bias1_set_index_setbit_0")
    else:
        check(False, "bias1_set_index_setbit_0")

    # There are four syncht sites around each converted half (one after each
    # store plus the data-load sync).  Order only; N1 has no critical-interval
    # prohibition and syncht is allowed.
    check(len(syncs) >= 4, "syncht_sites_present")
    print("n1_disasm_audit_counts mxclracc=%d mma=%d convert=%d store=%d "
          "conditions=7" % (len(mx) * 7, len(act) * 7,
                            len(cvt) * 7, len(store) * 7))
    print("n1_disasm_audit_static mxclracc=%d mma=%d convert=%d store=%d"
          % (len(mx), len(act), len(cvt), len(store)))
    return finish()


def finish():
    print("n1_disasm_audit_checks=%d fail=%d" % (CHECKS, len(FAILS)))
    if FAILS:
        print("n1_disasm_audit=FAIL")
        return 1
    print("n1_disasm_audit=PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
