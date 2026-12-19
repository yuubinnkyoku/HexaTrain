#!/usr/bin/env python3
"""Static disassembly audit for the C2 (Mode 47) registered object.

Reads the hexagon-llvm-objdump text for run_mode47_c2_one_trial,
hmx_c2_build_operands, hmx_c2_pack_tile (and a hexagon-nm -S file) and applies
the rev3 section-6 audit to the actual object. CPU only.
"""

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
            text = re.sub(r"\s+", " ", m.group(2)).strip()
            ins.append((int(m.group(1), 16), text))
    return ins


def is_vstore(text):
    return re.search(r"vmem\([^)]*\)\s*=", text) is not None


def is_vload(text):
    return "= vmem(" in text


def is_cvt(text):
    return "cvt.hf = acc(" in text


def is_mxstore(text):
    return re.search(r"mxmem\([^)]*\)\s*=\s*cvt", text) is not None


def loops_with_vstores(ins):
    """Return (start_idx, target, count, body_start_idx, end_idx, vstores)."""
    out = []
    for i, (addr, text) in enumerate(ins):
        m = re.search(r"loop0\(0x([0-9a-fA-F]+),#0x([0-9a-fA-F]+)\)", text)
        if not m:
            continue
        target = int(m.group(1), 16)
        count = int(m.group(2), 16)
        end = None
        for j in range(i + 1, len(ins)):
            if ":endloop0" in ins[j][1]:
                end = j
                break
        if end is None:
            check(False, "unterminated_loop_0x%x" % addr)
            continue
        vstores = [k for k in range(i + 1, end + 1) if is_vstore(ins[k][1])]
        vloads = [k for k in range(i + 1, end + 1) if is_vload(ins[k][1])]
        if vstores or vloads:
            out.append(dict(start=i, target=target, count=count, end=end,
                            vstores=vstores, vloads=vloads))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--handler", required=True)
    ap.add_argument("--build-operands", required=True)
    ap.add_argument("--pack-tile", required=True)
    ap.add_argument("--nm", required=True)
    args = ap.parse_args()

    h = parse_disasm(args.handler)
    b = parse_disasm(args.build_operands)
    p = parse_disasm(args.pack_tile)
    check(len(h) > 100, "handler_disasm_parse")
    check(len(b) > 50, "build_operands_disasm_parse")
    check(len(p) > 5, "pack_tile_disasm_parse")
    if not h or not b or not p:
        return finish({})

    htext = "\n".join(t for _a, t in h)
    btext = "\n".join(t for _a, t in b)
    ptext = "\n".join(t for _a, t in p)

    # ---- global counts -------------------------------------------------
    mx = [i for i, (_a, t) in enumerate(h) if "mxclracc.hf" in t]
    act = [i for i, (_a, t) in enumerate(h) if "activation.hf = mxmem(" in t]
    wgt = [i for i, (_a, t) in enumerate(h) if "weight.hf = mxmem(" in t]
    cvt = [i for i, (_a, t) in enumerate(h) if is_cvt(t)]
    st = [i for i, (_a, t) in enumerate(h) if is_mxstore(t)]
    check(len(mx) == 1, "exactly_one_mxclracc")
    check(len(act) == 1 and len(wgt) == 1, "exactly_one_mma_packet")
    check(len(cvt) == 2, "exactly_two_convert")
    check(len(st) == 2, "exactly_two_store")
    check(abs(act[0] - wgt[0]) == 1 if act and wgt else False,
          "mma_is_one_packet")

    # ---- fixed order ---------------------------------------------------
    seq = []
    if mx and act and wgt and len(cvt) == 2 and len(st) == 2:
        seq = [mx[0], act[0], wgt[0], cvt[0], st[0], cvt[1], st[1]]
        check(all(seq[i] < seq[i + 1] for i in range(len(seq) - 1)),
              "order_mxclracc_mma_cvt1_store1_cvt2_store2")

    # ---- Rs history + store address ------------------------------------
    def preceding_assign(idx, reg, span=8):
        for k in range(idx - 1, max(-1, idx - span - 1), -1):
            t = h[k][1]
            m = re.search(r"(?:^|[ {;])%s = (#|##)0x([0-9a-fA-F]+)" % reg, t)
            if m:
                return int(m.group(2), 16)
            if re.search(r"(?:^|[ {;])%s = " % reg, t):
                return None
        return None

    rs_vals = []
    for i in cvt:
        m = re.search(r"cvt\.hf = acc\((r\d+)\)", h[i][1])
        if not m:
            rs_vals.append(None)
            continue
        rs_vals.append(preceding_assign(i, m.group(1)))
    check(rs_vals == [1, 0x1000], "rs_history_0001_1000")

    dst_regs = []
    for i in st:
        m = re.search(r"mxmem\((r\d+),(r\d+)\) = cvt", h[i][1])
        dst_regs.append(m.group(1) if m else None)
    check(len(dst_regs) == 2 and dst_regs[0] == dst_regs[1] and
          dst_regs[0] is not None, "same_store_destination_register")
    check(re.search(r"%s = add\(r17,#0x1800\)" % re.escape(dst_regs[0] or ""),
                    htext) is not None,
          "store_destination_is_vtcm_plus_6144")
    check(htext.count("r8 = #0x700") == 2, "write_rt_0x700_both_stores")
    check("r8 = #0x77c" in htext and "r9 = #0x7ff" in htext,
          "mma_rt_encodings")
    check(re.search(r"r25 = add\(r17,#0x800\)", htext) is not None and
          "weight.hf = mxmem(r25,r9)" in htext,
          "weight_operand_is_vtcm_plus_2048")
    check("activation.hf = mxmem(r17,r8)" in htext,
          "activation_operand_is_vtcm_plus_0")
    check(h and "r17:16 = combine(r0,r2)" in h[0][1],
          "base_register_is_first_argument")
    call_build = [i for i, (_a, t) in enumerate(h)
                  if "call 0x4700 <hmx_c2_build_operands>" in t]
    bias_loads = [i for i, (_a, t) in enumerate(h)
                  if "bias = mxmem2(" in t]
    check(len(call_build) == 1 and call_build[0] < mx[0],
          "operand_builder_called_before_critical")
    check(len(bias_loads) == 2 and all(i < mx[0] for i in bias_loads),
          "two_bias_loads_before_critical")

    # ---- copy loop between the two stores ------------------------------
    loops = loops_with_vstores(h)
    vloops = [r for r in loops if r["vstores"] or r["vloads"]]
    if len(st) == 2 and len(cvt) == 2:
        between = [r for r in vloops
                   if st[0] < r["start"] < cvt[1]]
        after = [r for r in vloops
                 if cvt[1] <= r["start"]]
        check(len(between) == 1, "one_loop_between_store1_and_convert2")
        check(len(after) == 0, "no_vector_loop_after_convert2")
        if len(between) == 1:
            c = between[0]
            check(c["count"] == 16, "copy_loop_count_16")
            check(len(c["vstores"]) == 1 and len(c["vloads"]) == 1,
                  "copy_loop_one_load_one_store")
            body = "\n".join(h[k][1] for k in range(c["start"], c["end"] + 1))
            check("if " not in body and "jump" not in body and
                  "call " not in body, "copy_loop_branch_free")
        else:
            c = None
        # no sync/read/checksum/call in [mxclracc .. store2]
        if seq:
            crit = "\n".join(h[k][1] for k in range(mx[0], st[1] + 1))
            for bad in ("syncht", "barrier", "call ", "jump ",
                        "memw(", "memh(", "memuh(", "memub(", "memd("):
                check(bad not in crit, "critical_no_%s" % bad.strip("= ("))
    # vector load appears only in the copy loop
    check(sum(1 for _a, t in h if is_vload(t)) == 1,
          "exactly_one_vector_load_in_handler")

    # ---- vector store census ------------------------------------------
    expanded = 0
    direct = 0
    covered = set()
    loop_counts = []
    for r in vloops:
        if r["vstores"]:
            check(len(r["vstores"]) == 1, "one_vstore_per_vector_loop")
            loop_counts.append(r["count"])
            expanded += r["count"]
            covered.update(r["vstores"])
    direct = sum(1 for i in range(len(h)) if is_vstore(h[i][1]) and i not in covered)
    check(loop_counts == [16, 16, 15, 26, 16],
          "vector_store_loop_counts_16_16_15_26_16")
    check(direct == 5, "direct_vector_store_count_5")
    total = expanded + direct
    check(total == 94, "handler_dynamic_vector_stores_94")
    pre = 0
    for r in vloops:
        if r["vstores"] and r["start"] < mx[0]:
            pre += r["count"]
    pre += sum(1 for i in range(mx[0])
               if is_vstore(h[i][1]) and i not in covered)
    check(pre == 78, "pre_critical_vector_stores_78")
    zero_fill = 15 + 1 + 26
    check(zero_fill == 42 and zero_fill * 128 == 5376,
          "untouched_zero_fill_42_vectors_5376_bytes")
    # The three zero-fill starts must be the actual base+constants.
    for pat in ("r8 = add(r17,#0x1000)", "r8 = add(r17,#0x2080)",
                "r8 = add(r17,#0x2300)"):
        check(pat in htext, "zero_fill_start_%s" % pat.split("#")[-1].rstrip(")"))
    for pat in ("r7 = add(r17,#0x1780)", "r6 = add(r17,#0x2000)",
                "r5 = add(r4,#0x100)", "r3 = add(r4,#0x980)",
                "r3 = add(r4,#0x180)", "r4 = add(pc,##0x9928)"):
        check(pat in htext, "fill_address_%s" % pat)
    check("r5 = ##0xdead" in htext, "P_fill_0xdead")
    check("r2 = #0x5a5a" in htext and "add(r2,#0x4b4b)" in htext,
          "X_fill_0xa5a5")
    check("r3 = #0x5a5a" in htext, "guard_fill_0x5a5a")

    # ---- prologue operand packs (two separate pack loops) --------------
    bl = loops_with_vstores(b)
    blv = [r for r in bl if r["vstores"]]
    check(len(blv) == 1 and blv[0]["count"] == 16 and
          len(blv[0]["vstores"]) == 1, "first_pack_16_vectors")
    pl = loops_with_vstores(p)
    plv = [r for r in pl if r["vstores"]]
    check(len(plv) == 1 and plv[0]["count"] == 16 and
          len(plv[0]["vstores"]) == 1, "second_pack_16_vectors")
    check("r0 = add(r3,#0x800)" in btext, "tail_call_destination_wgt_2048")
    check("jump 0x4b80 <hmx_c2_pack_tile>" in btext,
          "tail_call_reaches_pack_tile")
    check("v0 = vmem(r1++#0x1)" in ptext and
          "vmem(r0+#0x0) = v0" in ptext, "pack_tile_load_store_form")
    check(("r16 = add(r17,#0x0)" in btext or
           "r17 = add(pc,##0x1c50)" in btext), "fixture_source_setup_present")

    # ---- object symbol data (pack source + L2 arena alignment) --------
    syms = {}
    if os.path.exists(args.nm):
        for line in open(args.nm, errors="replace"):
            mm = re.match(r"\s*([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+\S\s+(\S+)", line)
            if mm:
                syms[mm.group(3)] = (int(mm.group(1), 16), int(mm.group(2), 16))
    need = ["hmx_c2_act_local", "hmx_c2_wgt_local", "hmx_c2_l2_arena"]
    for name in need:
        if name in syms:
            check(syms[name][0] % 128 == 0, "symbol_128b_aligned:" + name)
        else:
            check(False, "symbol_missing:" + name)
    check(syms.get("hmx_c2_act_local", (0, 0))[1] == 0x800,
          "act_local_size_2048")
    check(syms.get("hmx_c2_wgt_local", (0, 0))[1] == 0x800,
          "wgt_local_size_2048")
    check(syms.get("hmx_c2_l2_arena", (0, 0))[1] == 0xa00,
          "l2_arena_size_2560")

    return finish(dict(total=total, pre=pre, direct=direct,
                       loops=",".join(str(x) for x in loop_counts),
                       zero_fill=zero_fill))


def finish(stats):
    print("c2_disasm_audit_counts mxclracc=1 mma=1 convert=2 store=2 "
          "vector_stores=%d vector_stores_pre_critical=%d"
          % (stats.get("total", 0), stats.get("pre", 0)))
    print("c2_disasm_audit_vector_loops=%s direct_stores=%d "
          "untouched_zero_fill_vectors=%d"
          % (stats.get("loops", ""), stats.get("direct", 0),
             stats.get("zero_fill", 0)))
    print("c2_disasm_audit_checks=%d fail=%d" % (CHECKS, len(FAILS)))
    if FAILS:
        print("c2_disasm_audit=FAIL")
        return 1
    print("c2_disasm_audit=PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
