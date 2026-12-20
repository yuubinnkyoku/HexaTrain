#!/usr/bin/env python3
"""Source-level runtime counter-arithmetic audit for Mode 49 rev2.

The rev1 failure was invisible to instruction-count disassembly: the static
counts were right but midkernel_tiles was incremented as 1+1+2=4.  This check
enumerates the literal delta sites in hmx_mode49_ft.h.
"""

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


def strip_comments(s):
    s = re.sub(r"/\*.*?\*/", " ", s, flags=re.S)
    s = re.sub(r"//[^\n]*", "", s)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    args = ap.parse_args()
    raw = open(args.source, encoding="utf-8", errors="replace").read()
    s = strip_comments(raw)

    def plusplus(name):
        return len(re.findall(r"\+\+\s*" + re.escape(name) + r"\b", s))

    def plus_assign(name):
        return [int(x) for x in re.findall(
            r"\b" + re.escape(name) + r"\s*\+=\s*([0-9]+)\b", s)]

    mt_pp = plusplus("midkernel_tiles")
    mt_vals = plus_assign("midkernel_tiles")
    mv_pp = plusplus("midkernel_vectors")
    mv_vals = plus_assign("midkernel_vectors")
    pt_pp = plusplus("prologue_tiles")
    pt_vals = plus_assign("prologue_tiles")
    pv_pp = plusplus("prologue_vectors")
    pv_vals = plus_assign("prologue_vectors")
    sync_pp = plusplus("sync_count")
    sync_calls = s.count("qurt_mem_syncht()")

    mid_tiles = mt_pp + sum(mt_vals)
    mid_vec = mv_pp + sum(mv_vals)
    pro_tiles = pt_pp + sum(pt_vals)
    pro_vec = pv_pp + sum(pv_vals)
    pv_assign = bool(re.search(r"\bprologue_vectors\s*=\s*prologue_tiles\s*\*\s*16\b", s))

    check(mid_tiles == 3, "midkernel_tiles_delta_3")
    check(mid_vec == 48, "midkernel_vectors_delta_48")
    check(pro_tiles == 5, "prologue_tiles_delta_5")
    check(pv_assign and pro_tiles * 16 == 80 and pro_vec == 0,
          "prologue_vectors_from_5_tiles_80")
    check(sync_calls == 14, "qurt_mem_syncht_sites_14")
    check(sync_pp == sync_calls, "sync_count_matches_syncht_sites")

    print("ft_counter_audit midkernel_tiles=%d (+sites=%d, plus_assign=%r) "
          "midkernel_vectors=%d (+sites=%d, plus_assign=%r) "
          "prologue_tiles=%d prologue_vectors=%d sync=%d"
          % (mid_tiles, mt_pp, mt_vals, mid_vec, mv_pp, mv_vals,
             pro_tiles, (pro_tiles * 16 if pv_assign else pro_vec),
             sync_calls))
    print("ft_counter_audit_checks=%d fail=%d" % (CHECKS, len(FAILS)))
    print("ft_counter_audit=%s" % ("FAIL" if FAILS else "PASS"))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
