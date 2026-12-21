#!/usr/bin/env python3
"""Disassembly audit for the bias-1 Mode50 N-seed handler."""
import re, sys
from pathlib import Path

def main():
    d=Path(sys.argv[1]) if len(sys.argv)>1 else Path("build/rsdisasm")
    t=(d/"run_mode50_bias.txt").read_text(encoding="utf-8",errors="replace")
    fails=[]; checks=0
    def ck(c,s):
        nonlocal checks
        checks+=1
        if not c: fails.append(s); print("FAIL "+s)
    ck(t.count("hmx_bias_fill_sub_meta")==4,"four_fill_sub_meta_calls")
    ck(t.count("hmx_rs_plain_tile")==4,"four_plain_call_sites")
    ck(t.count("hmx_rs_b3_tile")==4,"four_b3_call_sites")
    ck(t.count("syncht")==4,"main_syncht4_global2_seed2")
    ck(t.count("memuh")==10,"main_memuh10_echo4_init_and_seed_plus_final")
    ck(t.count("0x5a5a5a5a")==3,"three_refill_constant_sites")
    ck(t.count("qurt_hvx_lock")==1 and t.count("qurt_hvx_unlock")==1,"one_hvx_lock_unlock")
    ck("run_mode50_bias" in t,"bias_handler_symbol")
    print("bias_disasm_audit_checks=%d fail=%d"%(checks,len(fails)))
    print("bias_disasm_audit="+("FAIL" if fails else "PASS"))
    return 1 if fails else 0
if __name__=="__main__": sys.exit(main())
