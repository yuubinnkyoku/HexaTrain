#!/usr/bin/env python3
"""Disassembly audit for the accum-1 Mode50 handler object."""
from pathlib import Path
import sys
d=Path(sys.argv[1]) if len(sys.argv)>1 else Path("build/accum_disasm")
t=(d/"run_mode50_accum.txt").read_text(encoding="utf-8",errors="replace")
h=(d/"hmx_rs_convert_and_read.txt").read_text(encoding="utf-8",errors="replace")
checks=fails=0
def ck(c,tag):
    global checks,fails
    checks+=1
    if not c: fails+=1; print("FAIL "+tag)
ck('run_mode50_accum' in t,"handler_symbol")
ck(t.count("mxclracc.hf")==2,"two_mxclracc_sites_loop_body_not_unrolled")
ck(t.count("hmx_rs_convert_and_read")==2,"two_convert_call_sites")
ck(t.count("syncht")==11,"main_syncht11")
ck(t.count("0x5a5a5a5a")==5,"five_sentinel_constant_sites_after_branch_structuring")
ck(t.count("qurt_hvx_lock")==1 and t.count("qurt_hvx_unlock")==1,"one_hvx_lock_unlock")
ck(t.count("memuh")==25,"main_memuh25_echo_and_readbacks")
ck(h.count("cvt.hf = acc")==2,"helper_two_converts")
ck("r7 = #0x1001" in h and "cvt.hf = acc(r7)" in h and
   "#0x1000" not in h,"second_convert_retains_0x1001_no_old_clear")
ck("0x10000001" not in t,"old_rs_pair_0x10000001_absent")
ck("0x10010001" in t,"new_rs_pair_0x10010001_present")
print("accum_disasm_audit_checks=%d fail=%d"%(checks,fails))
print("accum_disasm_audit="+("FAIL" if fails else "PASS"))
sys.exit(1 if fails else 0)
