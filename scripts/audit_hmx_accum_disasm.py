#!/usr/bin/env python3
"""Disassembly audit for the accum-cvt1 Mode50 handler object."""
from pathlib import Path
import sys
d=Path(sys.argv[1]) if len(sys.argv)>1 else Path("build/accum_disasm")
t=(d/"run_mode50_accum.txt").read_text(encoding="utf-8",errors="replace")
h=(d/"hmx_accum_convert_and_read_dual.txt").read_text(encoding="utf-8",errors="replace")
s=(d/"hmx_accum_convert_and_read_sel.txt").read_text(encoding="utf-8",errors="replace")
checks=fails=0
def ck(c,tag):
    global checks,fails
    checks+=1
    if not c: fails+=1; print("FAIL "+tag)
ck('run_mode50_accum' in t,"handler_symbol")
ck(t.count("mxclracc.hf")==2,"two_mxclracc_sites_loop_body_not_unrolled")
ck(t.count("hmx_accum_convert_and_read_dual")==2,"two_dual_readout_call_sites")
ck(t.count("hmx_rs_convert_and_read")==0,"old_one_scale_helper_not_called")
ck(t.count("syncht")==11,"main_syncht11")
ck(t.count("0x5a5a5a5a")==5,"five_sentinel_constant_sites_after_branch_structuring")
ck(t.count("qurt_hvx_lock")==1 and t.count("qurt_hvx_unlock")==1,"one_hvx_lock_unlock")
ck(t.count("memuh")==25,"main_memuh25_echo_and_readbacks")
ck(h.count("cvt.hf = acc")==2,"helper_two_converts")
ck("r6 = #0x1" in h and "cvt.hf = acc(r6)" in h and
   "r7 = #0x1001" in h and "cvt.hf = acc(r7)" in h and
   "#0x1000" not in h,"second_convert_retains_0x1001_no_old_clear")
ck(s.count("cvt.hf = acc")==2,"scale32_helper_two_converts")
ck("r6 = #0x2001" in s and "cvt.hf = acc(r6)" in s and
   "r7 = #0x3001" in s and "cvt.hf = acc(r7)" in s,
   "scale32_selectors_0x2001_then_0x3001")
ck("0x10000001" not in t,"old_rs_pair_0x10000001_absent")
ck("0x10010001" in t,"new_rs_pair_0x10010001_present")
ck("0x30012001" in t,"scale32_rs_pair_0x30012001_present")
ck(t.count("bias = mxmem2")==4,"four_bias_loads")
print("accum_disasm_audit_checks=%d fail=%d"%(checks,fails))
print("accum_disasm_audit="+("FAIL" if fails else "PASS"))
sys.exit(1 if fails else 0)
