#!/usr/bin/env python3
"""Disassembly audit for the accum-1 Mode50 handler object."""
from pathlib import Path
import sys
d=Path(sys.argv[1]) if len(sys.argv)>1 else Path("build/accum_disasm")
t=(d/"run_mode50_accum.txt").read_text(encoding="utf-8",errors="replace")
checks=fails=0
def ck(c,tag):
    global checks,fails
    checks+=1
    if not c: fails+=1; print("FAIL "+tag)
ck('run_mode50_accum' in t,"handler_symbol")
ck(t.count("mxclracc.hf")==2,"two_mxclracc_sites_loop_body_not_unrolled")
ck(t.count("hmx_rs_convert_and_read")==2,"two_convert_call_sites")
ck(t.count("syncht")==11,"main_syncht11")
ck(t.count("0x5a5a5a5a")==3,"three_sentinel_constant_sites")
ck(t.count("qurt_hvx_lock")==1 and t.count("qurt_hvx_unlock")==1,"one_hvx_lock_unlock")
ck(t.count("memuh")==25,"main_memuh25_echo_and_readbacks")
print("accum_disasm_audit_checks=%d fail=%d"%(checks,fails))
print("accum_disasm_audit="+("FAIL" if fails else "PASS"))
sys.exit(1 if fails else 0)
