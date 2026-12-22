#!/usr/bin/env python3
"""Source-level counter re-enumeration for accum-freq1 fresh-chain schedule."""
from pathlib import Path
import re, sys
ROOT=Path(__file__).resolve().parents[1]
src=(ROOT/"host_tests/hmx_acc_residual_rpc/hmx_mode50_accum.h").read_text()
ct=(ROOT/"host_tests/hmx_acc_residual_rpc/hmx_accum_contract.h").read_text()
checks=fails=0
def ck(c,t):
    global checks,fails
    checks+=1
    if not c: fails+=1; print("FAIL "+t)
def num(name):
    m=re.search(rf'(?:#define\s+{name}\s+|{name}\s*=\s*)(\d+)',ct); assert m,name; return int(m.group(1))
# Fresh chains n=1..16: sum(1..16)=136 accumulation steps; one readout per n.
K=16
steps=sum(range(1,K+1)); reads=K
plain={'mma':steps,'cvt':2*reads,'store':2*reads,'sync':steps+2*reads,
       'mx':K,'recon':reads,'vec':16*reads}
b3={'mma':3*steps,'cvt':2*reads,'store':2*reads,'sync':6*steps+2*reads+2,
    'mx':K,'recon':reads,'vec':16*reads,'pro':5*steps,'provec':80*steps,
    'mid':3*steps,'midvec':48*steps}
ck(src.count('mxclracc.hf')==2,"two_mxclracc_sites_one_per_variant")
ck('if (first) { asm volatile("mxclracc.hf' in src,"mxclracc_only_at_first")
ck(src.count('for (n = 1; n <= HMX_ACCUM_K; ++n)')==2,"two_fresh_chain_nloops")
ck(src.count('for (j = 0; j < n; ++j)')==2,"two_nested_prefix_loops")
ck('j == 0, j == n - 1, &cc[0]' in src and
   'j == 0, j == n - 1, &cc[1]' in src,"readout_only_at_chain_end")
ck('if (readout)' in src,"guard_readout_conditional")
ck(src.count('for (j = 0; j < HMX_ACCUM_K; ++j)')==1,"only_metadata_K_loop_left")
ck(num('HMX_ACCUM_K')==16,"K16")
ck(num('HMX_ACCUM_NSEEDS')==8,"N8")
ck(num('HMX_ACCUM_EXPECT_TOTAL_SYNC')==8146,"total8146")
ck(num('HMX_ACCUM_EXPECT_INIT_SYNC')==2,"init2")
ck(num('HMX_ACCUM_EXPECT_BOUNDARY_TOTAL')==131522,"boundary131522")
ck('HMX_ACCUM_EXPECT_RS_PAIR = 0x10010001u' in ct and
   '#define HMX_ACCUM_RS_CVT2 0x1001u' in ct,"retained_cvt_pair_0x10010001")
ck('#undef HMX_RS_RS_CVT2' in src and
   '#define HMX_RS_RS_CVT2 HMX_ACCUM_RS_CVT2' in src,"retain_override_before_helper")
expected={
 "MMA":(136,408),"CVT":(32,32),"STORE":(32,32),"SYNC":(168,850),"MX":(16,16),
 "RECON_LOOPS":(16,16),"RECON_VECTORS":(256,256),"PRO_TILES":(0,680),
 "PRO_VECTORS":(0,10880),"MID_TILES":(0,408),"MID_VECTORS":(0,6528),
 "MMA_PLAIN":(136,0),"MMA_B3":(0,408)}
for name,(a,b) in expected.items():
    m=re.search(rf'HMX_ACCUM_EXPECT_{name}\[2\]\s*=\s*\{{([^}}]+)\}}',ct); assert m,name
    v=tuple(int(x) for x in re.findall(r'-?\d+',m.group(1)))
    ck(v==(a,b),f"contract_{name}")
print("accum_counter_steps_per_variant=%d reads=%d"%(steps,reads))
print("accum_counter_per_variant plain:",plain)
print("accum_counter_per_variant b3:",b3)
print("accum_counter_seed_total=%d total=8*%d+2=%d"%(plain['sync']+b3['sync'],plain['sync']+b3['sync'],(plain['sync']+b3['sync'])*8+2))
print("accum_counter_audit_checks=%d fail=%d"%(checks,fails))
print("accum_counter_audit="+("FAIL" if fails else "PASS"))
sys.exit(1 if fails else 0)
