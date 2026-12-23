#!/usr/bin/env python3
"""Source-level counter re-enumeration for accum-cvt1 dual-scale schedule."""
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
# Fresh chains n=1..16: sum(1..16)=136 accumulation steps; one dual-scale
# readout per n (scale64 then scale32, two converts each).
K=16
steps=sum(range(1,K+1)); reads=K
plain={'mma':steps,'cvt':4*reads,'store':4*reads,'sync':steps+4*reads,
       'mx':K,'recon':2*reads,'vec':32*reads}
b3={'mma':3*steps,'cvt':4*reads,'store':4*reads,'sync':6*steps+4*reads+2,
    'mx':K,'recon':2*reads,'vec':32*reads,'pro':5*steps,'provec':80*steps,
    'mid':3*steps,'midvec':48*steps}
ck(src.count('mxclracc.hf')==2,"two_mxclracc_sites_one_per_variant")
ck('if (first) { asm volatile("mxclracc.hf' in src,"mxclracc_only_at_first")
ck(src.count('for (n = 1; n <= HMX_ACCUM_K; ++n)')==2,"two_fresh_chain_nloops")
ck(src.count('for (j = 0; j < n; ++j)')==2,"two_nested_prefix_loops")
ck('j == 0, j == n - 1, &cc[0]' in src and
   'j == 0, j == n - 1, &cc[1]' in src,"readout_only_at_chain_end")
ck('if (readout)' in src,"guard_readout_conditional")
ck(src.count('for (j = 0; j < HMX_ACCUM_K; ++j)')==1,"only_metadata_K_loop_left")
ck(src.count('hmx_accum_convert_and_read_dual(')==3,
   "two_dual_readout_calls_plus_definition")
ck('slot_base + HMX_ACCUM_RESULT_INTS64' in src,"scale32_result_offset")
ck(re.search(r'HMX_ACCUM_RS_CVT3,\s*HMX_ACCUM_RS_CVT4,\s*c',src) is not None,
   "scale32_selectors")
ck('init_bias20((uint32_t *)(void *)out_pos, 0x5000u' in src and
   'init_bias20((uint32_t *)(void *)out_neg, 0x5000u' in src,
   "scale32_bias_payloads")
ck(src.count('bias = mxmem2')==4,"four_bias_loads")
ck(num('HMX_ACCUM_K')==16,"K16")
ck(num('HMX_ACCUM_NSEEDS')==8,"N8")
ck(num('HMX_ACCUM_EXPECT_TOTAL_SYNC')==8658,"total8658")
ck(num('HMX_ACCUM_EXPECT_INIT_SYNC')==2,"init2")
ck(num('HMX_ACCUM_EXPECT_BOUNDARY_TOTAL')==131522,"boundary131522")
ck('HMX_ACCUM_EXPECT_RS_PAIR = 0x10010001u' in ct and
   '#define HMX_ACCUM_RS_CVT2 0x1001u' in ct,"retained_cvt_pair_0x10010001")
ck('HMX_ACCUM_EXPECT_RS_PAIR32 = 0x30012001u' in ct and
   '#define HMX_ACCUM_RS_CVT3 0x2001u' in ct and
   '#define HMX_ACCUM_RS_CVT4 0x3001u' in ct,"scale32_cvt_pair_0x30012001")
ck('HMX_ACCUM_EXPECT_BIAS_LOADS = 4' in ct and
   'HMX_ACCUM_EXPECT_BIAS_SETS = 0x03020100u' in ct,"four_bias_sets")
ck('#undef HMX_RS_RS_CVT2' in src and
   '#define HMX_RS_RS_CVT2 HMX_ACCUM_RS_CVT2' in src,"retain_override_before_helper")
expected={
 "MMA":(136,408),"CVT":(64,64),"STORE":(64,64),"SYNC":(200,882),"MX":(16,16),
 "RECON_LOOPS":(32,32),"RECON_VECTORS":(512,512),"PRO_TILES":(0,680),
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
