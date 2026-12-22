#!/usr/bin/env python3
"""Source-level counter re-enumeration for accum-1 (per-step delta x K=16)."""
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
# Per-step deltas from the two step functions.
plain={'mma':1,'cvt':2,'store':2,'sync':3,'recon':1,'vec':16}
b3={'mma':3,'cvt':2,'store':2,'sync':8,'recon':1,'vec':16,'pro':5,'provec':80,'mid':3,'midvec':48}
K=16
ck(src.count('mxclracc.hf')==2,"two_mxclracc_sites_one_per_variant")
ck('if (first) { asm volatile("mxclracc.hf' in src,"mxclracc_only_at_first")
ck(src.count('for (j = 0; j < HMX_ACCUM_K; ++j)')==3,"three_K_loops_metadata_plus_two_chains")
ck(num('HMX_ACCUM_K')==16,"K16")
ck(num('HMX_ACCUM_NSEEDS')==8,"N8")
ck(num('HMX_ACCUM_EXPECT_TOTAL_SYNC')==1426,"total1426")
ck(num('HMX_ACCUM_EXPECT_INIT_SYNC')==2,"init2")
ck(num('HMX_ACCUM_EXPECT_BOUNDARY_TOTAL')==131522,"boundary131522")
ck('HMX_ACCUM_EXPECT_RS_PAIR = 0x10010001u' in ct and
   '#define HMX_ACCUM_RS_CVT2 0x1001u' in ct,"retained_cvt_pair_0x10010001")
ck('#undef HMX_RS_RS_CVT2' in src and
   '#define HMX_RS_RS_CVT2 HMX_ACCUM_RS_CVT2' in src,"retain_override_before_helper")
expected={
 "MMA":(16,48),"CVT":(32,32),"STORE":(32,32),"SYNC":(48,130),"MX":(1,1),
 "RECON_LOOPS":(16,16),"RECON_VECTORS":(256,256),"PRO_TILES":(0,80),
 "PRO_VECTORS":(0,1280),"MID_TILES":(0,48),"MID_VECTORS":(0,768),
 "MMA_PLAIN":(16,0),"MMA_B3":(0,48)}
for name,(a,b) in expected.items():
    m=re.search(rf'HMX_ACCUM_EXPECT_{name}\[2\]\s*=\s*\{{([^}}]+)\}}',ct); assert m,name
    v=tuple(int(x) for x in re.findall(r'-?\d+',m.group(1)))
    ck(v==(a,b),f"contract_{name}")
print("accum_counter_plain_per_step mma=1 cvt=2 store=2 sync=3 recon=1 vec16")
print("accum_counter_b3_per_step mma=3 cvt=2 store=2 sync=8 recon=1 vec16 pro=5/80 mid=3/48")
print("accum_counter_per_variant plain:",{k:v*K for k,v in plain.items() if k in ('mma','cvt','store','sync')})
print("accum_counter_per_variant b3:",{k:v*K for k,v in b3.items() if k in ('mma','cvt','store','sync','pro','mid')})
print("accum_counter_seed_total=178 total=8*178+2=1426")
print("accum_counter_audit_checks=%d fail=%d"%(checks,fails))
print("accum_counter_audit="+("FAIL" if fails else "PASS"))
sys.exit(1 if fails else 0)
