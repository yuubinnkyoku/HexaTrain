#!/usr/bin/env python3
"""CPU consistency audit for ACCUM-1 policy: G2 band, oracle duplication,
boundary census and pre-registered G3 baseline values."""
import hashlib, re, sys
from pathlib import Path
RPC=Path(__file__).resolve().parent; EV=RPC.parents[1]/"docs/evidence/accum-cvt1-body-0x0C2A600E"
s=(RPC/"hmx_accum_expected.h").read_text()
checks=fails=0
def ck(c,t):
    global checks,fails
    checks+=1
    if not c: fails+=1; print("FAIL",t)
def u(n):
    m=re.search(r'static const uint16_t hmx_accum_'+n+r'\[[^\]]+\]\s*=\s*\{(.*?)\n\};',s,re.S)
    v=[int(x,16) for x in re.findall(r'0x[0-9A-Fa-f]+',m.group(1))]; assert len(v)==262144; return v
def d(n):
    m=re.search(r'static const double hmx_accum_'+n+r'\[[^\]]+\]\s*=\s*\{(.*?)\n\};',s,re.S)
    v=[float.fromhex(x) for x in re.findall(r'[-+]?0x[0-9A-Fa-f.]+p[-+]?\d+',m.group(1))]; assert len(v)==262144; return v
m=re.search(r'hmx_accum_boundary_mask\[HMX_ACCUM_POLICY_SLOTS\].*?\{(.*?)\n\};',s,re.S)
mask=[int(x) for x in re.findall(r'\b[01]\b',m.group(1))]
b=u("baseline"); lo=u("allowed_low"); hi=u("allowed_high"); oy=d("oracle_y")
ck(len(b)==262144,"slots")
ck(all((b[i]&0x7c00) not in (0,0x7c00) for i in range(262144)),"baseline_all_normal")
ck(all(lo[i]==((b[i]-1)&0xffff) and hi[i]==((b[i]+1)&0xffff) for i in range(262144)),
   "both_sided_pm1")
ck(all(((lo[i]+hi[i])//2)==b[i] for i in range(262144)),"r0_is_midpoint")
ck(sum(mask)==131522,"boundary_total_131522")
import struct
b32=[(x-0x0400)&0xffff for x in b]
ck(all((x&0x7c00) not in (0,0x7c00) for x in b32),"scale32_all_normal")
ck(all(struct.unpack("<H",struct.pack("<e",32.0*oy[i]))[0]==b32[i]
       for i in range(262144)),"scale32_baseline_from_32_oracle")
print("accum_cpu_scale32_baseline="+("PASS" if all((x&0x7c00) not in (0,0x7c00) for x in b32) else "FAIL"))
for v in (0,1):
    ck(sum(mask[si*32768+v*16384+j*1024+c]
           for si in range(8) for j in range(16) for c in range(1024))==65761,
       "boundary_per_variant_65761")
# Registered seed->variant->prefix layout: oracle must match per same seed/prefix.
ck(all(oy[(si*2)*262144//16+j*1024:(si*2)*262144//16+j*1024+1024]==
       oy[(si*2+1)*262144//16+j*1024:(si*2+1)*262144//16+j*1024+1024]
       for si in range(8) for j in range(16)),"oracle_plain_eq_b3")
def fb(x):
    e=(x>>10)&31; f=x&1023; v=f*2**-24 if e==0 else (1+f/1024)*2**(e-15)
    return -v if x&0x8000 else v
def ulp(x):
    e=(x>>10)&31; return 2**-24 if e==0 else 2**(e-25)
gate=[0,1,3,7,15]; gm=[]; pm=[]
for gi,j in enumerate(gate):
    ms=[]; aa=[]
    for si in range(8):
        p=(si*2+1)*16*1024+j*1024; ee=[(fb(b[p+c])-64*oy[p+c])/ulp(b[p+c]) for c in range(1024)]
        ms.append(sum(ee)/1024); aa.append(sum(map(abs,ee))/1024)
    gm.append(ms); pm.append(sum(aa)/8)
mx=max(abs(x) for row in gm for x in row)
print("accum_cpu_baseline_gate_max_abs_mean=%.12f"%mx)
print("accum_cpu_baseline_pooled_meanabs="+",".join("%.12f"%x for x in pm))
print("accum_cpu_baseline_delta_16_1=%.12f"%(pm[4]-pm[0]))
ck(mx<0.05,"baseline_g3a")
ck(all(0.20<=x<=0.35 for x in pm),"baseline_g3b")
ck(pm[4]-pm[0]<0.05,"baseline_g3c")
ck(hashlib.sha256(bytes(mask)).hexdigest()=="83e04a0d2bfd01aa0c4e8cf0f759732562133b59646980f7cb67ed0e9aa97ec5","boundary_digest")
print("accum_cpu_checks=%d fail=%d"%(checks,fails))
print("accum_cpu="+("FAIL" if fails else "PASS"))
sys.exit(1 if fails else 0)
