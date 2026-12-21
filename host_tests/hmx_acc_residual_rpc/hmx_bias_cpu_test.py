#!/usr/bin/env python3
"""CPU consistency audit for bias-1 N=8 policy and G3 baseline numbers."""
import hashlib, math, re, struct, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RPC = ROOT / "host_tests" / "hmx_acc_residual_rpc"
EV = ROOT / "docs" / "evidence" / "bias-body-0x0C2A600A"
sys.path.insert(0, str(RPC))
import hmx_c2_independent_classifier_test as c2

CHECKS = 0
FAILS = 0
def check(c, tag):
    global CHECKS, FAILS
    CHECKS += 1
    if not c: FAILS += 1; print("FAIL", tag)
def sha(b): return hashlib.sha256(b).hexdigest()
def u(name):
    m=re.search(r'static const uint16_t hmx_bias_'+name+r'\[HMX_BIAS_POLICY_SLOTS\]\s*=\s*\{(.*?)\n\};', t, re.S)
    v=[int(x,16) for x in re.findall(r'0x[0-9A-Fa-f]+',m.group(1))]; assert len(v)==114688; return v
def d(name):
    m=re.search(r'static const double hmx_bias_'+name+r'\[HMX_BIAS_POLICY_SLOTS\]\s*=\s*\{(.*?)\n\};', t, re.S)
    v=[float.fromhex(x) for x in re.findall(r'[-+]?0x[0-9A-Fa-f.]+p[-+]?\d+',m.group(1))]; assert len(v)==114688; return v
def mk(name):
    m=re.search(r'static const unsigned char hmx_bias_'+name+r'\[HMX_BIAS_POLICY_SLOTS\]\s*=\s*\{(.*?)\n\};', t, re.S)
    v=[int(x) for x in re.findall(r'\b[01]\b',m.group(1))]; assert len(v)==114688; return v
def ulp(v):
    if v == 0: return 2**-24
    e=math.floor(math.log2(abs(v)))
    return 2**-24 if e < -14 else 2.0**(e-10)

t=(RPC/"hmx_bias_expected.h").read_text()
r0=u("expected_recon"); p0=u("expected_pos"); n0=u("expected_neg")
lo=u("allowed_recon_low"); hi=u("allowed_recon_high")
oy=d("oracle_y"); mask=mk("boundary_mask")
check(len(r0)==114688, "length_114688")
check(all(r != 0 and (r & 0x7c00) != 0 for r in r0), "baseline_normal")
check(all(lo[i] == ((r0[i]-1)&0xffff) and hi[i] == ((r0[i]+1)&0xffff) for i in range(114688)),
      "allowed_is_baseline_pm1_all_cells")
check(sha(bytes(mask))=="0f2774117f9848b7b694cafe75261cf21ac0d86e8a8072d8d2f60b166b29932c", "boundary_sha")
check(sha(b"".join(struct.pack("<2H",lo[i],hi[i]) for i in range(114688)))==
      "28d21a2b8c32bd67c58285913601359dba8b66549f5ef668681fef51a4792184", "allowed_sha")
check(sha(struct.pack("<114688d", *oy))=="9cf77a9f7fcc725f6774321dd60cd2d38fd09323f0f4cf9f66a54c9e725ddbc5", "oracle_sha")
check(sum(mask)==57222, "boundary_total_57222")
# S1 seed0 = realshape-1 S1 (same seed, same 64x64 generator).
rt=(ROOT/"host_tests/hmx_acc_residual_rpc/hmx_rs_expected.h").read_text()
m=re.search(r'static const uint16_t hmx_rs_expected_recon\[HMX_RS_POLICY_SLOTS\]\s*=\s*\{(.*?)\n\};',rt,re.S)
rr=[int(x,16) for x in re.findall(r'0x[0-9A-Fa-f]+',m.group(1))]
check(r0[2048:2048+8192]==rr[2048:2048+8192], "seed0_S1_matches_realshape1")

pbase=[0,2048,10240,12288]; nc=[1024,4096,1024,1024]
maxabs=0.0; worst=None; allmeans=[]
for si in range(8):
    for sub in range(4):
        off=si*14336+pbase[sub]+nc[sub]
        ee=[]
        for i in range(nc[sub]):
            v=c2.fp16_to_f64(r0[off+i])/64.0
            ee.append((v-oy[off+i])/ulp(v))
        mean=sum(ee)/len(ee); allmeans.append(mean)
        if abs(mean)>maxabs: maxabs=abs(mean); worst=(si,sub,mean)
print("bias_cpu_max_abs_mean_ulp=%.9f worst_seed=%d worst_sub=%d"%(maxabs,worst[0],worst[1]))
check(maxabs < 0.05, "all_32_b3_means_within_0p05")
print("bias_cpu_means_abs_max=%.9f"%maxabs)
print("bias_cpu_checks=%d fail=%d"%(CHECKS,FAILS))
print("bias_cpu=%s"%("FAIL" if FAILS else "PASS"))
raise SystemExit(1 if FAILS else 0)
