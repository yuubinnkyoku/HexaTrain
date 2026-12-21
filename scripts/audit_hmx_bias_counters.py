#!/usr/bin/env python3
"""Loop-aware source counter audit for bias-1 (N=8 seeds)."""
import re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "host_tests/hmx_acc_residual_rpc/hmx_mode50_bias.h"
CONTRACT = ROOT / "host_tests/hmx_acc_residual_rpc/hmx_bias_contract.h"

def arr(text, name):
    m = re.search(name + r"\[4\]\s*=\s*\{(.*?)\};", text, re.S)
    if not m: raise SystemExit("missing " + name)
    return [int(x, 0) for x in re.findall(r"0x[0-9A-Fa-f]+|\d+", m.group(1))]

def main():
    text = CONTRACT.read_text(encoding="utf-8")
    src = SRC.read_text(encoding="utf-8")
    pc, bc, ks = [1,4,1,1], [1,4,1,1], [1,2,1,1]
    exp = [arr(text, n) for n in
           ["HMX_BIAS_EXPECT_COUNTS_TOTAL","HMX_BIAS_EXPECT_COUNTS_PLAIN",
            "HMX_BIAS_EXPECT_COUNTS_B3","HMX_BIAS_EXPECT_RECON_LOOPS",
            "HMX_BIAS_EXPECT_RECON_VECTORS","HMX_BIAS_EXPECT_MID_TILES",
            "HMX_BIAS_EXPECT_MID_VECTORS","HMX_BIAS_EXPECT_PRO_TILES",
            "HMX_BIAS_EXPECT_PRO_VECTORS","HMX_BIAS_EXPECT_SYNC"]]
    fails=[]; checks=0
    def ck(c,t):
        nonlocal checks
        checks+=1
        if not c: fails.append(t); print("FAIL "+t)
    ck(src.count("for (si = 0; si < HMX_BIAS_NSEEDS; ++si)")==1,"seed_loop_bound_N")
    ck(src.count("hmx_rs_sync(&cc[1])")==2,"per_seed_guard_sync2")
    ck("si * 1024" in src and "si * 4096" in src and
       "si * HMX_RS_TOTAL_SLOTS" in src,"seed_indexed_operands_results")
    ck("hmx_c2_fill_vectors(l2_guard_lo" in src and
       "hmx_c2_scalar_refill_guard(l2_guard_lo)" in src,"guard_protocol_present")
    ck("hmx_rs_plain_tile" in src and "hmx_rs_b3_tile" in src,"single_seed_body")
    for s in range(4):
        k=ks[s]; p=pc[s]; b=bc[s]
        mx=p+b; mp=p*k; mb=b*3*k; mma=mp+mb
        cvt=2*(p+b); st=cvt; rl=p+b; rv=16*rl
        mt=b*3*k; mv=16*mt; pt=b*5*k; pv=16*pt
        sync=p*(2*k+1)+b*(6*k+2)+(2 if s==1 else 0)
        tt=mx | mma<<8 | cvt<<16 | st<<24
        pp=p | mp<<8 | cvt//2<<16 | st//2<<24
        bb=b | mb<<8 | cvt//2<<16 | st//2<<24
        ck(tt==exp[0][s],"total_S%d"%s); ck(pp==exp[1][s],"plain_S%d"%s)
        ck(bb==exp[2][s],"b3_S%d"%s); ck(rl==exp[3][s] and rv==exp[4][s],"recon_S%d"%s)
        ck(mt==exp[5][s] and mv==exp[6][s],"mid_S%d"%s)
        ck(pt==exp[7][s] and pv==exp[8][s],"pro_S%d"%s)
        ck(sync==exp[9][s],"sync_S%d"%s)
        print("bias_counter_sub S%d plain=%d b3=%d k=%d mma=%d/%d mid=%d pro=%d sync=%d"%(s,p,b,k,mp,mb,mt,pt,sync))
    ck(sum(exp[9])*8 + 2 == 890,"total_sync_890")
    ck(re.search(r"HMX_BIAS_EXPECT_TOTAL_SYNC\s*=\s*890",text) is not None,"total_registered")
    ck(re.search(r"HMX_BIAS_EXPECT_INIT_SYNC\s*=\s*2",text) is not None,"init_sync2")
    print("bias_counter_audit_checks=%d fail=%d"%(checks,len(fails)))
    print("bias_counter_audit="+"FAIL" if fails else "bias_counter_audit=PASS")
    return 1 if fails else 0
if __name__=="__main__": sys.exit(main())
