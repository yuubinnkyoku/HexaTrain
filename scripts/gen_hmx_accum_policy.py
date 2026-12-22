#!/usr/bin/env python3
"""ACCUM-1 (Mode 50, S0-shaped 32x32, 8 seeds x 16 prefixes) fixture."""
import csv, hashlib, struct, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RPC = ROOT / "host_tests" / "hmx_acc_residual_rpc"
EV = ROOT / "docs" / "evidence" / "accum-body-0x0C2A600B"
MASK = (1 << 64) - 1
BASE = 0xE3C0117E5EEDF00D
SEEDS = [(BASE + i) & MASK for i in range(8)]
GOLDEN = 0x9E3779B97F4A7C15
K = 16
CELLS = 1024
NSLOT = 8 * 2 * K * CELLS
sys.path.insert(0, str(RPC)); sys.path.insert(0, str(ROOT / "scripts"))
import hmx_c2_independent_classifier_test as c2
import gen_hmx_ft_policy as gft

def sha(b): return hashlib.sha256(b).hexdigest()
def fnv1a(raw):
    h=2166136261
    for c in raw: h=((h^c)*16777619)&0xFFFFFFFF
    return h

def step_arrays(seed,j):
    """Registered per-step operand pure function: state=seed XOR ((j+1)*golden)."""
    state=(seed ^ (((j+1)*GOLDEN)&MASK))&MASK
    w=[]; x=[]
    for _ in range(CELLS):
        state^=(state<<13)&MASK; state^=state>>7; state^=(state<<17)&MASK; state&=MASK
        w.append(4.0*((state>>11)/9007199254740992.0)-2.0)
        state^=(state<<13)&MASK; state^=state>>7; state^=(state<<17)&MASK; state&=MASK
        x.append(4.0*((state>>11)/9007199254740992.0)-2.0)
    return x,w

def split_hi_lo(vals):
    hi=[c2.f64_to_fp16_rn(v) for v in vals]
    lo=[c2.f64_to_fp16_rn(struct.unpack("<f",struct.pack("<f",v-gft.f16v(b)))[0]) for v,b in zip(vals,hi)]
    return hi,lo

def dot(x,w):
    out=[]
    for s in range(32):
        for o in range(32):
            acc=0.0
            for i in range(32): acc += x[s*32+i]*w[o*32+i]
            out.append(acc)
    return out

def arrays_fmt(name, vals, per=16):
    lines=["static const uint16_t hmx_accum_%s[%d] = {"%(name,len(vals))]
    for i in range(0,len(vals),per):
        lines.append("  "+", ".join("0x%04Xu"%x for x in vals[i:i+per]) + ",")
    lines.append("};"); return lines

def main():
    EV.mkdir(parents=True, exist_ok=True)
    cases={n:[] for n in ("ahi","alo","whi","wlo")}
    oracle=[]; baseline=[]; low=[]; high=[]; mask=[]; dvals=[]
    fnvs=[]
    maxscaled=0.0
    for si,seed in enumerate(SEEDS):
        acc=[0.0]*CELLS
        for j in range(K):
            x,w=step_arrays(seed,j)
            xhi,xlo=split_hi_lo(x); whi,wlo=split_hi_lo(w)
            for nm,a in (("ahi",xhi),("alo",xlo),("whi",whi),("wlo",wlo)):
                cases[nm].extend(a)
            fnvs.append([fnv1a(struct.pack("<1024H", *a)) for a in (xhi,xlo,whi,wlo)])
            dotj=dot(x,w)
            for c in range(CELLS): acc[c]+=dotj[c]
            for v in range(2):   # duplicate oracle/allowed for plain and B3
                blk=(si*2+v)*K+j
                for c in range(CELLS):
                    a=acc[c]; s=64.0*a; maxscaled=max(maxscaled,abs(s))
                    bp,bn=gft.clamped_rn(a); r0=gft.rn_sub(bp,bn)
                    if ((r0 & 0x7C00)==0) or ((r0 & 0x7C00)==0x7C00):
                        raise SystemExit("accum baseline not normal at %d %d %d: %04x"%(si,j,c,r0))
                    d=gft.bdist_ulp(a)
                    oracle.append(a); baseline.append(r0)
                    low.append((r0-1)&0xFFFF); high.append((r0+1)&0xFFFF)
                    mask.append(1 if d<=0.25 else 0); dvals.append(d)
        print("accum_seed_done",si,hex(seed),flush=True)
    assert len(oracle)==NSLOT
    # Generator loops seed->prefix->variant.  Registered layout is
    # seed->variant->prefix->cell.  Reorder all policy-level arrays.
    def reorder(a):
        out=[None]*NSLOT
        for si in range(8):
            for j in range(K):
                for v in range(2):
                    oi=((si*K+j)*2+v)*CELLS
                    ni=((si*2+v)*K+j)*CELLS
                    out[ni:ni+CELLS]=a[oi:oi+CELLS]
        return out
    oracle=reorder(oracle); baseline=reorder(baseline)
    low=reorder(low); high=reorder(high); mask=reorder(mask); dvals=reorder(dvals)
    print("accum_max_abs_scaled",maxscaled)
    print("accum_boundary_total",sum(mask))
    boundary_bytes=bytes(mask)
    allowed_bytes=b"".join(struct.pack("<2H",low[i],high[i]) for i in range(NSLOT))
    oracle_bytes=struct.pack("<%dd"%NSLOT,*oracle)
    (EV/"boundary-band.serialized").write_bytes(boundary_bytes)
    (EV/"allowed-sets.serialized").write_bytes(allowed_bytes)
    (EV/"oracle-double.serialized").write_bytes(oracle_bytes)
    with open(EV/"boundary-band.csv","w",newline="",encoding="utf-8") as f:
        wr=csv.writer(f); wr.writerow(["seed","variant","prefix","decoded_cell","d_ulp"])
        for s in range(8):
            for v in range(2):
                for j in range(K):
                    b=((s*2+v)*K+j)*CELLS
                    for c in range(CELLS):
                        if mask[b+c]: wr.writerow([s,["plain","b3"][v],j+1,c,"%.17g"%dvals[b+c]])
    with open(EV/"allowed-sets.csv","w",newline="",encoding="utf-8") as f:
        wr=csv.writer(f); wr.writerow(["seed","variant","prefix","decoded_cell","baseline","low","high","boundary"])
        for s in range(8):
            for v in range(2):
                for j in range(K):
                    b=((s*2+v)*K+j)*CELLS
                    for c in range(CELLS):
                        wr.writerow([s,["plain","b3"][v],j+1,c,
                                     "0x%04X"%baseline[b+c],"0x%04X"%low[b+c],
                                     "0x%04X"%high[b+c],mask[b+c]])
    # cases header
    lines=["/* Generated by scripts/gen_hmx_accum_policy.py. */",
           "#ifndef HEXATRAIN_HMX_ACCUM_CASES_H","#define HEXATRAIN_HMX_ACCUM_CASES_H",""]
    for nm in ("ahi","alo","whi","wlo"):
        lines += arrays_fmt(nm, cases[nm])
    lines += ["","#endif"]
    (RPC/"hmx_accum_cases.h").write_text("\n".join(lines)+"\n",encoding="utf-8")
    # expected header (duplicated per variant; order seed,variant,prefix,cell)
    ex=["/* Generated by scripts/gen_hmx_accum_policy.py. */",
        "#ifndef HEXATRAIN_HMX_ACCUM_EXPECTED_H","#define HEXATRAIN_HMX_ACCUM_EXPECTED_H",
        "#define HMX_ACCUM_NSEEDS 8","#define HMX_ACCUM_K 16",
        "#define HMX_ACCUM_POLICY_SLOTS %d"%NSLOT,""]
    ex+=arrays_fmt("baseline",baseline); ex+=arrays_fmt("allowed_low",low); ex+=arrays_fmt("allowed_high",high)
    ex.append("static const unsigned char hmx_accum_boundary_mask[HMX_ACCUM_POLICY_SLOTS] = {")
    for i in range(0,NSLOT,32): ex.append("  "+", ".join(str(x) for x in mask[i:i+32])+",")
    ex.append("};")
    ex.append("static const double hmx_accum_oracle_y[HMX_ACCUM_POLICY_SLOTS] = {")
    for i in range(0,NSLOT,4): ex.append("  "+", ".join(float.hex(x) for x in oracle[i:i+4])+",")
    ex.append("};")
    ex.append("static const unsigned hmx_accum_step_fnv[8][16][4] = {")
    for s in range(8):
        ex.append("  {"+", ".join("{"+", ".join("0x%08Xu"%x for x in fnvs[s*16+j])+"}" for j in range(16))+"},")
    ex.append("};"); ex.append(""); ex.append("#endif")
    (RPC/"hmx_accum_expected.h").write_text("\n".join(ex)+"\n",encoding="utf-8")
    with open(EV/"policy-digests.csv","w",newline="",encoding="utf-8") as f:
        wr=csv.writer(f); wr.writerow(["artifact","sha256"])
        for n,b in (("boundary-band.serialized",boundary_bytes),
                    ("allowed-sets.serialized",allowed_bytes),
                    ("oracle-double.serialized",oracle_bytes),
                    ("hmx_accum_cases.h",(RPC/"hmx_accum_cases.h").read_bytes()),
                    ("hmx_accum_expected.h",(RPC/"hmx_accum_expected.h").read_bytes())):
            wr.writerow([n,sha(b)])
    print("accum_boundary_sha",sha(boundary_bytes))
    print("accum_allowed_sha",sha(allowed_bytes))
    print("accum_oracle_sha",sha(oracle_bytes))
    print("accum_generator=PASS")
    return 0

if __name__=="__main__": raise SystemExit(main())
