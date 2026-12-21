#!/usr/bin/env python3
"""Bias-1 (Mode 50, N=8 seeds) fixture/policy generator. CPU only.

No frozen realshape arrays are regenerated.  The bias-1 fixture family is a
new registration: each seed generates the whole 64x64/S1 fixture and uses
its first 1024 pairs as the 32x32 X0/W0 fixture for S0/S2/S3.
"""

import csv
import hashlib
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RPC = ROOT / "host_tests" / "hmx_acc_residual_rpc"
EVID = ROOT / "docs" / "evidence" / "bias-body-0x0C2A600A"
MASK64 = (1 << 64) - 1
SEED_BASE = 0xE3C0117E5EEDF00D
NSEEDS = 8
SEEDS = [(SEED_BASE + i) & MASK64 for i in range(NSEEDS)]

sys.path.insert(0, str(RPC))
sys.path.insert(0, str(ROOT / "scripts"))
import hmx_c2_independent_classifier_test as c2  # noqa: E402
import gen_hmx_ft_policy as gft  # noqa: E402


def sha(b):
    return hashlib.sha256(b).hexdigest()


def f16v(b):
    return c2.fp16_to_f64(b)


def rn(v):
    return c2.f64_to_fp16_rn(v)


def f32(v):
    return struct.unpack("<f", struct.pack("<f", v))[0]


def split_hi_lo(values):
    hi = [rn(v) for v in values]
    lo = [rn(f32(f32(v) - f32(f16v(b)))) for v, b in zip(values, hi)]
    return hi, lo


def rng_arrays(seed, count):
    state = seed
    w, x = [], []
    for _ in range(count):
        state ^= (state << 13) & MASK64
        state ^= state >> 7
        state ^= (state << 17) & MASK64
        state &= MASK64
        w.append(4.0 * ((state >> 11) / 9007199254740992.0) - 2.0)
        state ^= (state << 13) & MASK64
        state ^= state >> 7
        state ^= (state << 17) & MASK64
        state &= MASK64
        x.append(4.0 * ((state >> 11) / 9007199254740992.0) - 2.0)
    return x, w


def trans(a, n=32):
    return [a[s * n + i] for i in range(n) for s in range(n)]


def dot32(a, b, s, o):
    acc = 0.0
    for i in range(32):
        acc += f16v(a[s * 32 + i]) * f16v(b[o * 32 + i])
    return acc


def b3_32(a_hi, a_lo, b_hi, b_lo, s, o):
    acc = 0.0
    for a, b in ((a_hi, b_hi), (a_hi, b_lo), (a_lo, b_hi)):
        acc += dot32(a, b, s, o)
    return acc


def plain64(a, b, s, o):
    acc = 0.0
    for i in range(64):
        acc += f16v(a[s * 64 + i]) * f16v(b[o * 64 + i])
    return acc


def b3_64(a_hi, a_lo, b_hi, b_lo, s, o):
    acc = 0.0
    for k in range(2):
        for a, b in ((a_hi, b_hi), (a_hi, b_lo), (a_lo, b_hi)):
            for i in range(k * 32, k * 32 + 32):
                acc += f16v(a[s * 64 + i]) * f16v(b[o * 64 + i])
    return acc


def odot(a, b, n, s, o):
    acc = 0.0
    for i in range(n):
        acc += a[s * n + i] * b[o * n + i]
    return acc


def main():
    EVID.mkdir(parents=True, exist_ok=True)
    # All expected arrays are flat over seed, policy base then cell.
    policy = []   # [mask,p0,p1,n0,r0,r1] per slot
    oracle = []   # duplicated per variant
    all_d = []
    cases = {}
    for si, seed in enumerate(SEEDS):
        x1, w1 = rng_arrays(seed, 4096)
        x0, w0 = x1[:1024], w1[:1024]
        a1_hi, a1_lo = split_hi_lo(x1)
        w1_hi, w1_lo = split_hi_lo(w1)
        a0_hi, a0_lo = split_hi_lo(x0)
        w0_hi, w0_lo = split_hi_lo(w0)
        # S2: dY=X0 natural, W0 transposed weight
        s2whi = trans(w0_hi); s2wlo = trans(w0_lo)
        # S3: dY=W0, X=X0, both operand products transposed
        s3ahi = trans(w0_hi); s3alo = trans(w0_lo)
        s3whi = trans(a0_hi); s3wlo = trans(a0_lo)
        arrays = {
            0: (a0_hi, a0_lo, w0_hi, w0_lo),
            1: (a1_hi, a1_lo, w1_hi, w1_lo),
            2: (a0_hi, a0_lo, s2whi, s2wlo),
            3: (s3ahi, s3alo, s3whi, s3wlo),
        }
        # oracle
        o0 = [odot(x0, w0, 32, s, o) for s in range(32) for o in range(32)]
        o1 = [odot(x1, w1, 64, s, o) for s in range(64) for o in range(64)]
        o2 = [odot(x0, trans(w0), 32, s, o)
              for s in range(32) for o in range(32)]
        o3 = [odot(trans(w0), trans(x0), 32, s, o)
              for s in range(32) for o in range(32)]
        oracles = [o0, o1, o2, o3]
        celln = [1024, 4096, 1024, 1024]
        for sub in range(4):
            ahi, alo, whi, wlo = arrays[sub]
            n = celln[sub]
            p0 = []; p1 = []; n0 = []
            r0 = []; r1 = []; mask = []
            dvals = []
            for idx in range(n):
                if sub == 0:
                    s, o = divmod(idx, 32)
                    accp = dot32(ahi, whi, s, o)
                    accb = b3_32(ahi, alo, whi, wlo, s, o)
                elif sub == 1:
                    s, o = divmod(idx, 64)
                    accp = plain64(ahi, whi, s, o)
                    accb = b3_64(ahi, alo, whi, wlo, s, o)
                elif sub == 2:
                    s, o = divmod(idx, 32)
                    accp = dot32(ahi, whi, s, o)
                    accb = b3_32(ahi, alo, whi, wlo, s, o)
                else:
                    s, o = divmod(idx, 32)
                    accp = dot32(ahi, whi, s, o)
                    accb = b3_32(ahi, alo, whi, wlo, s, o)
                for v, acc in enumerate((accp, accb)):
                    d = gft.bdist_ulp(acc)
                    m = d <= 0.25
                    bp, bn = gft.clamped_rn(acc)
                    pa = ((bp + 1) & 0xFFFF) if m else bp
                    rr0 = gft.rn_sub(bp, bn)
                    rr1 = gft.rn_sub(pa, bn)
                    if pa >= 0x7C00:
                        raise SystemExit("bias candidate overflow")
                    mask.append(int(m))
                    # Only the reconstructed-output ±1 gate is used by
                    # bias-1; p/n survive as baseline diagnostics.
                    p0.append(bp); p1.append(pa); n0.append(bn)
                    r0.append(rr0); r1.append(rr1)
                    dvals.append(d)
            # Actually store policy record tuples now (same order per seed
            # and per variant: S0 plain,b3; S1 plain,b3; ...).
            for v in range(2):
                for idx in range(n):
                    j = idx * 2 + v
                    policy.append((mask[j], p0[j], p1[j], n0[j], r0[j], r1[j]))
                    oracle.append(oracles[sub][idx])
                    all_d.append(dvals[j])
        for sub in range(4):
            key = "s%d" % sub
            arr = arrays[sub]
            for nm, a in zip(("ahi","alo","whi","wlo"), arr):
                cases.setdefault(key + "_" + nm, []).extend(a)
        print("bias_seed_done", si, hex(seed), flush=True)

    ns = len(policy)
    print("bias_policy_slots", ns)
    boundary_bytes = bytes(x[0] for x in policy)
    # Bias-1 G2 gate: reconstructed output may be the baseline or either
    # adjacent FP16 value (raw-bits -1/+1; all baseline values are nonzero
    # normal).  Only recon is the per-cell gate in bias-1.
    allowed_lo = []
    allowed_hi = []
    for x in policy:
        r = x[4]
        if (r & 0x7C00) == 0:
            raise SystemExit("bias allowed set needs a normal baseline")
        allowed_lo.append((r - 1) & 0xFFFF)
        allowed_hi.append((r + 1) & 0xFFFF)
    allowed_bytes = b"".join(struct.pack("<2H", lo, hi)
                             for lo, hi in zip(allowed_lo, allowed_hi))
    oracle_bytes = struct.pack("<%dd" % len(oracle), *oracle)
    (EVID / "boundary-band.serialized").write_bytes(boundary_bytes)
    (EVID / "allowed-sets.serialized").write_bytes(allowed_bytes)
    (EVID / "oracle-double.serialized").write_bytes(oracle_bytes)

    # CSV (per seed, variant, cell)
    names = ["S0","S1","S2","S3"]
    ccounts = [1024,4096,1024,1024]
    pbase = [0,2048,10240,12288]
    with open(EVID / "boundary-band.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f); wr.writerow(["seed","subcase","variant","decoded_cell","d_ulp"])
        for si in range(NSEEDS):
            base = si * 14336
            for sub in range(4):
                n = ccounts[sub]
                for v in range(2):
                    pb = base + pbase[sub] + v * n
                    for idx in range(n):
                        if policy[pb + idx][0]:
                            wr.writerow([si,names[sub],["plain","b3"][v],
                                         idx,"%.17g" % all_d[pb + idx]])
    # We need d for reporting; recompute a simple tie diagnostic separately
    # with truth data? The boundary-band.csv is not a gate; write count rows.
    with open(EVID / "allowed-sets.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f); wr.writerow(["seed","subcase","variant","decoded_cell",
                                         "mask","p0","n0","r0","allowed_lo","allowed_hi"])
        for si in range(NSEEDS):
            for sub in range(4):
                n = ccounts[sub]
                for v in range(2):
                    pb = si * 14336 + pbase[sub] + v * n
                    for idx in range(n):
                        x = policy[pb + idx]
                        wr.writerow([si,names[sub],["plain","b3"][v],idx,x[0],
                                     "0x%04X"%x[1],"0x%04X"%x[3],
                                     "0x%04X"%x[4],
                                     "0x%04X"%allowed_lo[pb + idx],
                                     "0x%04X"%allowed_hi[pb + idx]])

    # Header: cases
    cases_lines = ["/* Generated by scripts/gen_hmx_bias_policy.py. */",
                   "#ifndef HEXATRAIN_HMX_BIAS_CASES_H",
                   "#define HEXATRAIN_HMX_BIAS_CASES_H", ""]
    for key in ("s0_ahi","s0_alo","s0_whi","s0_wlo","s1_ahi","s1_alo",
                "s1_whi","s1_wlo","s2_ahi","s2_alo","s2_whi","s2_wlo",
                "s3_ahi","s3_alo","s3_whi","s3_wlo"):
        a = cases[key]
        cases_lines.append("static const uint16_t hmx_bias_%s[%d] = {" % (key, len(a)))
        for i in range(0, len(a), 16):
            cases_lines.append("  " + ", ".join("0x%04Xu" % x for x in a[i:i+16]) + ",")
        cases_lines.append("};")
    cases_lines += ["", "#endif"]
    (RPC / "hmx_bias_cases.h").write_text("\n".join(cases_lines) + "\n", encoding="utf-8")

    # Header: expected
    ex = ["/* Generated by scripts/gen_hmx_bias_policy.py. */",
          "#ifndef HEXATRAIN_HMX_BIAS_EXPECTED_H",
          "#define HEXATRAIN_HMX_BIAS_EXPECTED_H",
          "#define HMX_BIAS_NSEEDS 8", "#define HMX_BIAS_POLICY_SLOTS %d" % ns, ""]
    def fmt(name, fld):
        lines = ["static const uint16_t %s[HMX_BIAS_POLICY_SLOTS] = {" % name]
        vals=[x[fld] for x in policy]
        for i in range(0, ns, 16):
            lines.append("  " + ", ".join("0x%04Xu"%x for x in vals[i:i+16]) + ",")
        lines.append("};"); return lines
    ex += fmt("hmx_bias_expected_pos",1)
    ex += fmt("hmx_bias_expected_neg",3)
    ex += fmt("hmx_bias_expected_recon",4)
    for nm, vals in (("hmx_bias_allowed_recon_low", allowed_lo),
                     ("hmx_bias_allowed_recon_high", allowed_hi)):
        ex.append("static const uint16_t %s[HMX_BIAS_POLICY_SLOTS] = {" % nm)
        for i in range(0, ns, 16):
            ex.append("  " + ", ".join("0x%04Xu" % x for x in vals[i:i+16]) + ",")
        ex.append("};")
    mvals=[x[0] for x in policy]
    ex.append("static const unsigned char hmx_bias_boundary_mask[HMX_BIAS_POLICY_SLOTS] = {")
    for i in range(0,ns,32):
        ex.append("  " + ", ".join(str(x) for x in mvals[i:i+32]) + ",")
    ex.append("};")
    ex.append("static const double hmx_bias_oracle_y[HMX_BIAS_POLICY_SLOTS] = {")
    for i in range(0,ns,4):
        ex.append("  " + ", ".join(float.hex(x) for x in oracle[i:i+4]) + ",")
    ex.append("};")

    def fnv1a(raw):
        h = 2166136261
        for c in raw:
            h = ((h ^ c) * 16777619) & 0xFFFFFFFF
        return h

    fv = [[None] * 4 for _ in range(NSEEDS)]
    for si in range(NSEEDS):
        for sub in range(4):
            key = "s%d" % sub
            row = []
            for nm in ("ahi", "alo", "whi", "wlo"):
                a = cases[key + "_" + nm][si * ccounts[sub]:(si + 1) * ccounts[sub]]
                row.append(fnv1a(struct.pack("<%dH" % len(a), *a)))
            fv[si][sub] = row
    ex.append("static const unsigned hmx_bias_fnv[8][4][4] = {")
    for si in range(NSEEDS):
        ex.append("  {" + ", ".join(
            "{" + ", ".join("0x%08Xu" % x for x in fv[si][sub]) + "}"
            for sub in range(4)) + "},")
    ex.append("};")
    ex.append(""); ex.append("#endif")
    (RPC / "hmx_bias_expected.h").write_text("\n".join(ex) + "\n", encoding="utf-8")

    with open(EVID / "policy-digests.csv", "w", newline="", encoding="utf-8") as f:
        wr=csv.writer(f); wr.writerow(["artifact","sha256"])
        items=[("boundary-band.serialized",boundary_bytes),("allowed-sets.serialized",allowed_bytes),
               ("oracle-double.serialized",oracle_bytes),
               ("hmx_bias_cases.h",(RPC/"hmx_bias_cases.h").read_bytes()),
               ("hmx_bias_expected.h",(RPC/"hmx_bias_expected.h").read_bytes())]
        for n,b in items: wr.writerow([n,sha(b)])
    print("bias_boundary_sha",sha(boundary_bytes))
    print("bias_allowed_sha",sha(allowed_bytes))
    print("bias_oracle_sha",sha(oracle_bytes))
    print("bias_boundary_total",sum(mvals))
    print("bias_generator=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
