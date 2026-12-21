#!/usr/bin/env python3
"""Loop-aware source counter arithmetic audit for Mode 50 realshape.

The rev2 lesson: runtime counters were not visible to an instruction count.
This model enumerates per-call deltas and multiplies by the S1 4-tile x
2-kstep repetition, then checks the registered per-sub tables.
"""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "host_tests/hmx_acc_residual_rpc/hmx_mode50_rs.h"
CONTRACT = ROOT / "host_tests/hmx_acc_residual_rpc/hmx_rs_contract.h"


def parse_list(text, name):
    m = re.search(name + r"\[4\]\s*=\s*\{(.*?)\};", text, re.S)
    if not m:
        raise SystemExit("missing " + name)
    return [int(x, 0) for x in
            re.findall(r"0x[0-9A-Fa-f]+|\d+", m.group(1))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--negative", choices=["extra-plus", "loop-offbyone"])
    ap.add_argument("--source")
    args = ap.parse_args()
    text = CONTRACT.read_text(encoding="utf-8")
    src = (Path(args.source) if args.source else SRC).read_text(encoding="utf-8")
    cells = [1024, 4096, 1024, 1024]
    # The S1 plain/B3 loops both iterate four output tiles and k=2.
    plain_calls = [0, 4, 1, 1]
    b3_calls = [0, 4, 1, 1]
    ksteps = [1, 2, 1, 1]
    if args.negative == "loop-offbyone":
        plain_calls[1] = 5
        b3_calls[1] = 5
    extra_plus = 0 if args.negative != "extra-plus" else 1
    guard_sync = src.count("hmx_rs_sync(&c1)")

    # Static shape signals from the actual source.
    check = 0
    fail = 0

    def ck(ok, tag):
        nonlocal check, fail
        check += 1
        if not ok:
            fail += 1
            print("FAIL " + tag)

    ck(src.count("for (s = 0; s < 4; ++s)") == 2, "two_s1_tile_loops_of_4")
    ck("const int ksteps = cols / 32;" in src, "ksteps_derived_from_cols")
    ck("++c->prologue_tiles" in src and "++c->midkernel_tiles" in src,
       "counter_increment_sites_present")
    ck("c->midkernel_vectors += 32" in src and "c->midkernel_vectors += 16" in src,
       "midkernel_vector_delta_sites")
    ck("++c->mma_plain" in src and "++c->mma_b3" in src,
       "plain_and_b3_mma_sites")
    ck("hmx_rs_sync(c)" in src, "sync_helper_present")
    ck(guard_sync == 2, "guard_protocol_straightline_sync2")

    comp = []
    for s in range(4):
        pc, bc, k = plain_calls[s], b3_calls[s], ksteps[s]
        mx = pc + bc
        mma_plain = pc * k
        mma_b3 = bc * 3 * k
        mma = mma_plain + mma_b3
        cvt = 2 * (pc + bc)
        store = cvt
        rl = pc + bc
        rv = rl * 16
        mid_tiles = bc * 3 * k
        mid_vec = mid_tiles * 16
        pro_tiles = bc * 5 * k
        pro_vec = pro_tiles * 16
        sync = pc * (2 * k + 1) + bc * (6 * k + 2)
        if s == 1:
            sync += guard_sync
        # rev1-style extra ++: one extra increment per B3 k-step.
        mid_tiles += extra_plus * bc * k
        mid_vec += extra_plus * bc * k * 16
        comp.append(dict(mx=mx, mma=mma, mma_plain=mma_plain, mma_b3=mma_b3,
                         cvt=cvt, store=store, rl=rl, rv=rv,
                         mid_tiles=mid_tiles, mid_vec=mid_vec,
                         pro_tiles=pro_tiles, pro_vec=pro_vec, sync=sync))
    # S0 is the unchanged rev2 handler: pull its frozen constants literally.
    c0 = dict(mx=2, mma=4, cvt=4, store=4, mma_plain=1, mma_b3=3,
              rl=2, rv=32, mid_tiles=3, mid_vec=48, pro_tiles=5,
              pro_vec=80, sync=14)
    comp[0] = c0
    exp = [parse_list(text, n) for n in
           ["HMX_RS_EXPECT_COUNTS_TOTAL", "HMX_RS_EXPECT_COUNTS_PLAIN",
            "HMX_RS_EXPECT_COUNTS_B3", "HMX_RS_EXPECT_RECON_LOOPS",
            "HMX_RS_EXPECT_RECON_VECTORS", "HMX_RS_EXPECT_MID_TILES",
            "HMX_RS_EXPECT_MID_VECTORS", "HMX_RS_EXPECT_PRO_TILES",
            "HMX_RS_EXPECT_PRO_VECTORS", "HMX_RS_EXPECT_SYNC"]]
    (et, ep, eb, erl, erv, emt, emv, ept, epv, esy) = exp
    for s in range(4):
        c = comp[s]
        ck((c["mx"] | c["mma"] << 8 | c["cvt"] << 16 | c["store"] << 24) == et[s],
           "total_counts_S%d" % s)
        # Note: per-variant mx is pc (plain) and bc (B3): S1 4, others1.
        if s == 0:
            plain_pack = 1 | c["mma_plain"] << 8 | 2 << 16 | 2 << 24
            b3_pack = 1 | c["mma_b3"] << 8 | 2 << 16 | 2 << 24
        else:
            plain_pack = (plain_calls[s] | c["mma_plain"] << 8 |
                          c["cvt"] // 2 << 16 | c["store"] // 2 << 24)
            b3_pack = (b3_calls[s] | c["mma_b3"] << 8 |
                       c["cvt"] // 2 << 16 | c["store"] // 2 << 24)
        ck(plain_pack == ep[s], "plain_counts_S%d" % s)
        ck(b3_pack == eb[s], "b3_counts_S%d" % s)
        ck(c["rl"] == erl[s] and c["rv"] == erv[s], "recon_counts_S%d" % s)
        ck(c["mid_tiles"] == emt[s] and c["mid_vec"] == emv[s],
           "midkernel_counts_S%d" % s)
        ck(c["pro_tiles"] == ept[s] and c["pro_vec"] == epv[s],
           "prologue_counts_S%d" % s)
        ck(c["sync"] == esy[s], "sync_count_S%d" % s)
        print("rs_counter_sub S%d plain_calls=%d b3_calls=%d ksteps=%d "
              "plain_mma=%d b3_mma=%d mid_tiles=%d prologue_tiles=%d sync=%d"
              % (s, plain_calls[s], b3_calls[s], ksteps[s],
                 c["mma_plain"], c["mma_b3"], c["mid_tiles"],
                 c["pro_tiles"], c["sync"]))
    ck(sum(x["sync"] for x in comp) ==
       int(re.search(r"HMX_RS_EXPECT_TOTAL_SYNC\s*=\s*(\d+)", text).group(1)),
       "total_sync_112")
    ck(src.count("++c->midkernel_tiles") == 1 and
       src.count("c->midkernel_tiles += 2") == 1 and
       src.count("c->midkernel_vectors += 32") == 1, "midkernel_literal_sites")
    if fail:
        print("rs_counter_audit_checks=%d fail=%d" % (check, fail))
        print("rs_counter_audit=FAIL")
        print("rs_counter_negative=%s" % args.negative if args.negative else
              "rs_counter_positive=mode50")
        return 1
    print("rs_counter_audit_checks=%d fail=0" % check)
    print("rs_counter_audit=PASS")
    print("rs_counter_positive=mode50")
    return 0


if __name__ == "__main__":
    sys.exit(main())
