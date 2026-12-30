#!/usr/bin/env python3
"""Derive TS-3 counters from the tile schedule and retained read primitives."""
from collections import Counter
import re
import sys

from audit_hmx_ts3_source_semantics import PROBE, Audit, body, c_text, calls

FIELDS = {
    "MMA": "mma",
    "CVT": "cvt",
    "STORE": "store",
    "SYNC": "sync",
    "MX": "mx",
    "RECON_LOOPS": "recon_loops",
    "RECON_VECTORS": "recon_vectors",
    "PRO_TILES": "prologue_tiles",
    "PRO_VECTORS": "prologue_vectors",
    "MID_TILES": "midkernel_tiles",
    "MID_VECTORS": "midkernel_vectors",
    "MMA_PLAIN": "mma_plain",
    "MMA_B3": "mma_b3",
}


def literal(src, name):
    m = re.search(rf"(?:#define\s+{name}\s+|\b{name}\s*=\s*)(0x[\da-fA-F]+|\d+)", src)
    if not m:
        raise ValueError(f"missing literal {name}")
    return int(m[1], 0)


def vector(src, name):
    m = re.search(rf"\b{name}\[[^\]]*\]\[[^\]]*\]\s*=\s*\{{(.*?)\}};", src, re.S)
    if not m:
        raise ValueError(f"missing vector {name}")
    rows = re.findall(r"\{([^}]*)\}", m[1])
    return [[int(v.strip(), 0) for v in row.split(",") if v.strip()] for row in rows]


def source_counts(src):
    result = Counter(re.findall(r"\+\+c->(\w+)", src))
    for field, value in re.findall(r"c->(\w+)\s*\+=\s*(\d+)", src):
        result[field] += int(value)
    result["sync"] += len(calls(src, "hmx_rs_sync"))
    return +result


def scaled(counts, times):
    return Counter({key: count * times for key, count in counts.items()})


def k_tiles(t):
    (lr, lc, rr, rc, tr, diag, idl, rm, trr) = t
    klen = rr if rm else (rr if (tr or idl) else rc)
    return klen // 32


def schedule(m, n, iters=5):
    """Term descriptors mirroring hmx_mode54_ts3.h (shape m x n)."""
    tall = m > n
    out = (m // 32) * (n // 32)
    gram = 4
    mom = [(m, n, n, n, 0, 1, 0, 0, 1),
           (m, n, n, n, 0, 0, 0, 0, 1),
           (32, 32, m, n, 0, 0, 1, 0, 1)]
    g = [(m, n, m, n, int(tall), 0, 0, 0, int(tall))]
    g2 = [(64, 64, 64, 64, 0, 0, 0, 0, 1)]
    bm = [(64, 64, 64, 64, 0, 1, 0, 0, 1),
          (64, 64, 64, 64, 0, 1, 0, 0, 1)]
    ns = [(m, n, n, n, 0, 1, 0, 0, 1),
          (m, n if tall else m, n if tall else m, n, 0, 0, 0, 0 if tall else 1, 1)]
    upd = [(m, n, m, n, 0, 1, 0, 0, 1),
           (m, n, n, n, 0, 1, 0, 0, 1)]
    return [(mom, out, 1), (g, gram, iters), (g2, gram, iters),
            (bm, gram, iters), (ns, out, iters), (upd, out, 1)]


def main():
    audit = Audit()
    contract = c_text(PROBE / "hmx_ts3_contract.h")
    mode = c_text(PROBE / "hmx_mode54_ts3.h")
    ns = c_text(PROBE / "hmx_mode51_ns.h")
    rs = c_text(PROBE / "hmx_mode50_rs.h")

    clear = body(ns, "hmx_ns1_clear_acc")
    plain = body(ns, "hmx_ns1_plain_add")
    b3 = body(ns, "hmx_ns1_b3_add")
    read = body(rs, "hmx_rs_convert_and_read")
    read_p = body(ns, "hmx_ns1_read_actual")
    read_b = body(ns, "hmx_ns1_read_pair")
    run = body(mode, "run_mode54_ts3")

    for name, src, mmas in (("plain", plain, 1), ("b3", b3, 3)):
        audit.check(src.count("activation.hf = mxmem") == mmas and
                    src.count("weight.hf = mxmem") == mmas, f"{name}_mma_instructions")
        audit.check(source_counts(src)["mma"] == mmas, f"{name}_mma_counter")
    audit.check(clear.count("mxclracc.hf") == 1 and source_counts(clear) == {"mx": 1},
                "one_mxclracc_and_one_counter_per_clear")
    audit.check(read.count("cvt.hf = acc") == 2 and
                read.count("mxmem(%0, %1) = cvt") == 2,
                "convert_and_store_instruction_pairs")
    audit.check(source_counts(read) == {"cvt": 2, "store": 2, "sync": 2,
                                       "recon_loops": 1, "recon_vectors": 16} and
                re.search(r"v\s*<\s*16", read), "read_reconstruction_counters")
    sync = body(rs, "hmx_rs_sync")
    audit.check(sync.count("qurt_mem_syncht();") == 1 and source_counts(sync) == {"sync": 1},
                "one_sync_per_hmx_rs_sync")
    audit.check(len(calls(read_p, "hmx_rs_convert_and_read")) == 1, "p_one_convert_read")
    audit.check(len(calls(read_b, "hmx_rs_convert_and_read")) == 2 and
                len(calls(read_b, "hmx_ns1_plain_add")) == 1, "b_two_reads_one_plain_subtract")
    audit.check(sum(len(calls(b3, f"hmx_rs_{name}_slice")) for name in
                    ("load_act", "load_wgt", "stage_act", "stage_wgt")) == 5 and
                len(calls(b3, "hmx_c2_pack_tile")) == 3, "b3_five_prologue_three_midkernel_transfers")

    p_read = scaled(source_counts(read), len(calls(read_p, "hmx_rs_convert_and_read")))
    b_read = (scaled(source_counts(read), len(calls(read_b, "hmx_rs_convert_and_read"))) +
              scaled(source_counts(plain), len(calls(read_b, "hmx_ns1_plain_add"))))
    init_sync = len(calls(run, "qurt_mem_syncht"))
    audit.check(init_sync == 2, "two_initialization_syncs")
    audit.check(run.count("bias = mxmem2") == 2, "two_initial_bias_loads")

    steps = 24
    per = {}
    for shape, (m, n) in enumerate(((64, 128), (128, 64))):
        p = Counter()
        b = Counter()
        tiles_total = 0
        for ts, tiles, reps in schedule(m, n):
            tiles_total += tiles * reps
            for _ in range(reps):
                p += scaled(source_counts(clear), tiles)
                b += scaled(source_counts(clear), tiles)
                for t in ts:
                    kt = k_tiles(t)
                    p += scaled(source_counts(plain), tiles * kt)
                    b += scaled(source_counts(b3), tiles * kt)
                p += scaled(p_read, tiles)
                b += scaled(b_read, tiles)
        per[shape] = (p, b, tiles_total)
    for label, value in (("STEPS", steps), ("SHAPES", 2), ("PLANES", 144), ("CELLS", 8192)):
        audit.check(literal(contract, f"HMX_TS3_{label}") == value, label.lower())
    for i, plane in enumerate("PHL"):
        audit.check(literal(contract, f"HMX_TS3_{plane}_BASE") == i * steps * 8192,
                    f"{plane.lower()}_arm_major_plane_offset")
    for idx, label in enumerate(FIELDS):
        audit.check(literal(contract, f"HMX_TS3_V_{label}") == idx, f"field_index_{label.lower()}")

    step_p = vector(contract, "HMX_TS3_EXPECT_STEP_P")
    step_b = vector(contract, "HMX_TS3_EXPECT_STEP_B")
    cum_p = vector(contract, "HMX_TS3_EXPECT_CUM_P")
    cum_b = vector(contract, "HMX_TS3_EXPECT_CUM_B")
    total = Counter()
    dims = ((64, 128), (128, 64))
    for shape in range(2):
        p, b, tiles = per[shape]
        m, n = dims[shape]
        pv = [p[f] for f in FIELDS.values()]
        bv = [b[f] for f in FIELDS.values()]
        audit.check(step_p[shape][:len(FIELDS)] == pv, f"step_counts_p_shape{shape}")
        audit.check(step_b[shape][:len(FIELDS)] == bv, f"step_counts_b_shape{shape}")
        audit.check(cum_p[shape][:len(FIELDS)] == [v * steps for v in pv],
                    f"cum_counts_p_shape{shape}")
        audit.check(cum_b[shape][:len(FIELDS)] == [v * steps for v in bv],
                    f"cum_counts_b_shape{shape}")
        out_tiles = (m // 32) * (n // 32)
        audit.check(step_p[shape][13] == out_tiles, f"coverage_p_shape{shape}")
        audit.check(step_b[shape][13] == 2 * out_tiles, f"coverage_b_shape{shape}")
        print(f"ts3_counter_per_step_p_shape{shape}={pv}")
        print(f"ts3_counter_per_step_b_shape{shape}={bv}")
        total += scaled(p + b, steps)
    for label, field in FIELDS.items():
        audit.check(literal(contract, f"HMX_TS3_EXPECT_{label}") == total[field],
                    f"total_{label.lower()}")
    audit.check(literal(contract, "HMX_TS3_EXPECT_TOTAL_SYNC") == total["sync"] + init_sync,
                "contract_total_sync")
    audit.check(literal(contract, "HMX_TS3_EXPECT_INIT_SYNC") == init_sync, "contract_init_sync")
    audit.check(literal(contract, "HMX_TS3_EXPECT_COVERAGE_P") == steps * 8, "coverage_p")
    audit.check(literal(contract, "HMX_TS3_EXPECT_COVERAGE_B") == steps * 16, "coverage_b")
    print(f"ts3_counter_total={dict(total)} total_sync={total['sync'] + init_sync}")
    return audit.report("ts3_counter_audit")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as exc:
        print(f"FAIL {exc}")
        print("ts3_counter_audit=FAIL")
        sys.exit(1)