#!/usr/bin/env python3
"""Derive TS-2 counters from the tile schedule and retained read primitives."""

from collections import Counter
import re
import sys

from audit_hmx_ts2_source_semantics import PROBE, Audit, body, c_text, calls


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
    m = re.search(rf"\b{name}\[(.*?)\]\s*=\s*\{{([^}}]*)\}}", src, re.S)
    if not m:
        raise ValueError(f"missing vector {name}")
    return [int(value.strip(), 0) for value in m[2].strip().rstrip(",").split(",")]


def source_counts(src):
    result = Counter(re.findall(r"\+\+c->(\w+)", src))
    for field, value in re.findall(r"c->(\w+)\s*\+=\s*(\d+)", src):
        result[field] += int(value)
    result["sync"] += len(calls(src, "hmx_rs_sync"))
    return +result


def scaled(counts, times):
    return Counter({key: count * times for key, count in counts.items()})


def main():
    audit = Audit()
    contract = c_text(PROBE / "hmx_ts2_contract.h")
    mode = c_text(PROBE / "hmx_mode53_ts2.h")
    ns = c_text(PROBE / "hmx_mode51_ns.h")
    rs = c_text(PROBE / "hmx_mode50_rs.h")

    clear = body(ns, "hmx_ns1_clear_acc")
    plain = body(ns, "hmx_ns1_plain_add")
    b3 = body(ns, "hmx_ns1_b3_add")
    subtract = body(ns, "hmx_ns1_plain_add")
    read = body(rs, "hmx_rs_convert_and_read")
    read_p = body(ns, "hmx_ns1_read_actual")
    read_b = body(ns, "hmx_ns1_read_pair")
    run = body(mode, "run_mode53_ts2")

    for name, src, mmas in (("plain", plain, 1), ("b3", b3, 3),
                           ("residual_subtract", subtract, 1)):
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

    # The source-semantics audit checks this exact schedule independently:
    # momentum, five iterations of (Gram, Gram^2, polynomial, NS update),
    # and weight update, with 3; 1, 1, 2, 2; 2 product terms respectively.
    steps, tile_size, width, ns_iters = 24, 32, 64, 5
    output_tiles = (width // tile_size) ** 2
    k_tiles = width // tile_size
    chains = 2 + 4 * ns_iters
    terms = 3 + (1 + 1 + 2 + 2) * ns_iters + 2
    p_read = scaled(source_counts(read), len(calls(read_p, "hmx_rs_convert_and_read")))
    b_read = (scaled(source_counts(read), len(calls(read_b, "hmx_rs_convert_and_read"))) +
              scaled(source_counts(subtract), len(calls(read_b, "hmx_ns1_plain_add"))))
    clears = scaled(source_counts(clear), chains * output_tiles)
    p = (clears + scaled(source_counts(plain), terms * output_tiles * k_tiles) +
         scaled(p_read, chains * output_tiles))
    b = (clears + scaled(source_counts(b3), terms * output_tiles * k_tiles) +
         scaled(b_read, chains * output_tiles))
    init_sync = len(calls(run, "qurt_mem_syncht"))
    audit.check(init_sync == 2, "two_initialization_syncs")
    audit.check(run.count("bias = mxmem2") == 2, "two_initial_bias_loads")

    for label, value in (("STEPS", steps), ("CELLS", width ** 2),
                         ("RESULT_INTS", steps * 3 * width ** 2)):
        audit.check(literal(contract, f"HMX_TS2_{label}") == value, label.lower())
    for i, plane in enumerate("PHL"):
        audit.check(literal(contract, f"HMX_TS2_{plane}_BASE") == i * steps * width ** 2,
                    f"{plane.lower()}_arm_major_plane_offset")
    for idx, label in enumerate(FIELDS):
        audit.check(literal(contract, f"HMX_TS2_V_{label}") == idx,
                    f"field_index_{label.lower()}")
    for arm, counts in (("P", p), ("B", b)):
        per_step = [counts[field] for field in FIELDS.values()]
        cumulative = [value * steps for value in per_step]
        audit.check(vector(contract, f"HMX_TS2_EXPECT_STEP_{arm}")[:len(FIELDS)] == per_step,
                    f"step_counts_{arm.lower()}")
        audit.check(vector(contract, f"HMX_TS2_EXPECT_CUM_{arm}")[:len(FIELDS)] == cumulative,
                    f"cumulative_counts_{arm.lower()}")
        tiles = output_tiles * (2 if arm == "B" else 1)
        audit.check(vector(contract, f"HMX_TS2_EXPECT_STEP_{arm}")[13] == tiles and
                    literal(contract, f"HMX_TS2_EXPECT_COVERAGE_{arm}") == steps * tiles,
                    f"coverage_{arm}")
        print(f"ts2_counter_per_step_{arm.lower()}={per_step}")
        print(f"ts2_counter_cumulative_{arm.lower()}={cumulative}")

    total = scaled(p + b, steps)
    for label, field in FIELDS.items():
        audit.check(literal(contract, f"HMX_TS2_EXPECT_{label}") == total[field],
                    f"total_{label.lower()}")
    audit.check(literal(contract, "HMX_TS2_EXPECT_INIT_SYNC") == init_sync, "contract_init_sync")
    audit.check(literal(contract, "HMX_TS2_EXPECT_TOTAL_SYNC") == total["sync"] + init_sync,
                "contract_total_sync")
    print(f"ts2_counter_total={dict(total)} total_sync={total['sync'] + init_sync}")
    return audit.report("ts2_counter_audit")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as exc:
        print(f"FAIL {exc}")
        print("ts2_counter_audit=FAIL")
        sys.exit(1)
